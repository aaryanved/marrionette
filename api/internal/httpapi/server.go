// Package httpapi is the HTTP surface of the benchmark service.
package httpapi

import (
	"encoding/json"
	"fmt"
	"log/slog"
	"net"
	"net/http"
	"strconv"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/promhttp"

	"github.com/aaryanved/marionette/api/internal/store"
)

// Bodies are tiny; anything larger is a mistake or an attack.
const maxBodyBytes = 8 << 10

type Server struct {
	store    store.Store
	metrics  *Metrics
	limiter  *Limiter
	logger   *slog.Logger
	registry *prometheus.Registry
}

type Options struct {
	Store    store.Store
	Logger   *slog.Logger
	Registry *prometheus.Registry
	// Submissions allowed per client per minute.
	SubmitBurst     int
	SubmitPerMinute float64
}

func New(options Options) *Server {
	registry := options.Registry
	if registry == nil {
		registry = prometheus.NewRegistry()
	}
	logger := options.Logger
	if logger == nil {
		logger = slog.Default()
	}
	burst := options.SubmitBurst
	if burst == 0 {
		burst = 5
	}
	perMinute := options.SubmitPerMinute
	if perMinute == 0 {
		perMinute = 10
	}

	return &Server{
		store:    options.Store,
		metrics:  NewMetrics(registry),
		limiter:  NewLimiter(burst, perMinute),
		logger:   logger,
		registry: registry,
	}
}

func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.Handle("POST /v1/benchmarks", s.instrument("submit", s.handleSubmit))
	mux.Handle("GET /v1/benchmarks/summary", s.instrument("summary", s.handleSummary))
	mux.Handle("GET /healthz", s.instrument("healthz", s.handleHealth))
	mux.Handle("GET /metrics", promhttp.HandlerFor(s.registry, promhttp.HandlerOpts{}))
	return mux
}

// statusRecorder captures the status code for the metrics middleware.
type statusRecorder struct {
	http.ResponseWriter
	status int
}

func (r *statusRecorder) WriteHeader(status int) {
	r.status = status
	r.ResponseWriter.WriteHeader(status)
}

func (s *Server) instrument(route string, handler http.HandlerFunc) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		started := time.Now()
		recorder := &statusRecorder{ResponseWriter: w, status: http.StatusOK}
		handler(recorder, r)
		s.metrics.RequestSecs.
			WithLabelValues(route, strconv.Itoa(recorder.status)).
			Observe(time.Since(started).Seconds())
	})
}

func (s *Server) handleSubmit(w http.ResponseWriter, r *http.Request) {
	key := clientKey(r)
	if allowed, retryAfter := s.limiter.Allow(key); !allowed {
		s.metrics.RateLimited.Inc()
		// Say so out loud. A silently dropped submission is worse than a
		// refused one: the client has no way to tell it did not count.
		w.Header().Set("Retry-After", strconv.Itoa(int(retryAfter.Seconds())+1))
		writeError(w, http.StatusTooManyRequests,
			fmt.Sprintf("too many submissions; try again in %ds", int(retryAfter.Seconds())+1))
		return
	}

	var summary store.Summary
	decoder := json.NewDecoder(http.MaxBytesReader(w, r.Body, maxBodyBytes))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(&summary); err != nil {
		writeError(w, http.StatusBadRequest, "could not read the submission")
		return
	}

	if err := summary.Validate(); err != nil {
		s.metrics.Submissions.WithLabelValues(summary.DeviceTier, "rejected").Inc()
		writeError(w, http.StatusUnprocessableEntity, err.Error())
		return
	}

	summary.SubmittedAt = time.Now().UTC()
	if err := s.store.Insert(r.Context(), summary); err != nil {
		s.logger.Error("storing benchmark summary", "error", err)
		writeError(w, http.StatusInternalServerError, "could not store the submission")
		return
	}

	s.metrics.Submissions.WithLabelValues(summary.DeviceTier, "accepted").Inc()
	if summary.Pushes.Total > 0 {
		s.metrics.RecoveryRate.WithLabelValues(summary.DeviceTier).
			Set(float64(summary.Pushes.Recovered) / float64(summary.Pushes.Total))
	}

	w.WriteHeader(http.StatusAccepted)
	writeJSON(w, map[string]string{"status": "accepted"})
}

func (s *Server) handleSummary(w http.ResponseWriter, r *http.Request) {
	summaries, err := s.store.Summarize(r.Context())
	if err != nil {
		s.logger.Error("summarizing benchmarks", "error", err)
		writeError(w, http.StatusInternalServerError, "could not read summaries")
		return
	}
	writeJSON(w, map[string]any{"tiers": summaries})
}

func (s *Server) handleHealth(w http.ResponseWriter, r *http.Request) {
	if err := s.store.Ping(r.Context()); err != nil {
		writeError(w, http.StatusServiceUnavailable, "store unavailable")
		return
	}
	writeJSON(w, map[string]string{"status": "ok"})
}

// clientKey identifies a submitter for rate limiting.
//
// It is used as a bucket key and never stored: the whole point of this
// service is that it keeps nothing that identifies anyone.
func clientKey(r *http.Request) string {
	if forwarded := r.Header.Get("X-Forwarded-For"); forwarded != "" {
		if host, _, err := net.SplitHostPort(forwarded); err == nil {
			return host
		}
		return forwarded
	}
	host, _, err := net.SplitHostPort(r.RemoteAddr)
	if err != nil {
		return r.RemoteAddr
	}
	return host
}

func writeJSON(w http.ResponseWriter, payload any) {
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(payload)
}

func writeError(w http.ResponseWriter, status int, message string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(map[string]string{"error": message})
}

