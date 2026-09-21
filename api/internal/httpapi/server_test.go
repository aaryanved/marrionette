package httpapi

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/prometheus/client_golang/prometheus"

	"github.com/aaryanved/marionette/api/internal/store"
)

func newTestServer(t *testing.T) (*Server, *store.Memory) {
	t.Helper()
	memory := store.NewMemory()
	server := New(Options{
		Store:           memory,
		Registry:        prometheus.NewRegistry(),
		SubmitBurst:     3,
		SubmitPerMinute: 60,
	})
	return server, memory
}

func validSummary() store.Summary {
	return store.Summary{
		DeviceTier:    "mid",
		Stages:        store.Stages{PoseMs: 4.2, LiftMs: 0.3, RetargetMs: 0.07, PhysicsMs: 0.5, RenderMs: 2.1},
		EndToEndP95Ms: 61.4,
		RenderFPS:     59.8,
		PhysicsHz:     498,
		Pushes:        store.Pushes{Total: 12, Recovered: 9},
	}
}

func post(t *testing.T, server *Server, body any) *httptest.ResponseRecorder {
	t.Helper()
	encoded, err := json.Marshal(body)
	if err != nil {
		t.Fatalf("encoding body: %v", err)
	}
	request := httptest.NewRequest(http.MethodPost, "/v1/benchmarks", bytes.NewReader(encoded))
	request.RemoteAddr = "203.0.113.5:1234"
	recorder := httptest.NewRecorder()
	server.Handler().ServeHTTP(recorder, request)
	return recorder
}

func TestAcceptsAValidSummary(t *testing.T) {
	server, memory := newTestServer(t)

	if got := post(t, server, validSummary()).Code; got != http.StatusAccepted {
		t.Fatalf("status = %d, want %d", got, http.StatusAccepted)
	}

	summaries, err := memory.Summarize(t.Context())
	if err != nil {
		t.Fatalf("summarize: %v", err)
	}
	if len(summaries) != 1 || summaries[0].Samples != 1 {
		t.Fatalf("summaries = %+v, want one sample", summaries)
	}
	if summaries[0].RecoveryRate != 0.75 {
		t.Errorf("recovery rate = %v, want 0.75", summaries[0].RecoveryRate)
	}
}

func TestRejectsUnknownFields(t *testing.T) {
	server, _ := newTestServer(t)

	// The one thing this service must never accept is something that
	// identifies the sender. An unknown field is refused outright rather
	// than quietly dropped, so a client that starts sending one finds out.
	body := map[string]any{
		"deviceTier": "mid",
		"sessionId":  "abc-123",
	}
	if got := post(t, server, body).Code; got != http.StatusBadRequest {
		t.Fatalf("status = %d, want %d", got, http.StatusBadRequest)
	}
}

func TestRejectsOutOfRangeValues(t *testing.T) {
	cases := map[string]func(*store.Summary){
		"unknown tier":      func(s *store.Summary) { s.DeviceTier = "server" },
		"negative stage":    func(s *store.Summary) { s.Stages.PoseMs = -1 },
		"absurd latency":    func(s *store.Summary) { s.EndToEndP95Ms = 1e9 },
		"recovered exceeds": func(s *store.Summary) { s.Pushes.Recovered = s.Pushes.Total + 1 },
	}

	for name, mutate := range cases {
		t.Run(name, func(t *testing.T) {
			server, _ := newTestServer(t)
			summary := validSummary()
			mutate(&summary)
			if got := post(t, server, summary).Code; got != http.StatusUnprocessableEntity {
				t.Fatalf("status = %d, want %d", got, http.StatusUnprocessableEntity)
			}
		})
	}
}

func TestRateLimitsAndSaysSo(t *testing.T) {
	server, _ := newTestServer(t)

	for i := 0; i < 3; i++ {
		if got := post(t, server, validSummary()).Code; got != http.StatusAccepted {
			t.Fatalf("submission %d: status = %d, want %d", i, got, http.StatusAccepted)
		}
	}

	response := post(t, server, validSummary())
	if response.Code != http.StatusTooManyRequests {
		t.Fatalf("status = %d, want %d", response.Code, http.StatusTooManyRequests)
	}
	// A silently dropped submission is worse than a refused one: the client
	// has no way to tell it did not count.
	if response.Header().Get("Retry-After") == "" {
		t.Error("no Retry-After header on a rate-limited response")
	}
	if !strings.Contains(response.Body.String(), "try again") {
		t.Errorf("body = %q, want it to say when to retry", response.Body.String())
	}
}

func TestHealthAndMetrics(t *testing.T) {
	server, _ := newTestServer(t)
	post(t, server, validSummary())

	for path, want := range map[string]string{
		"/healthz": `"status":"ok"`,
		"/metrics": "marionette_benchmark_submissions_total",
	} {
		recorder := httptest.NewRecorder()
		request := httptest.NewRequest(http.MethodGet, path, nil)
		server.Handler().ServeHTTP(recorder, request)

		if recorder.Code != http.StatusOK {
			t.Errorf("%s: status = %d, want 200", path, recorder.Code)
		}
		if !strings.Contains(recorder.Body.String(), want) {
			t.Errorf("%s: body missing %q", path, want)
		}
	}
}

func TestSummaryAggregatesByTier(t *testing.T) {
	server, _ := newTestServer(t)

	high := validSummary()
	high.DeviceTier = "high"
	high.FallbackMode = false
	post(t, server, validSummary())
	post(t, server, high)

	recorder := httptest.NewRecorder()
	server.Handler().ServeHTTP(recorder, httptest.NewRequest(http.MethodGet, "/v1/benchmarks/summary", nil))

	var payload struct {
		Tiers []store.TierSummary `json:"tiers"`
	}
	if err := json.NewDecoder(recorder.Body).Decode(&payload); err != nil {
		t.Fatalf("decoding summary: %v", err)
	}
	if len(payload.Tiers) != 2 {
		t.Fatalf("tiers = %+v, want two", payload.Tiers)
	}
}
