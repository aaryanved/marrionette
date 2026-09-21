package httpapi

import (
	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/promauto"
)

// Metrics for the thin backend. Deliberately few: this service does almost
// nothing, and a dashboard full of near-zero counters teaches nobody
// anything.
type Metrics struct {
	Submissions   *prometheus.CounterVec
	RequestSecs   *prometheus.HistogramVec
	RecoveryRate  *prometheus.GaugeVec
	RateLimited   prometheus.Counter
}

func NewMetrics(registry prometheus.Registerer) *Metrics {
	factory := promauto.With(registry)
	return &Metrics{
		Submissions: factory.NewCounterVec(prometheus.CounterOpts{
			Name: "marionette_benchmark_submissions_total",
			Help: "Benchmark summaries received, by device tier and outcome.",
		}, []string{"tier", "outcome"}),
		RequestSecs: factory.NewHistogramVec(prometheus.HistogramOpts{
			Name:    "marionette_http_request_duration_seconds",
			Help:    "HTTP request duration.",
			Buckets: prometheus.DefBuckets,
		}, []string{"route", "status"}),
		RecoveryRate: factory.NewGaugeVec(prometheus.GaugeOpts{
			Name: "marionette_push_recovery_rate",
			Help: "Reported disturbance recovery rate, by device tier.",
		}, []string{"tier"}),
		RateLimited: factory.NewCounter(prometheus.CounterOpts{
			Name: "marionette_rate_limited_total",
			Help: "Requests refused by the rate limiter.",
		}),
	}
}
