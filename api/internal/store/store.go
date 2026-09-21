// Package store holds benchmark summaries.
//
// The schema is the privacy boundary made concrete: there is nowhere in it
// to put an identifier, a raw pose, or an image, because those never leave
// the browser. Adding such a column should feel like the significant change
// that it is.
package store

import (
	"context"
	"errors"
	"sync"
	"time"
)

// Stage timings for one pipeline pass, in milliseconds.
type Stages struct {
	PoseMs     float64 `json:"poseMs"`
	LiftMs     float64 `json:"liftMs"`
	RetargetMs float64 `json:"retargetMs"`
	PhysicsMs  float64 `json:"physicsMs"`
	RenderMs   float64 `json:"renderMs"`
}

// Pushes counts disturbance trials in one session.
type Pushes struct {
	Total     int `json:"total"`
	Recovered int `json:"recovered"`
}

// Summary is one anonymized benchmark result.
type Summary struct {
	DeviceTier    string    `json:"deviceTier"`
	Stages        Stages    `json:"stages"`
	EndToEndP95Ms float64   `json:"endToEndP95Ms"`
	RenderFPS     float64   `json:"renderFps"`
	PhysicsHz     float64   `json:"physicsHz"`
	FallbackMode  bool      `json:"fallbackMode"`
	Pushes        Pushes    `json:"pushes"`
	SubmittedAt   time.Time `json:"submittedAt,omitempty"`
}

// TierSummary aggregates every submission for one device tier.
type TierSummary struct {
	DeviceTier       string  `json:"deviceTier"`
	Samples          int     `json:"samples"`
	MedianEndToEndMs float64 `json:"medianEndToEndMs"`
	MedianRenderFPS  float64 `json:"medianRenderFps"`
	FallbackShare    float64 `json:"fallbackShare"`
	PushTrials       int     `json:"pushTrials"`
	RecoveryRate     float64 `json:"recoveryRate"`
}

// ErrInvalid marks a summary the server refuses to store.
var ErrInvalid = errors.New("invalid benchmark summary")

// Store is what the HTTP layer needs. Both backends satisfy it.
type Store interface {
	Insert(ctx context.Context, summary Summary) error
	Summarize(ctx context.Context) ([]TierSummary, error)
	Ping(ctx context.Context) error
	Close()
}

// Memory is an in-process store, used by tests and by a local run with no
// database configured.
type Memory struct {
	mu        sync.RWMutex
	summaries []Summary
}

func NewMemory() *Memory { return &Memory{} }

func (m *Memory) Insert(_ context.Context, summary Summary) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.summaries = append(m.summaries, summary)
	return nil
}

func (m *Memory) Summarize(_ context.Context) ([]TierSummary, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()

	byTier := map[string][]Summary{}
	for _, summary := range m.summaries {
		byTier[summary.DeviceTier] = append(byTier[summary.DeviceTier], summary)
	}

	out := make([]TierSummary, 0, len(byTier))
	for tier, group := range byTier {
		latencies := make([]float64, 0, len(group))
		framerates := make([]float64, 0, len(group))
		fallbacks, trials, recovered := 0, 0, 0

		for _, summary := range group {
			latencies = append(latencies, summary.EndToEndP95Ms)
			framerates = append(framerates, summary.RenderFPS)
			if summary.FallbackMode {
				fallbacks++
			}
			trials += summary.Pushes.Total
			recovered += summary.Pushes.Recovered
		}

		out = append(out, TierSummary{
			DeviceTier:       tier,
			Samples:          len(group),
			MedianEndToEndMs: median(latencies),
			MedianRenderFPS:  median(framerates),
			FallbackShare:    float64(fallbacks) / float64(len(group)),
			PushTrials:       trials,
			RecoveryRate:     rate(recovered, trials),
		})
	}
	return out, nil
}

func (m *Memory) Ping(context.Context) error { return nil }
func (m *Memory) Close()                     {}

func rate(part, whole int) float64 {
	if whole == 0 {
		return 0
	}
	return float64(part) / float64(whole)
}
