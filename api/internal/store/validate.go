package store

import "fmt"

// Device tiers the client may report. A closed set keeps the column from
// becoming a free-text field somebody later puts a user agent in.
var deviceTiers = map[string]bool{"low": true, "mid": true, "high": true}

const (
	maxStageMs  = 10_000.0
	maxLatency  = 60_000.0
	maxFPS      = 1_000.0
	maxPhysics  = 100_000.0
	maxPushes   = 10_000
)

// Validate rejects anything malformed or out of range.
//
// This is not about trust — the numbers come from a browser and can be
// whatever the sender likes. It is about keeping obviously bad data out of
// aggregates that get published, and about making the accepted shape
// explicit.
func (s Summary) Validate() error {
	if !deviceTiers[s.DeviceTier] {
		return fmt.Errorf("%w: unknown device tier %q", ErrInvalid, s.DeviceTier)
	}

	stages := map[string]float64{
		"poseMs":     s.Stages.PoseMs,
		"liftMs":     s.Stages.LiftMs,
		"retargetMs": s.Stages.RetargetMs,
		"physicsMs":  s.Stages.PhysicsMs,
		"renderMs":   s.Stages.RenderMs,
	}
	for name, value := range stages {
		if value < 0 || value > maxStageMs {
			return fmt.Errorf("%w: %s out of range", ErrInvalid, name)
		}
	}

	switch {
	case s.EndToEndP95Ms < 0 || s.EndToEndP95Ms > maxLatency:
		return fmt.Errorf("%w: endToEndP95Ms out of range", ErrInvalid)
	case s.RenderFPS < 0 || s.RenderFPS > maxFPS:
		return fmt.Errorf("%w: renderFps out of range", ErrInvalid)
	case s.PhysicsHz < 0 || s.PhysicsHz > maxPhysics:
		return fmt.Errorf("%w: physicsHz out of range", ErrInvalid)
	case s.Pushes.Total < 0 || s.Pushes.Total > maxPushes:
		return fmt.Errorf("%w: pushes.total out of range", ErrInvalid)
	case s.Pushes.Recovered < 0 || s.Pushes.Recovered > s.Pushes.Total:
		return fmt.Errorf("%w: pushes.recovered exceeds pushes.total", ErrInvalid)
	}

	return nil
}
