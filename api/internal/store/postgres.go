package store

import (
	"context"
	"fmt"
	"time"

	"github.com/jackc/pgx/v5/pgxpool"
)

// Postgres stores summaries in a single table.
//
// The schema is the privacy boundary written down: five stage timings, three
// session numbers, a device tier, two push counts, a timestamp. There is no
// column for an identifier because there is nothing to put in one.
const schema = `
CREATE TABLE IF NOT EXISTS benchmark_summaries (
	id              BIGSERIAL PRIMARY KEY,
	device_tier     TEXT        NOT NULL CHECK (device_tier IN ('low','mid','high')),
	pose_ms         REAL        NOT NULL,
	lift_ms         REAL        NOT NULL,
	retarget_ms     REAL        NOT NULL,
	physics_ms      REAL        NOT NULL,
	render_ms       REAL        NOT NULL,
	end_to_end_p95  REAL        NOT NULL,
	render_fps      REAL        NOT NULL,
	physics_hz      REAL        NOT NULL,
	fallback_mode   BOOLEAN     NOT NULL,
	push_total      INTEGER     NOT NULL,
	push_recovered  INTEGER     NOT NULL,
	submitted_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS benchmark_summaries_tier_idx
	ON benchmark_summaries (device_tier, submitted_at DESC);
`

type Postgres struct {
	pool *pgxpool.Pool
}

func OpenPostgres(ctx context.Context, url string) (*Postgres, error) {
	pool, err := pgxpool.New(ctx, url)
	if err != nil {
		return nil, fmt.Errorf("connecting to postgres: %w", err)
	}

	migrate, cancel := context.WithTimeout(ctx, 15*time.Second)
	defer cancel()
	if _, err := pool.Exec(migrate, schema); err != nil {
		pool.Close()
		return nil, fmt.Errorf("applying schema: %w", err)
	}

	return &Postgres{pool: pool}, nil
}

func (p *Postgres) Insert(ctx context.Context, s Summary) error {
	_, err := p.pool.Exec(ctx, `
		INSERT INTO benchmark_summaries (
			device_tier, pose_ms, lift_ms, retarget_ms, physics_ms, render_ms,
			end_to_end_p95, render_fps, physics_hz, fallback_mode,
			push_total, push_recovered, submitted_at
		) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13)`,
		s.DeviceTier, s.Stages.PoseMs, s.Stages.LiftMs, s.Stages.RetargetMs,
		s.Stages.PhysicsMs, s.Stages.RenderMs, s.EndToEndP95Ms, s.RenderFPS,
		s.PhysicsHz, s.FallbackMode, s.Pushes.Total, s.Pushes.Recovered,
		s.SubmittedAt,
	)
	if err != nil {
		return fmt.Errorf("inserting summary: %w", err)
	}
	return nil
}

func (p *Postgres) Summarize(ctx context.Context) ([]TierSummary, error) {
	rows, err := p.pool.Query(ctx, `
		SELECT
			device_tier,
			COUNT(*),
			COALESCE(percentile_cont(0.5) WITHIN GROUP (ORDER BY end_to_end_p95), 0),
			COALESCE(percentile_cont(0.5) WITHIN GROUP (ORDER BY render_fps), 0),
			AVG(CASE WHEN fallback_mode THEN 1.0 ELSE 0.0 END),
			COALESCE(SUM(push_total), 0),
			COALESCE(SUM(push_recovered), 0)
		FROM benchmark_summaries
		GROUP BY device_tier
		ORDER BY device_tier`)
	if err != nil {
		return nil, fmt.Errorf("summarizing: %w", err)
	}
	defer rows.Close()

	var out []TierSummary
	for rows.Next() {
		var summary TierSummary
		var trials, recovered int
		if err := rows.Scan(
			&summary.DeviceTier, &summary.Samples, &summary.MedianEndToEndMs,
			&summary.MedianRenderFPS, &summary.FallbackShare, &trials, &recovered,
		); err != nil {
			return nil, fmt.Errorf("scanning summary: %w", err)
		}
		summary.PushTrials = trials
		summary.RecoveryRate = rate(recovered, trials)
		out = append(out, summary)
	}
	return out, rows.Err()
}

func (p *Postgres) Ping(ctx context.Context) error { return p.pool.Ping(ctx) }
func (p *Postgres) Close()                         { p.pool.Close() }
