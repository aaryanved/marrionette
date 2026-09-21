# API

A deliberately thin backend. It stores anonymized benchmark summaries and
exposes Prometheus metrics, and that is all it does.

Nothing about the demo depends on it. Pose estimation, retargeting, physics
and control all run in the browser; if this service is down, the page works
exactly as before and the only thing a visitor loses is the ability to
contribute a benchmark result. That is by design — see
[decision 2](../docs/decisions/0002-client-side-by-default.md).

## What it accepts

One kind of record: a benchmark summary, submitted only when a visitor
explicitly asks to submit one. Floating point numbers and short enumerated
strings. No identifiers, no imagery, no pose data, no IP addresses in
storage.

```
POST /v1/benchmarks
{
  "deviceTier": "mid",
  "stages": { "poseMs": 4.2, "liftMs": 0.3, "retargetMs": 0.07, "physicsMs": 0.5, "renderMs": 2.1 },
  "endToEndP95Ms": 61.4,
  "renderFps": 59.8,
  "physicsHz": 498.0,
  "fallbackMode": false,
  "pushes": { "total": 12, "recovered": 9 }
}
```

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/v1/benchmarks` | Submit one summary. Rate limited. |
| `GET` | `/v1/benchmarks/summary` | Aggregates by device tier. |
| `GET` | `/healthz` | Liveness, including a database ping. |
| `GET` | `/metrics` | Prometheus. |

## Running it

```sh
export DATABASE_URL=postgres://marionette@localhost:5432/marionette
go run ./cmd/server
```

Without `DATABASE_URL` the server starts with an in-memory store, which is
what the tests use and what a local run gets by default.
