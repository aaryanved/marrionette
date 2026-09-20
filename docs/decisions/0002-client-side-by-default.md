# 2. Run pose estimation and the control loop client-side by default

Status: accepted

## Decision

Pose estimation, lifting, retargeting, physics, and control all run inside the
visitor's browser. The backend is a thin Go service that stores anonymized
benchmark summaries and nothing else. A server-side physics worker pool exists
only as an explicitly labeled fallback for devices that cannot sustain the
frame budget.

## Alternatives considered

- **Server-authoritative simulation.** One canonical physics build, easier to
  profile, no WASM porting work. It also means every frame of camera video or
  every pose stream crosses the network, which is exactly the thing this
  project should not do.
- **Send landmarks only, simulate on the server.** Much smaller than video, but
  a 33-point skeleton at 30 Hz is still a continuous recording of a person's
  body in their home. Anonymized is not the same as not collected.
- **Client-side pose, server-side physics, always.** Halves the WASM work but
  makes the round trip part of the critical path for every frame, which puts
  the 80 ms camera-to-render budget out of reach on ordinary connections.

## Reason

The privacy property is only credible if it is structural. If no code path
uploads a frame, there is nothing to misconfigure and nothing to leak, and the
claim can be verified from the browser's own network panel rather than taken on
trust. Keeping the control loop local also removes network jitter from the
latency budget.

## What would change it

Nothing about performance alone. Only a requirement that genuinely cannot be
met locally — multi-user shared simulation, for instance — and it would need
its own explicit consent surface rather than a silent change of default.
