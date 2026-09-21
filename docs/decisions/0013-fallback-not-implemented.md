# 13. Ship the fallback detection without the fallback

Status: accepted, with a known gap

## Decision

Device performance monitoring, the mode switch, and the visible labelling
are implemented and tested. The server-side physics worker pool they would
switch *to* is not.

## Alternatives considered

- **Build it anyway**: a worker pool running MuJoCo natively and streaming
  robot state over a WebSocket, with reconnect handling and a pose-data
  upload path.
- **Remove the detection too**, and let a slow device simply be slow.
- **Degrade locally instead** — drop the physics rate, or the render
  resolution, on a struggling device.

## Reason

The measurements did not support building it. Across three emulated device
tiers, down to an eight-times CPU throttle, the local pipeline holds 56-60
fps with 19-25 ms of camera-to-render latency against an 80 ms budget. The
fallback would be for a device slower than the benchmark could produce, and
a fallback path that has never carried real traffic is not a safety net —
it is untested code that runs only when something has already gone wrong.

It is also the one path that sends pose-derived data over the network, which
the rest of this project is built to avoid. Shipping that for a hypothetical
device is a poor trade.

Keeping the detection is still worth it: it tells a visitor when their device
is struggling instead of leaving them to wonder, and it is the hook the
fallback attaches to when there is evidence it is needed.

## What would change it

Real telemetry showing devices that cannot hold the budget. The submitted
benchmark summaries carry exactly the numbers that would prove it — frame
times per stage, by device tier — which is most of why that endpoint exists.

## What was built instead

Local degradation is the nearer-term answer and is partly there already: the
physics loop caps its backlog rather than repaying a stall as a burst, and
the render rate is already decoupled from the physics rate, so a slow device
draws less often without simulating differently.
