# Failure modes

Every row here has either a test that exercises it or a documented manual
check. Where something is not implemented, it says so rather than being left
as a silent gap.

| Failure | Behaviour | Verified by |
|---|---|---|
| Camera permission denied | Falls back to the bundled motion clip; the reason is shown on the control | `e2e/pipeline.spec.ts` — *falls back to the clip when the camera is denied* |
| No camera on the device | Same fallback, different message | `PoseStream.requestCamera` handles `NotFoundError`; covered by the same path |
| Pose tracking lost (occlusion, darkness, person leaves frame) | Holds the last good pose rather than retargeting noise | `web/tests/degradation.test.ts` — *pose tracking lost* |
| Partial occlusion | Keeps following: degraded is not lost | Same file, *follows a partly occluded person* |
| IK fails to converge | That limb keeps its analytical angles for the frame; a counter increments | `web/tests/degradation.test.ts` — *IK failing to converge*, plus the convergence measurements in `retarget/tests/ik.test.ts` |
| Lifting model unavailable | Falls back to MediaPipe's world landmarks; the telemetry panel says which is in use | `RetargetClient` status path; visible as `3d pose: mediapipe` |
| Balance policy unavailable | PD controller keeps tracking; panel shows `balance: pd only` | Observed directly — the demo ran this way for a whole phase |
| Physics solver instability (NaN, exploding velocity) | Rolls back to the last good state and increments a visible fault counter | `web/tests/degradation.test.ts` — *physics solver instability* |
| Underpowered device | Moves to the server-side physics path, visibly, after sustained trouble — never on one slow frame | `web/tests/performance.test.ts` |
| Push control abuse | Visible cooldown between pushes | `web/src/ui/PushControl.tsx`; manual check below |
| Support rig switched off | Robot falls in about six seconds; a banner says why | `e2e/pipeline.spec.ts` — *falls over without the support rig* |
| Balance policy makes things worse | Ships switched off; the switch stays, and the panel reads `PD only` | Measured in `bench/RESULTS.md` experiment 8 |
| Camera is the wrong one | Picker prefers built-in over a phone, and remembers the choice | `web/tests/cameras.test.ts` |
| Benchmark submission abuse | Refused with `429` and a `Retry-After`, never silently dropped | `api/internal/httpapi/server_test.go` — *TestRateLimitsAndSaysSo* |
| WebSocket disconnect in fallback mode | **Not implemented.** See below. | — |

## Not implemented

**The server-side physics fallback.** The detection is built, tested, and
visible: a device that cannot hold the frame budget is moved to
`fallback` mode and told so. What is missing is the thing it would be moved
*to* — a worker pool running MuJoCo and streaming state over a WebSocket.

This is an honest gap rather than an oversight, and it is recorded as
[decision 13](decisions/0013-fallback-not-implemented.md). The measured
reason: across three emulated device tiers, down to an eight-times CPU
throttle, the local pipeline holds 56-60 fps and 19-25 ms of latency. The
fallback would be built for a device slower than any the benchmark could
produce, and a fallback that has never carried real traffic is not a safety
net.

## Manual checks

Two things are easier to verify by hand than to automate honestly.

**Push cooldown.** Open the demo, press a direction twice quickly. The
second press does nothing and the `PUSH` label turns amber for a second and
a half. The cooldown is a UI state with a timer; a test that mocked the
timer would be testing the mock.

**No pose data on the wire.** Open the network panel, grant the camera, move
around for a minute. Every request should be to this origin and none should
carry a request body. This is also asserted automatically in
`e2e/pipeline.spec.ts`, but it is worth doing by eye once: the automated
version can only fail on what it thought to check.
