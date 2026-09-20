# Privacy

Marionette turns a webcam into a motion capture rig. That only makes sense if
the video stays with the person it belongs to.

This document tracks the build rather than describing a finished system.
Anything marked *(planned)* is specified but not yet implemented; everything
else is in the code today.

## What runs where

| Stage | Where it runs |
|---|---|
| Camera capture | Browser tab |
| Pose estimation (MediaPipe, WASM) | Browser tab |
| 2D-to-3D lifting (ONNX Runtime Web) | Browser tab *(planned)* |
| Retargeting and IK | Browser tab, WebWorker *(planned)* |
| Physics and control | Browser tab, WASM *(planned)* |
| Benchmark summaries | Backend, on explicit submission *(planned)* |

## What never leaves the browser

- Camera frames, in any form: full frames, crops, thumbnails, encoded video.
- Landmark coordinates, world landmarks, lifted 3D poses.
- Retargeted joint angles and the control signals derived from them.

There is no code path that uploads any of these. The demo has no analytics,
no session recording, no error reporting service, and no third-party embeds.

## What crosses the network

1. **Static assets, from this origin only.** The app bundle, the MediaPipe
   WASM runtime, the pose model, the ONNX models, the robot model, the fonts,
   and the fallback motion clip. All are served from the same origin as the
   page; see [decision 3](decisions/0003-self-host-runtime-assets.md).
2. **Benchmark summaries, only when a visitor submits one** *(planned)*. A short record of
   floating point numbers — device tier, frame times per pipeline stage,
   disturbance recovery counts — with no identifier and no imagery. Submission
   is an explicit action, never automatic.
3. **Fallback mode only: robot state over a WebSocket** *(planned)*. When a device cannot
   sustain the local physics budget and the visitor is switched to the
   server-side physics worker, retargeted joint targets go up and simulated
   robot state comes back. This is the one mode where pose-derived data leaves
   the device. It is labeled in the UI whenever it is active, and it is never
   entered silently; see
   [decision 2](decisions/0002-client-side-by-default.md).

## How to check

Do not take the above on trust — open the browser's network panel, grant the
camera, and watch. The repository does the same check automatically: the test
`keeps camera and pose data inside the browser` in `e2e/pipeline.spec.ts`
grants camera permission, runs a live session, and fails if any request leaves
this origin or if any request carries a body at all.

## Camera permission

The page works before any camera decision is made: it replays a bundled
synthetic motion clip. Declining the camera leaves that clip running. Nothing
is gated behind granting access, so declining costs a visitor the ability to
drive the robot with their own body and nothing else.

## Storage

The app sets no cookies. Any browser storage it uses is local preference state
(such as a chosen quality mode) and is never transmitted.
