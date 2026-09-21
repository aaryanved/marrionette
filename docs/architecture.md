# Architecture

Marionette is a pipeline from camera pixels to joint torques, with every
stage except benchmark submission running inside the browser tab.

```
camera frame
    │
    ├─ MediaPipe Pose Landmarker (WASM)        33 landmarks, image space
    │       │
    │       └─ tracking gate                   tracking / degraded / lost
    │
    ├─ 2D→3D lifting (ONNX Runtime Web)        3D human pose, metric
    │
    ├─ retargeting (WebWorker)
    │       ├─ analytical pass                 bone-ratio normalized joint angles
    │       ├─ damped least squares IK         end-effector intent preserved
    │       └─ one-euro filter                 temporal smoothing
    │
    ├─ control                                 500 Hz, decoupled from render
    │       ├─ PD + contact-aware feed-forward tracks the retargeted reference
    │       ├─ centre-of-mass feedback         ankle and hip roll, 500 Hz
    │       ├─ residual balance policy (ONNX)  50 Hz, ships switched off
    │       └─ support rig                     upright torque, capped, shown
    │
    ├─ MuJoCo (WASM)                           rigid body dynamics, contact
    │
    └─ three.js renderer                       60 fps, reads sim state
```

## Threading model

- **Render thread** owns three.js and the DOM. It never blocks on pose or
  retargeting work.
- **Pose inference** runs against the `<video>` element on the main thread
  today, driven by `requestVideoFrameCallback` so it runs once per presented
  frame rather than once per animation frame.
- **Retargeting** moves to a WebWorker, because IK is the one stage with an
  iteration count that can spike.
- **Physics** steps at a fixed rate independent of rendering, so a slow frame
  changes how often the robot is drawn, not how it behaves.

## Why the pipeline is split this way

The three retargeting stages are separately measurable: joint angles out of
the analytical pass, residual out of the IK pass, realized joint angles out of
the physics step. Every benchmark in `bench/RESULTS.md` is an ablation across
one of those boundaries. See
[decision 1](decisions/0001-three-stage-retargeting.md).

## Backend

Deliberately thin: a Go service with Postgres that accepts anonymized
benchmark summaries and exposes Prometheus metrics. It is not on the critical
path for the demo — the page is fully functional with the backend down.

## Fallback path

A device that cannot sustain the local physics frame budget is moved to a
server-side physics worker pool over a WebSocket, with the mode shown in the
telemetry panel. This is the only mode where pose-derived data leaves the
device, and it is never entered silently. See
[decision 2](decisions/0002-client-side-by-default.md) and
[privacy](privacy.md).

## Build status

Everything in the diagram is implemented. Two things are worth knowing about
the control column.

**The centre-of-mass feedback term runs at the physics rate, not the
policy's.** The same gains at 50 Hz are unstable: 20 ms of delay is a large
fraction of the 0.31 s time constant of a falling humanoid. That is also why
this cannot be the policy's job.

**The support rig is real and it is disclosed.** H1 cannot stand with its
feet planted while its arms follow a person, so it is on a gantry like every
humanoid in a lab. The rig is capped, drawn in the scene, reported live in
newtons, and switchable off. Standing undisturbed it contributes zero
horizontal force. See
[decision 15](decisions/0015-support-rig.md).

## Robot and simulation

The robot is Unitree H1 (19 actuated joints, 51.4 kg), simulated by MuJoCo
3.13 compiled to WASM, stepping at 500 Hz. The browser downloads a
precompiled, mesh-free 51 KB model and a separate 1.0 MB glTF of decimated
visual meshes; see [decision 7](decisions/0007-precompiled-physics-model.md)
and `physics/README.md`.

Physics and rendering are coupled only by the renderer reading body
transforms. Physics advances by wall-clock time at its fixed timestep with a
capped backlog, so a slow frame means fewer draws, never a slower robot. A
per-step sanity check catches NaN and diverging velocities, rolls back to the
last good state, and increments the fault counter shown in the telemetry
panel.
