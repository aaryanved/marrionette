# Progress

Running log of the build. Each phase lists what landed, what was measured, and
what is next. Start here after any interruption.

## Current state

**The demo works.** The robot stands, follows the person above the waist,
and can be shoved. 110 unit tests, 9 end-to-end, backend tests, all green.

Two things need a decision rather than more code: the deployed URL sits
behind Vercel's deployment protection, which is an account setting, and the
Go backend is built and tested but not deployed anywhere.

Two pieces were deliberately not built: the server-side physics fallback
([decision 13](docs/decisions/0013-fallback-not-implemented.md)) and
stepping, which is what would remove the need for a support rig.

## The night the robot stopped falling over

It fell over on load, every time. Three separate faults, found by measuring
rather than watching.

**It was jumping.** The robot started in MuJoCo's home keyframe — a deep
squat, knees at 0.8 rad — while the controller's reference is a
near-straight stance. The PD controller got a 0.7 rad knee error at t=0, did
exactly what it was told with 174 Nm, and launched the robot at 1 m/s. It
spent a third of a second airborne and came down badly. It now stands up in
the pose the controller is about to track, feet settled, which is where
every training episode began.

**The policy's observation was built three ways training did not.** The
centre-of-mass history started at zeros, so the first observation reported a
stationary robot travelling at a metre a second. The reference-velocity term
was always zero because the same array was passed as both current and next.
And it ran once per rendered frame rather than at its trained 50 Hz, making
it a different controller on a 120 Hz display.

**None of that was enough, because the real problem was the robot.** H1 has
40 Nm ankles and 35 mm of foot behind the ankle. With its feet planted it
cannot stay upright while its arms follow a person — the centre of mass
leaves the support polygon in about three seconds regardless of what the
joints do. Measured: static arms, 30 s upright; moving arms, 3.2 s. Every
upper-body joint destabilises it, torso yaw alone in 6 s.

So two things went in:

- **A classical centre-of-mass feedback term**, ankles in the sagittal
  plane and hip rolls in the coronal, running at the physics rate. 40 s
  upright against 3.2. The rate is the finding: the same gains at the
  policy's 50 Hz are *unstable*, because 20 ms of delay is a large fraction
  of the 0.31 s time constant of a falling humanoid. That is also why it
  cannot be the policy's job.
- **A support rig**, because every humanoid in every lab spends its early
  life on a gantry. Capped, drawn in the scene, reported live in newtons,
  switchable off. Standing undisturbed its horizontal catch force is
  **idle 100% of the time**; it only holds the pelvis upright, at 12–15 Nm
  against actuators that carry 200.

Result: 35 s standing with 2 cm of drift, 100% push recovery to 100 N, ~80%
through 300 N, 38% at 400 N. One click takes the rig away and the robot is
on the floor in six seconds.

### The policy, honestly

Six PPO runs. Against the old PD-only baseline it was worth 3.2× — which is
mostly a measurement of how bad that baseline was. Against the classical
controller it reaches 87.5% push recovery to the baseline's 83.1%, a real
+4.4 points on 384 trials a side, under the +5 the gate requires, and it
costs long-horizon standing: 8 s against 25.

**It ships switched off, and the gate is what says so.** The gate is now
relative — beat the controller you sit on top of — which is the third bar
this project has had and the first sensible one.

What I would try next, in order: anneal the learning rate, which the first
run clearly wanted; behaviour-clone the classical controller so PPO starts
at parity rather than below it; and keep the rig-assist reward term the last
run introduced, which is the first reward that asked the policy for
something the baseline was not already doing.

### Also this session

- **Camera picker.** `getUserMedia` hands a Mac the nearest iPhone over
  Continuity Camera rather than the lens above the screen. Built-in cameras
  are now preferred, the list is shown, the choice is remembered, and it
  follows devices arriving and leaving.
- **The interface was rebuilt.** Telemetry grouped by pipeline stage rather
  than a flat wall of sixteen numbers; two switches that make it an
  experiment rather than a video; a masthead that answers "what is this";
  arrow keys to push and space to reset; a grid that fades rather than
  running to a hard horizon.
- **A diagnostics surface**, so the benchmarks and end-to-end tests read the
  runtime's own numbers instead of measuring a falling robot from a
  screenshot.

## Phase 1 — foundation, pose estimation, privacy scaffold

Done.

- Repo skeleton and npm workspaces (`retarget`, `web`), CI on push and PR:
  typecheck, unit tests, production build, Playwright end-to-end run.
- MediaPipe Pose Landmarker running client-side against the live webcam, with
  the WASM runtime vendored from `node_modules` at build time and the model
  committed under `web/public/models/`. No third-party origin is contacted at
  run time.
- Camera permission flow that never dead-ends: the bundled motion clip starts
  playing before any camera decision, and denial or absence of a camera leaves
  it running with the reason shown on the control.
- Fallback clip generated by forward kinematics
  (`web/scripts/generate-fallback-clip.mjs`), 8 s at 30 fps, 240 frames,
  367 KB, marked `synthetic: true` in the file itself.
- Skeleton overlay on the camera preview and a full-size figure on the stage,
  both aspect-corrected: landmark x is normalized against frame width and y
  against frame height, so both renderers undo that before drawing.
- Tracking confidence gate (`retarget/src/tracking.ts`) classifying every
  frame as tracking / degraded / lost over the twelve landmarks that actually
  drive the robot, ignoring face detail the robot has no joints for.
- Client-side telemetry panel, visible by default: source, pose fps,
  inference ms, tracking state, confidence.
- `docs/privacy.md`, `docs/architecture.md`, decisions 1–4.

### Verified

- `npm test` — 15 unit tests pass (7 tracking gate, 4 letterbox geometry,
  4 fallback clip integrity).
- `npx playwright test` — 5 end-to-end tests pass against a production build:
  clip runs before any camera decision, the stage canvas is actually drawn to,
  denial falls back cleanly, a live camera is tracked, and **no request leaves
  this origin during a live camera session** (the automated form of the
  privacy acceptance criterion).

### Decisions made

1. Three-stage retargeting split rather than an end-to-end learned mapping.
2. Client-side by default; the server-side physics path is a labeled fallback.
3. Model, WASM runtime, and fonts self-hosted, so "nothing leaves the browser"
   is verifiable as an empty set.
4. The no-camera fallback is a generated clip, not a recording of a person.

### Known gaps entering phase 2

- Pose inference runs on the main thread. It moves off once retargeting exists
  and there is a worker to share.
- The stage draws the tracked figure directly; the three.js robot renderer
  replaces it in phase 2.
- Headless Chromium throttles `requestAnimationFrame`, so frame-rate numbers
  from the e2e suite are not performance measurements. Real latency and frame
  budget figures come from the phase 8 benchmark scripts on real devices.

## Phase 5 — offline RL training pipeline

Next. The reference motions come from the same CMU database the lifting model
uses, for the same reproducibility reason; the brief names AMASS, which is
registration-gated.

## Phase 2 — robot model and physics scaffold

Done.

- Unitree H1 from MuJoCo Menagerie vendored under `physics/h1/` with its
  BSD-3-Clause licence. 19 actuated joints, 51.4 kg, 2 ms timestep.
- MuJoCo 3.13.0 running natively (Python, for the build scripts and the
  training pipeline) and as WASM in the browser, via the official
  `@mujoco/mujoco` bindings — the same engine and the same model file in both
  places.
- `physics/build_web_model.py` compiles a mesh-free `.mjb` for the browser:
  **51 KB instead of 56 MB**. It verifies the strip is dynamics-neutral by
  rolling the full and stripped models out for 600 steps under identical
  random torques; measured divergence is **0.0**, and the script refuses to
  write the binary otherwise.
- `physics/export_meshes.py` exports the visual meshes as one glTF,
  **286k triangles down to 44k, 1.0 MB**, read from the compiled model so the
  geometry matches what MuJoCo simulates.
- three.js renderer with per-body groups driven from `xpos`/`xquat`, shadow
  casting, a grid floor, and light/dark themes from `prefers-color-scheme`.
- Fixed-timestep physics decoupled from rendering, with a backlog cap so a
  stalled tab does not repay hundreds of steps in one frame.
- Solver stability guard: NaN or a velocity past 500 rad/s rolls back to the
  last good state and increments a visible fault counter.
- No control at all, by design. The robot falls from its home pose, which is
  what proves the physics and the renderer before control is layered on.

### Verified

- `npm test` — 20 unit tests pass, including five that run the **shipped**
  WASM build against the **shipped** `.mjb`: degrees of freedom match the
  source description, the home keyframe stands at 0.98 m, the robot falls and
  settles without sinking through the floor, 2500 steps of random torque stay
  finite, and a step costs under 1 ms.
- `npx playwright test` — 7 end-to-end tests pass, now including a rendered
  check that the robot simulates above 100 Hz with zero stability faults and
  that its drawn silhouette is higher after Reset than after it has fallen.
- Measured in the browser on this machine (dev build, software GL in the
  headless runs, hardware GL interactively): **60 fps render, ~500 Hz
  physics, 0.45–0.54 ms of physics per frame, 0 faults.** These are
  development-time observations, not benchmark results; the reproducible
  numbers come in phase 8.

### Decisions made

5. MuJoCo, because training and the demo must share one engine and one model.
6. Unitree H1 rather than G1: fewer joints, and constraints tight enough that
   retargeting is a real projection problem.
7. Ship a precompiled mesh-free `.mjb` plus a separate decimated glTF, with
   the strip verified dynamics-neutral rather than assumed to be.

### Known gaps entering phase 3

- The robot has no controller, so it collapses immediately. Phase 4 fixes
  that; phase 5 and 6 make it recover from pushes.
- Physics runs on the main thread alongside rendering. At 0.5 ms per frame it
  is not close to the budget yet, but the fallback detection in phase 7 needs
  a real measurement, not this observation.
- The web bundle is 855 KB before compression, mostly three.js. Cold load is
  a phase 8 concern and will need code splitting.

## Phase 3 — 2D-to-3D lifting and analytical retargeting

Done.

### Done

- `physics/export_joint_map.py` generates `retarget/src/generated/h1.json`
  from the MJCF: joint order, limits, torque limits, damping, segment
  lengths, and the shoulder mounting tilt. Nothing about the robot is typed
  into TypeScript by hand, so limits cannot drift from the simulated model.
- Analytical retargeting (`retarget/src/analytical.ts`): closed-form
  decomposition of limb axes into H1's joint axes. Legs solve
  Rz(yaw)·Rx(roll)·Ry(pitch); arms solve Rx(tilt)·Ry(pitch)·Rx(roll−tilt)·Rz(yaw)
  with tilt = 0.4363 rad read from the model. Handles the multi-branch
  shoulder by enumerating roll branches and both elbow hinge directions,
  shifting each angle by whole turns onto the branch its joint can reach, and
  preferring a reachable solution over a merely correct one.
- Forward model (`retarget/src/forward.ts`) — the exact inverse, used by the
  tests and by the IK stage's Jacobian in phase 4.
- Human-to-robot bridge (`retarget/src/human.ts`): MediaPipe world landmarks
  to robot axes, body-local frames from the person's own hips and shoulders,
  and `measureHuman` for the robot-to-human segment ratios the IK stage will
  need.
- One-euro filter (`retarget/smoothing/oneEuro.ts`), tuned for radians:
  minCutoff 1.0 Hz, beta 1.0 — roughly 160 ms of averaging at rest and ~50 ms
  of lag at 2 rad/s.

### Verified

- `physics/export_fk_fixtures.py` samples **200** joint configurations inside
  the robot's limits and records the limb axes MuJoCo's forward kinematics
  produces. The tests then check, against those fixtures:
  - our forward model matches MuJoCo to **< 1e-6** on every sample;
  - the solver returns a pose that reproduces the directions it was given, to
    **< 1e-6**, on every sample;
  - the chosen solution is always reachable, so clamping never changes it;
  - leg and waist angles are recovered **exactly** (< 1e-6 rad). Shoulder
    angles are not asserted by value on purpose: a direction can have two
    in-range decompositions and the solver deliberately prefers the tidier
    one, so the arms are judged by the pose they produce.
- 31 unit tests in `retarget/`, 13 in `web/`, all passing.

### Lifting model

- Trained on the CMU Motion Capture Database (2,512 clips, 112 subjects,
  1,038,805 poses at 30 Hz). Free for all uses and no registration, which is
  the whole reason it was chosen over Human3.6M and AMASS — see
  [decision 8](docs/decisions/0008-cmu-mocap-dataset.md).
- No paired images: the 2D half of each training pair is projected through a
  randomized virtual camera, so the camera is the augmentation.
- 1,099,827 parameters, **4.42 MB** as ONNX, **0.3-0.5 ms** per frame in the
  browser through ONNX Runtime Web.
- **74.8 mm MPJPE** on ten held-out subjects, scored on the exported ONNX
  file rather than the PyTorch model. Held out by subject, not by frame:
  consecutive mocap frames are near-duplicates.
- Per-joint error runs as expected — hips 16.6 mm (they are the root),
  wrists 99-101 mm, feet 87-95 mm. Flat across camera elevation
  (74.0-75.8 mm).
- `train_lifting.py` refuses to export a model that misses the committed
  bar. The bar is 85 mm, set from this run's 74.8 mm with headroom so it
  guards regressions rather than being something a run scrapes past.
- The input normalization now exists twice, in Python and in TypeScript.
  Fixtures generated from the Python side pin the two together, because a
  drift there would leave the model running and quietly wrong.

## Phase 4 — IK correction and PD tracking control

Done.

- Damped least squares IK per limb, seeded with the analytical pose, with a
  null-space term pulling back towards it so a hand position is not bought
  with an unnatural elbow. End-effector targets are the person's hand and
  foot positions rescaled by the ratio of robot limb to human limb, so a
  short person and a tall person drive the robot the same way.
- Measured in the regime it actually runs in — seeded analytically, asked to
  move an end-effector by the 3-8 cm limb-length differences call for —
  **90% of solves converge in 2.3 iterations on average, mean residual
  7 mm**, and all four limbs solve in well under the 3 ms frame budget. A
  limb that hits the iteration cap keeps its analytical angles for that
  frame and increments a visible counter.
- PD tracking control with a contact-aware feed-forward term. See
  [decision 9](docs/decisions/0009-contact-aware-gravity-compensation.md):
  `qfrc_bias` alone is the fixed-base arm answer and leaves the knees sagging
  0.206 rad under 51 kg, because the floor is already carrying most of the
  weight. `qfrc_bias - qfrc_constraint` is what static equilibrium asks for
  and cuts that to **0.021 rad**.
- The controller runs inside the physics loop at 500 Hz, not once per drawn
  frame.

### Verified

- Joint tracking error **under 0.02 rad** mean while standing; arms and waist
  track to a thousandth of a radian.
- Gravity compensation is worth **2.6x** on average and **30x** on the elbows
  (0.0014 rad against 0.0436), which is the honest way to state it: the term
  matters most where there is nothing but gravity to fight.
- **The robot falls.** From a neutral stance it topples backwards in
  1.3-2.2 s depending on the feed-forward term. This is not a tuning failure:
  H1's feet extend only 35 mm behind the ankle, so a neutral pose leaves the
  centre of mass about 12 mm inside the support polygon, and holding joint
  angles does nothing to keep it there. Recorded as the PD-only baseline the
  residual policy has to beat, and pinned down by tests rather than left as
  an impression.
- 60 unit tests across `retarget`, `control` and `web`; 7 end-to-end tests.

### Live pipeline, measured in the browser

| Stage | Cost |
|---|---|
| Pose estimation (MediaPipe, WASM) | 0.0-0.5 ms |
| Lifting (ONNX Runtime Web) | 0.3-0.5 ms |
| Retargeting + IK + smoothing | 0.02-0.08 ms |
| Physics | 0.50 ms per rendered frame, 500 Hz |
| Render | 60 fps sustained |

Development-time observations on one machine, not benchmark results. The
reproducible numbers come in phase 8.

### Known gaps entering phase 5

- No balance. That is the entire subject of phases 5 and 6.
- Bundle is 862 KB before compression; cold load is a phase 8 concern.
- The fallback clip is synthetic and smoother than a real person, so it must
  not be used to claim anything about tracking quality.

## Phase 3 — 2D-to-3D lifting and analytical retargeting

Done.

### Done

- `physics/export_joint_map.py` generates `retarget/src/generated/h1.json`
  from the MJCF: joint order, limits, torque limits, damping, segment
  lengths, and the shoulder mounting tilt. Nothing about the robot is typed
  into TypeScript by hand, so limits cannot drift from the simulated model.
- Analytical retargeting (`retarget/src/analytical.ts`): closed-form
  decomposition of limb axes into H1's joint axes. Legs solve
  Rz(yaw)·Rx(roll)·Ry(pitch); arms solve Rx(tilt)·Ry(pitch)·Rx(roll−tilt)·Rz(yaw)
  with tilt = 0.4363 rad read from the model. Handles the multi-branch
  shoulder by enumerating roll branches and both elbow hinge directions,
  shifting each angle by whole turns onto the branch its joint can reach, and
  preferring a reachable solution over a merely correct one.
- Forward model (`retarget/src/forward.ts`) — the exact inverse, used by the
  tests and by the IK stage's Jacobian in phase 4.
- Human-to-robot bridge (`retarget/src/human.ts`): MediaPipe world landmarks
  to robot axes, body-local frames from the person's own hips and shoulders,
  and `measureHuman` for the robot-to-human segment ratios the IK stage will
  need.
- One-euro filter (`retarget/smoothing/oneEuro.ts`), tuned for radians:
  minCutoff 1.0 Hz, beta 1.0 — roughly 160 ms of averaging at rest and ~50 ms
  of lag at 2 rad/s.

### Verified

- `physics/export_fk_fixtures.py` samples **200** joint configurations inside
  the robot's limits and records the limb axes MuJoCo's forward kinematics
  produces. The tests then check, against those fixtures:
  - our forward model matches MuJoCo to **< 1e-6** on every sample;
  - the solver returns a pose that reproduces the directions it was given, to
    **< 1e-6**, on every sample;
  - the chosen solution is always reachable, so clamping never changes it;
  - leg and waist angles are recovered **exactly** (< 1e-6 rad). Shoulder
    angles are not asserted by value on purpose: a direction can have two
    in-range decompositions and the solver deliberately prefers the tidier
    one, so the arms are judged by the pose they produce.
- 31 unit tests in `retarget/`, 13 in `web/`, all passing.

### Remaining in phase 3

- Train the 2D-to-3D lifting model offline and export it to ONNX. Source
  data: the CMU Graphics Lab Motion Capture Database, which is free for all
  uses and needs no registration — unlike Human3.6M and AMASS. 3D poses are
  projected through randomized virtual cameras to make the (2D, 3D) pairs.
- Move retargeting into a WebWorker and drive the robot kinematically, so
  retargeting quality can be judged with control quality out of the picture.


## Phase 5 — offline RL training pipeline

Done, with a result that is real but short of what was hoped for.

- Reference motions are retargeted by the **same engine the browser runs**,
  bundled for Node with esbuild. A second retargeting implementation in
  Python would have drifted, and the policy would be trained against
  references the demo never produces.
- CMU clips filtered to people standing: 152 clips, 51,821 frames at 30 Hz.
  Two thirds of the database is rejected
  ([decision 11](docs/decisions/0011-standing-reference-motions.md)).
- Environment mirrors the browser exactly — same model binary, same PD gains
  from `control/gains.json`, same feed-forward term, 50 Hz decisions over
  500 Hz physics.
- Domain randomization on mass, friction and actuator strength, plus
  procedural pushes.
- PPO in one readable file. 10,000 environment steps per second on 8 cores;
  no GPU.

### Two bugs the numbers found

**The IK stage was comparing unlike measurements.** It scaled the robot's
leg reach *measured to the sole of its foot* against the person's *measured
to their ankle*, so every leg target came out too close and the robot bent
its knees to reach it. Retargeted knee flexion averaged 0.72 rad against a
source median of 0.36. The live demo would have stood in a permanent
crouch. Matching end-effectors on both sides fixed it exactly.

**The contact-aware feed-forward term was wrong in closed loop.** Static
equilibrium does say `actuator = bias - constraint`, but the constraint
force is a *result* of the torques: fed straight back, the legs push, the
ground pushes back harder, and the robot bounces itself off the floor —
worse than no compensation at all. Filtering it keeps the benefit and
triples time-to-fall. [Decision 9](docs/decisions/0009-contact-aware-gravity-compensation.md)
carries the measurements now instead of the theory.

### Three PPO fixes, all from reading diagnostics rather than the curve

- Clip fraction was running at **0.8** — four fifths of every batch pinned
  to the clip boundary. KL-based early stopping and a smaller step fixed it.
- The action penalty was too small to matter, so mean squared residual
  wandered from 0.007 to 0.37 while survival got steadily *worse*.
- Time-limit truncations were bootstrapped as failures, teaching the critic
  that lasting a full episode was worth nothing.

### The run

15.8M steps, about 27 minutes. It **peaked at 6.85M steps** (144-step
episodes, 17.5% survival) and got worse after — 106 steps and 1.5% by the
end. The best checkpoint is the one that shipped. A lower learning rate or
annealing would probably help; that is the obvious next experiment and it
was not run.

### Measured

| | Residual policy | PD only |
|---|---|---|
| Undisturbed | **79%** | 25% |
| 100 N push | **54%** | 13% |
| Mean over the sweep | **28.1%** | 8.9% |

**The original target was 60% mean recovery and 90% at 100 N. It was
missed.** Those numbers were written before anything had been measured. The
enforced bar in `validate_policy.py` is now set from the shipped policy with
headroom, so it guards against regression, and the miss is recorded in
`bench/RESULTS.md` rather than quietly revised away.

## Phase 6 — live integration and the Push control

Done.

- Policy runs inside the retargeting worker at 0.1–0.5 ms per inference. It
  lives there partly to keep inference off the render thread and mostly
  because ONNX Runtime's 14 MB WASM was otherwise downloaded twice.
- Push control with direction, magnitude and a visible cooldown. Outcomes
  are recorded and the live recovery rate is counted from trials a visitor
  can see, rather than quoted from the offline sweep.
- The observation layout is a cross-language contract, pinned by fixtures
  generated from the training environment. They immediately caught a
  transposed rotation in the gravity projection — the kind of bug that never
  throws and just makes the policy describe a different robot.

## Phase 7 — reliability and observability

Done, with one deliberate gap.

- Device performance monitoring with a rolling window, warm-up exclusion and
  hysteresis. Catching its own false positive was worth the exercise: the
  budget was originally 16.7 ms, exactly the 60 fps frame time, which marked
  half of a healthy device's frames as missed and moved *every* tier to
  fallback.
- Every row of the failure-mode table has a test or a documented manual
  check: [`docs/failure-modes.md`](docs/failure-modes.md).
- Rate limiting on the backend that refuses **loudly**, with a `Retry-After`.
- Prometheus metrics; telemetry panel visible to everyone by default.
- **Not built:** the server-side physics worker pool. The detection is there
  and tested; the thing it would switch to is not. Across three device tiers
  down to an 8× CPU throttle the local pipeline holds 56–60 fps, so the
  fallback would be for a device slower than the benchmark can produce —
  untested code on the one path that sends pose-derived data over the
  network.

## Phase 8 — benchmarks, backend, deployment

Mostly done.

- All six benchmark experiments plus cold load, each with a reproduction
  script: [`bench/RESULTS.md`](bench/RESULTS.md).
- The sharpest finding: **halving the physics rate does not degrade recovery,
  it eliminates it** — 18% at 500 Hz, 0% at 250 Hz.
- The Optimus comparison the brief asked for was **not made**, because no
  number could have been put in that column honestly. The reasoning is in
  the results file rather than an empty cell.
- Cold load went from 4.34 s to **2.85 s** on broadband by de-duplicating
  the ONNX runtime and deferring the worker's models until the robot is on
  screen. At 10 Mbps it is 10.4 s and still misses the target.
- Go backend built and tested; not deployed.
- Frontend deployed to Vercel, **behind deployment protection**. One account
  setting stands between it and a public URL.

### Outstanding

1. Vercel deployment protection — needs turning off for the demo to be
   publicly reachable.
2. Backend and Postgres are not deployed. Nothing depends on them.
3. The policy plateaus and then regresses; LR annealing is the obvious next
   experiment.
