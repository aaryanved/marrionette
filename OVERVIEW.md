# MARIONETTE — technical overview

A browser page that watches you through a webcam and makes a physically
simulated Unitree H1 humanoid copy your upper body, in real time, with every
stage of inference running on your own machine.

Nothing here is a mock. The robot is a real MuJoCo model under a real
controller; when the controller is wrong the robot falls over, and several of
the numbers below record exactly that.

**Stack:** TypeScript, Python, Go. MediaPipe, ONNX Runtime Web, MuJoCo 3.13.0
(native + WASM), PyTorch, three.js, Vite, Playwright, Vitest, Vercel.

---

## 1. Scale

| | |
|---|---|
| Hand-written lines | **14,790** |
| TypeScript / TSX | 7,526 / 702 |
| Python | 4,198 |
| Go | 916 |
| JavaScript (build + bench) | 910 |
| CSS | 538 |
| Tracked files | 213 |
| Commits | 30 |
| Unit tests | **110** (37 retargeting, 28 control, 45 web) |
| End-to-end tests | **9** (Playwright, against a production build) |
| Go test functions | 8 |
| Architecture decision records | 15 |

By area:

| Area | Lines | Files |
|---|---|---|
| `training/` — RL environment, PPO, mocap ingest | 4,176 | 19 |
| `web/src/` — app, physics, render, UI | 4,056 | 33 |
| `retarget/` — analytical + IK + smoothing + tests | 2,247 | 17 |
| `control/` — PD, balance, support rig, observation | 1,105 | 9 |
| `api/` — Go backend | 916 | 10 |
| `pose/` — lifting model training and eval | 878 | 7 |
| `bench/` — six benchmark experiments | 760 | 6 |
| `physics/` — model compilation and asset export | 677 | 4 |
| `web/tests` + `e2e/` | 807 | 8 |

Largest single files: `training/envs/h1_balance.py` 648,
`web/src/physics/simulation.ts` 552, `web/src/runtime.ts` 528,
`web/src/render/robotScene.ts` 294, `retarget/src/analytical.ts` 270.

---

## 2. Pipeline

```
webcam → MediaPipe Pose (WASM, 33 landmarks)
       → 2D→3D lifting MLP (ONNX Runtime Web)
       → analytical retargeting (closed form, human limb axes → H1 joint axes)
       → damped-least-squares IK (per limb, null-space pull to analytical)
       → one-euro temporal filter
       → PD tracking control + contact-aware feed-forward   [500 Hz]
       → classical centre-of-mass feedback                  [500 Hz]
       → (optional) learned residual policy                 [50 Hz, ships off]
       → MuJoCo WASM, 2 ms timestep
       → three.js
```

Pose estimation, lifting, retargeting and the policy run in a WebWorker.
Physics and rendering run on the main thread. Pose data crosses as
transferable `Float32Array`s.

**Robot:** Unitree H1 from MuJoCo Menagerie (BSD-3-Clause). 19 actuated
joints, 51.4 kg, 2 ms physics timestep, 0.98 m pelvis height standing.

---

## 3. Measured performance

Apple M-series laptop, macOS 15, Chromium via Playwright. Device tiers
emulated with Chrome CPU throttling — this slows JS and WASM but **not** the
GPU, which is the main caveat on the table.

| Tier | CPU | Lift | Retarget | Physics/frame | Render | Physics | Dropped | **Latency p95** |
|---|---|---|---|---|---|---|---|---|
| high | 1× | 0.3 ms | 0.06 ms | 0.40 ms | 60 fps | 502 Hz | 1 | **19 ms** |
| mid | 4× | 0.3 ms | 0.06 ms | 1.54 ms | 60 fps | 505 Hz | 1 | **21 ms** |
| low | 8× | 0.4 ms | 0.07 ms | 3.38 ms | 56 fps | 490 Hz | 6 | **25 ms** |

Target was p95 under 80 ms. Latency is measured once per *pose* frame, from
the video frame's timestamp to the moment the frame that used it finishes
drawing — rendering the same pose twice does not make it fresher, so
per-render measurement would have flattered the number.

Every tier stayed on the local pipeline. No emulated tier tripped the
server-fallback threshold (three sustained seconds with a third of frames over
a 20 ms budget).

### Cold load

| Connection | Median | Transferred |
|---|---|---|
| 50 Mbps | **2,847 ms** | 25,575,928 bytes |
| 10 Mbps | **10,396 ms** | 25,575,928 bytes |

Measured from navigation start to the telemetry panel reporting physics
stepping — the moment you can press Push and see something happen, not first
paint. **Meets the 5 s target on broadband, misses it at 10 Mbps.**

Got from 4.34 s to 2.85 s by two changes: ONNX Runtime's 13.6 MB WASM was
being downloaded twice, once per JavaScript context, so the balance policy
moved into the worker that already had one (transfer 39.8 → 25.6 MB); and the
worker's models now begin downloading once the robot is on screen rather than
at page load, so 19 MB stops competing for the bandwidth of someone waiting to
see anything.

What remains is MuJoCo's 9.7 MB WASM, on the critical path by definition.

### Shipped payload

| Asset | Size |
|---|---|
| `pose_landmarker_lite.task` | 5.51 MB |
| `lifting.onnx` | 4.22 MB |
| `h1.glb` (decimated visual meshes) | 1.03 MB |
| `balance.onnx` | 0.38 MB |
| `sample-motion.json` (fallback clip) | 0.36 MB |
| `h1.mjb` (compiled physics model) | **0.05 MB** |
| `index.js` | 0.85 MB |
| `worker.js` | 0.07 MB |
| ORT WASM | 13.58 MB |
| MediaPipe WASM (SIMD / no-SIMD) | 10.64 / 10.00 MB |
| MuJoCo WASM | 9.70 MB |
| `web/dist` total | 61 MB |

The 0.05 MB physics model is the sharpest asset result: compiling a mesh-free
`.mjb` took the simulated model from **56 MB to 51 KB**. The compile script
proves the strip is dynamics-neutral by rolling the full and stripped models
out for 600 steps under identical random torques — measured divergence
**0.0** — and refuses to write the binary otherwise. Visual meshes ship
separately as one glTF, **286k triangles down to 44k**.

---

## 4. Pose and retargeting quality

### 2D→3D lifting model

Residual MLP, trained offline in PyTorch, exported to ONNX.

| | |
|---|---|
| Parameters | **1,099,827** |
| ONNX size | 4,424,879 bytes (4.22 MB) |
| Inference | **0.3–0.5 ms** in the browser |
| **MPJPE** | **74.8 mm** |
| Held-out samples scored | 40,000 |
| Quality bar enforced at export | 75.0 mm |
| Training epochs | 80 |
| Input noise during eval | 6.0 px |

Training data: CMU Graphics Lab Motion Capture Database — **2,512 clips, 112
subjects, 1,038,805 poses at 30 Hz**. Chosen over Human3.6M and AMASS because
it is free for all uses and needs no registration, so the whole pipeline is
reproducible by anyone.

There are no paired images. The 2D half of each training pair is projected
through a randomized virtual camera, so the camera *is* the augmentation.
Held out by subject, not by frame — consecutive mocap frames are
near-duplicates, and holding out by frame would have been self-scoring.
MPJPE is measured on the **exported ONNX file**, not the PyTorch model.

Per-joint error, in mm:

| nose | shoulders | elbows | wrists | hips | knees | ankles | heels | foot index |
|---|---|---|---|---|---|---|---|---|
| 84.1 | 64.0 / 68.4 | 77.3 / 80.9 | **99.0 / 101.2** | **16.6 / 16.6** | 64.1 / 63.2 | 87.3 / 86.6 | 90.9 / 87.4 | 94.6 / 89.7 |

Hips are 16.6 mm because they are the root. Error grows down each kinematic
chain, which is the expected shape. Flat across camera elevation —
**74.3 mm** at −10..5°, **74.0 mm** at 5..15°, **75.8 mm** at 15..30° — so
the randomized-camera augmentation did its job.

### Retargeting accuracy

Scored over 868 frames of retargeted CMU motion against the source.

| | Joint error mean | Joint error p95 | Left hand | Right hand |
|---|---|---|---|---|
| Analytical + IK | 5.71° | 15.3° | **83.6 mm** | **91.3 mm** |
| Analytical only | 5.47° | 14.7° | 116.7 mm | 128.9 mm |

By joint group, with IK: waist **2.33°**, knees **2.83°**, hips **3.09°**,
ankles **3.83°**, shoulders **8.14°**, elbows **12.70°**.

Joint error says the IK pass is slightly *worse*, and that is the correct
result rather than a defect: IK deliberately moves joints away from the
analytical angles to put a hand in the right place, so scoring it against
those angles penalises it for working. End-effector error is what the stage
exists to reduce, and there it is **28% better**.

Elbows are the worst group by a distance — end of the longest chain, least
authority (18 Nm), and they inherit every error upstream.

### Analytical solver, verified against MuJoCo

Legs solve `Rz(yaw)·Rx(roll)·Ry(pitch)`; arms solve
`Rx(tilt)·Ry(pitch)·Rx(roll−tilt)·Rz(yaw)` with tilt = 0.4363 rad read from
the model file. The multi-branch shoulder is handled by enumerating both roll
branches and both elbow hinge directions (4 candidates), shifting each angle
by whole turns onto the branch its joint can actually reach, and scoring
lexicographically: reachability first, tidiness second.

Against **200** joint configurations sampled inside the robot's limits and
run through MuJoCo's own forward kinematics:

- forward model matches MuJoCo to **< 1e-6** on every sample
- the solver reproduces the directions it was given to **< 1e-6** on every sample
- the chosen solution is always reachable, so clamping never changes it
- leg and waist angles recovered **exactly** (< 1e-6 rad)

Nothing about the robot is typed into TypeScript by hand. `export_joint_map.py`
generates the joint order, limits, torque limits, damping, segment lengths and
shoulder tilt from the MJCF, so limits cannot drift from the simulated model.

### IK stage

Damped least squares per limb, seeded with the analytical pose, null-space
term pulling back toward it. Measured in the regime it actually runs in —
asked to move an end effector by the 3–8 cm the robot/human limb ratio calls
for: **90% of solves converge in 2.3 iterations on average, mean residual
7 mm**, all four limbs well inside the 3 ms budget. A limb that hits the
iteration cap keeps its analytical angles for that frame and increments a
visible counter.

---

## 5. Control

### PD tracking with contact-aware feed-forward

`tau = kp(q_ref − q) − kd·q̇ + (qfrc_bias − filtered qfrc_constraint)`

Per-joint gains scaled to what each joint holds up: knees kp 250, hip pitch
200, torso 200, hip yaw/roll 150, shoulder pitch/roll 60, ankles 40, shoulder
yaw and elbow 25.

| Feed-forward term | Knee sag |
|---|---|
| None | — |
| `qfrc_bias` alone (the fixed-base arm answer) | **0.206 rad** |
| `qfrc_bias − qfrc_constraint` | **0.021 rad** |

`qfrc_bias` alone leaves the knees sagging because the floor is already
carrying most of the 51 kg. Gravity compensation is worth **2.6× on average
and 30× on the elbows** (0.0014 rad against 0.0436) — the honest way to state
it, because the term matters most where there is nothing but gravity to fight.

Joint tracking error while standing: **under 0.02 rad mean**; arms and waist
track to a thousandth of a radian.

### Why `bias − constraint` had to be filtered

Static equilibrium does say `actuator = bias − constraint`. But the constraint
force is a *result* of the torques, so fed back raw it closes a positive loop:
the legs push, the ground pushes back harder, and the robot bounces itself off
the floor.

| Feed-forward | Time to fall |
|---|---|
| None | 1.96 s |
| Raw `bias − constraint` | **1.37 s** (worse than nothing) |
| Low-pass filtered (α = 0.02) | **3.08 s**, knee error 0.012 rad |

### The robot cannot stand on its own, and that is the robot

H1 has **40 Nm ankles and 35 mm of foot behind the ankle**. In a neutral
stance its centre of mass sits about **12 mm** inside the rear support edge.
With its feet planted it cannot stay upright while its arms follow a person —
the CoM leaves the support polygon regardless of what the joints do.

| | Time upright |
|---|---|
| Static arms | 30 s |
| Arms following a person | **3.2 s** |
| Torso yaw alone | 6.1 s |
| Shoulders alone | 5.5 s |
| Elbows alone | 14.2 s |

Of 24 surveyed standing stances, exactly **one** survived settling.

### Classical centre-of-mass feedback

Ankles in the sagittal plane, hip rolls in the coronal, at the physics rate.
Gains: ankle position 25, ankle velocity 5, hip-roll position 25, hip-roll
velocity 5, output limit 0.5.

| | Time upright |
|---|---|
| PD alone | 3.2 s |
| PD + CoM feedback | **40 s** |

**The rate is the finding.** The identical gains are stable at 500 Hz and
*unstable* at the policy's 50 Hz, because 20 ms of delay is a large fraction
of the **0.31 s** time constant of a falling humanoid. That is also the
structural reason CoM feedback cannot be the learned policy's job — it has to
run inside the physics loop, not at the decision rate.

### Support rig, disclosed

Every humanoid in every lab spends its early life on a gantry. This one has
one: capped upright torque plus a horizontal catch force, drawn in the scene,
reported live in newtons, and switchable off in one click.

Constants: upright stiffness 200, upright damping 20, upright limit 150,
catch stiffness 800, catch damping 80, catch limit 0.25 body weights,
deadband 0.08.

| Configuration | Result |
|---|---|
| Rig + PD + CoM feedback | **stood 35 s**, 2 cm drift, peak lean 5.8°, **peak catch force 0 N** |
| Rig + first trained residual | fell at 27 s, peak lean 94° |
| No rig, PD + CoM feedback | fell at 6 s |
| No rig, PD alone | fell at 3.2 s |

The number that matters is the third in the first row: **standing undisturbed,
the rig's horizontal catch force is never used at all.** The rig holds the
pelvis upright at an average 12–15 Nm against actuators that carry 200. One
click removes it and the robot is on the floor in six seconds — that is the
honest baseline and it is in the UI on purpose.

### Push recovery, measured through the shipped page

Driven through the same button a visitor presses, judged three seconds later
by the same criterion the offline sweep uses — upright, pelvis above 0.6 m.
Four directions per magnitude.

| Push | 50 N | 100 N | 150 N | 200 N | 250 N | 300 N | 400 N |
|---|---|---|---|---|---|---|---|
| Recovered | **100%** | **100%** | 88% | 88% | 88% | 88% | **38%** |
| Peak rig assist | 115 N | 107 N | 126 N | 126 N | 126 N | 126 N | 126 N |

Eight trials per cell, so the flat 88% band is "most of them" rather than a
plateau. Everything to 100 N is absorbed; past roughly 400 N the robot goes
down.

The assist row is the caveat on the first. Standing undisturbed the catch
force is never used at all, but a push is exactly what it exists for, and it
saturates at its **126 N** cap from 150 N upwards. Recovery in this table is
the rig and the controller together — the no-rig rows above are what the
controller does alone.

---

## 6. Reinforcement learning — and why it ships switched off

This is the part of the project that did not work, and the measurements are
why I know that rather than suspect it.

### Setup

- **Residual** formulation: the policy adds a correction to the retargeted PD
  reference rather than replacing it. Residual authority capped per group —
  legs 0.25 rad, waist 0.12, arms 0.08.
- **110-dimensional observation**: projected gravity (3), root angular
  velocity (3), root linear velocity (3), joint position (19), joint velocity
  (19), reference (19), reference velocity (19), support-polygon offset (2),
  CoM velocity (2), foot contact (2), previous action (19).
- Environment **mirrors the browser exactly** — same model binary, same PD
  gains loaded from the same `control/gains.json`, same feed-forward term,
  same rig and balance constants, 50 Hz decisions over 500 Hz physics,
  20 s episodes.
- Reference motions retargeted by the **same TypeScript engine the browser
  runs**, bundled for Node with esbuild. A second Python implementation would
  have drifted, and the policy would be trained against references the demo
  never produces.
- Reference set: CMU filtered to people standing — **152 clips, 51,821 frames
  at 30 Hz**. Two thirds of the database rejected.
- Domain randomization on mass, friction and actuator strength, plus
  procedural pushes to 260 N.
- PPO in one readable file (251 lines). γ 0.995, lr 1e-4, 3 epochs,
  128 steps/env, entropy 0.0, target KL 0.015, initial log-std −3.5.
  Observation normalization is baked into the exported ONNX graph so the
  browser cannot disagree with training.
- **~10,000 environment steps/second on 8 CPU cores. No GPU.**

### What the runs did

**11 recorded runs, 37,273,600 total environment steps.**

The longest run: 7,700 iterations, **15,769,600 steps, ~27 minutes**. It
**peaked at 6,852,608 steps** (144-step episodes, 17.5% survival) and got
monotonically worse for the next nine million — 106 steps and **1.5%**
survival at the end, with mean squared residual drifting from 0.007 to 0.486.
The best checkpoint is the one that shipped.

The final run reached **307-step episodes** (against 195 before shrinking
residual authority from 0.8 rad to 0.25 and cutting initial exploration noise
3×) — and taking **no action at all** reaches 395.

### Three bugs found by reading diagnostics, not the reward curve

1. **Clip fraction was running at 0.80** — four fifths of every batch pinned
   to the clip boundary. KL-based early stopping plus a smaller step brought
   it to 0.19 with approx-KL 0.0166.
2. **The action penalty was too small to matter.** Mean squared residual
   wandered from 0.007 to 0.37 while survival got steadily *worse*. `w_action`
   0.05 → 0.5.
3. **Time-limit truncations were bootstrapped as failures**, teaching the
   critic that lasting a full episode was worth nothing. Added a `truncated`
   flag and a critic bootstrap.

### The decisive measurement

Against the **old PD-only baseline**, 192 trials per arm (8 magnitudes ×
8 directions × 3 repeats):

| Push | 0 N | 50 N | 100 N | 150 N | 200 N | 300 N | 400 N | 500 N | mean |
|---|---|---|---|---|---|---|---|---|---|
| Residual policy | 79% | 50% | 54% | 21% | 17% | 4% | 0% | 0% | **28.1%** |
| PD only | 25% | 17% | 13% | 13% | 4% | 0% | 0% | 0% | **8.9%** |

**3.2×** on recovery and 3.2× on simply staying upright undisturbed, at zero
cost in tracking accuracy (5.71° both arms) — which is the point of the
residual formulation. That result stands, and it is also mostly a measurement
of how bad that baseline was.

Then the classical CoM term went into the baseline and the baseline started
standing for 35 s. Re-measured against *that*, on the shipped control stack,
**384 trials per arm**:

| | Mean push recovery | Stands for |
|---|---|---|
| Classical baseline | **83.1%** | 25–35 s |
| + learned residual | **87.5%** | **8 s** |

**+4.4 points against a bar of +5. The gate refuses it, and it ships switched
off.** It buys a little on short pushes and costs most of the long-horizon
standing, because it was trained to rescue a robot that was already falling
and now fights a controller that is not.

That gate is the **third** bar this project has had and the first sensible
one. The first was "60% mean recovery, 90% at 100 N", written before anything
had been measured — **missed, and recorded as missed**. The second was set
from the policy's own numbers, which is a bar it clears by construction. Both
missed the only question worth asking: *is the robot better with this than
without it?* The gate is now relative, and it fails.

The switch is still in the UI. It is worth flipping to watch a policy trained
against the wrong baseline make a working controller worse — which is the
entire argument for residual formulations needing a baseline worth
residualising against.

### Generalization, and the sharpest result in the project

Training sampled pushes to 260 N. Past it:

| Push | 600 N | 750 N | 900 N |
|---|---|---|---|
| Recovery | **0%** | **0%** | **0%** |

No generalization at all, and it should not be dressed up: 600 N for 150 ms is
90 N·s into a 51 kg robot, about **1.8 m/s** of instantaneous velocity change.
Nothing with its feet planted recovers from that, and a policy that had
learned to would be telling me the simulation was wrong. The useful reading is
that recovery is already at 4% by 300 N, so it degrades smoothly to zero
rather than falling off a cliff at the training edge.

Recovery against physics rate:

| Physics rate | 500 Hz (shipped) | 250 Hz | 125 Hz |
|---|---|---|---|
| Mean recovery | **18.1%** | **0%** | **0%** |

**Halving the physics rate does not degrade recovery, it eliminates it.** The
policy was trained at 500 Hz against contact dynamics resolved at 2 ms; at
4 ms the contact solution is different enough that the learned residual is
simply wrong. Two consequences: the browser must hold 500 Hz, which is why the
physics loop caps its backlog rather than stretching its timestep under load;
and any future server-side fallback has to run the same rate, because one that
"degrades gracefully" to 250 Hz would deliver a robot that cannot balance at
all.

### What I would try next, in order

1. Anneal the learning rate — the longest run clearly wanted it, peaking at
   6.85M steps and declining for nine million more.
2. Behaviour-clone the classical controller first, so PPO starts at parity
   rather than below it.
3. Keep the rig-assist penalty the last run introduced — the first reward term
   that asked the policy for something the baseline was not already doing.

---

## 7. The night the robot fell over on load

It fell over on load, every time. Three separate faults, all found by
measuring rather than watching.

**It was jumping.** The robot started in MuJoCo's home keyframe — a deep
squat, knees at 0.8 rad — while the controller's reference is a near-straight
stance (knees 0.1). The PD controller saw a **0.7 rad** knee error at t=0, did
exactly what it was told with **174 Nm**, and launched the robot at
**1.02 m/s** upward. It spent **364 ms** airborne, came down badly, and fell
at 1.44 s. It now stands up in the pose the controller is about to track, feet
settled, which is where every training episode began.

**The policy's observation was built three ways training was not.** The CoM
history started at zeros, so the first observation reported a stationary robot
travelling at a metre a second. The reference-velocity term was always zero
because the same array was passed as both current and next. And the policy ran
once per rendered frame rather than at its trained 50 Hz, making it a
different controller on a 120 Hz display.

**Neither was enough, because the real problem was the robot** — §5 above.

---

## 8. Engineering decisions, each with the measurement behind it

15 ADRs. The ones with numbers attached:

| | Decision | Measured justification |
|---|---|---|
| 1 | Three-stage retargeting, not end-to-end learned | Each stage independently verifiable; analytical stage exact to 1e-6 against MuJoCo |
| 2 | Client-side by default | Camera and pose data never leave the browser; enforced by an e2e test |
| 3 | Self-host model, WASM, fonts | "Nothing leaves the browser" becomes a verifiable empty set |
| 6 | H1 over G1 | Fewer joints, and constraints tight enough that retargeting is a real projection problem |
| 7 | Precompiled mesh-free `.mjb` | 56 MB → 51 KB, divergence 0.0 over 600 steps under identical torques |
| 8 | CMU mocap | Free, no registration; 2,512 clips / 1,038,805 poses; whole pipeline reproducible |
| 9 | `bias − filtered constraint` | Knee sag 0.206 → 0.021 rad; unfiltered is *worse than nothing* (1.37 s vs 1.96 s) |
| 11 | Filter references to standing | 152 of ~2,512 clips survive |
| 13 | Ship fallback detection without the fallback | 56–60 fps at an 8× CPU throttle — the fallback would be for a device the benchmark cannot produce, and it is the one path that would send pose-derived data over the network |
| 14 | CoM feedback in the baseline, not the policy | 3.2 s → 40 s; same gains unstable at 50 Hz, stable at 500 Hz |
| 15 | Support rig, disclosed | Catch force idle 100% of undisturbed standing; upright torque 12–15 Nm of 200 |

### Cross-language contracts

The observation layout, the lifting model's input normalization and the
forward-kinematics model each exist in both Python and TypeScript. Fixtures
generated from the Python side pin them together in the TypeScript tests,
because a drift there never throws — it just leaves the model running and
quietly wrong.

They earned it immediately. The fixtures caught a **gravity projection using
the third column of the rotation matrix instead of the third row** — a bug
that would have had the policy describing a different robot — and an
off-by-one where `previousAction` and `previousCom` were captured after
`step()` instead of before.

### A false positive worth having

Device performance monitoring uses a rolling window, warm-up exclusion
(120 frames) and hysteresis. The frame budget was originally **16.7 ms** —
exactly the 60 fps frame time. A healthy device's frame deltas sit right on
that with jitter either side, so half of them counted as missed and **every
tier was being moved to the server fallback.** The budget is now 20 ms, with
an over-budget share of 0.34 sustained for 3 s to trip and 10 s to recover.

---

## 9. Privacy, by architecture

Built in from phase 1, not added later.

- Camera frames and raw pose data **never leave the device**. No endpoint
  accepts them.
- MediaPipe model, WASM runtimes and fonts are served from our own origin, so
  "nothing leaves the browser" is checkable as an empty set rather than a
  promise about third parties.
- The e2e suite asserts it: **no request leaves this origin during a live
  camera session.** The privacy claim is an automated test, not a paragraph.
- The no-camera fallback is a clip **generated by forward kinematics** (240
  frames, 8 s at 30 fps, 367 KB, marked `synthetic: true` inside the file),
  not a recording of a person. It also starts playing before any camera
  decision, so the permission flow cannot dead-end.

---

## 10. Reliability and testing

- **110 unit tests** including five that run the **shipped** MuJoCo WASM
  against the **shipped** `.mjb`: degrees of freedom match the source MJCF,
  the home keyframe stands at 0.98 m, the robot falls and settles without
  sinking through the floor, 2,500 steps of random torque stay finite, and a
  step costs under 1 ms.
- **9 e2e tests** against a production build, including "stands on its own
  with the rig barely helping", "falls over without the support rig, and Reset
  stands it up", and "keeps camera and pose data inside the browser".
- Benchmarks and e2e tests read the runtime's own diagnostics surface rather
  than measuring a falling robot from a screenshot.
- **Solver stability guard:** NaN, or any velocity past 500 rad/s, rolls back
  to the last good state and increments a visible fault counter.
- **Backlog cap** on the physics loop so a stalled tab does not repay hundreds
  of steps in one frame.
- Every row of the failure-mode table has a test or a documented manual check.
- CI on every push and PR: typecheck, unit tests, production build, Playwright.
- Go backend: `/healthz` and `/metrics`, Prometheus metrics, token-bucket rate
  limiting that refuses **loudly** with a `Retry-After`. Built and tested;
  **not deployed**, and nothing depends on it.

---

## 11. Honest ledger

Everything that missed its target, in one place.

| | |
|---|---|
| Learned residual beats the classical baseline | **No.** +4.4 points against a +5 bar. Ships switched off. |
| Cold load under 5 s | **2.85 s broadband, 10.40 s at 10 Mbps.** Misses at 10 Mbps. |
| Original 60% mean recovery / 90% at 100 N | **Missed** (28.1% / 54%). Target was written before anything was measured; recorded as missed rather than revised away. |
| Robot stands without a support rig | **No.** 6 s with CoM feedback, 3.2 s without. The rig is disclosed, capped, metered and removable. |
| Generalization past the training push range | **0%** at 600/750/900 N. |
| Comparison against a commercial humanoid's slope stability | **Not made.** No number could have gone in that column honestly — a simulated H1 taking a scripted impulse on flat ground with planted feet is a different quantity from slope stability on real hardware under a walking controller, and I could not verify the published figure from a primary source. The reasoning is in the results file instead of an empty cell. |
| Server-side physics fallback | **Deliberately not built.** Detection exists and is tested; §8, ADR 13. |
| Stepping | **Not implemented.** It is what would remove the need for a rig. |
| Go backend / Postgres deployed | **No.** |
| Public URL | Behind Vercel deployment protection — an account setting, not code. |

Two things I would change first if this continued: anneal the PPO learning
rate, and implement stepping so the rig can come off.

---

## 12. Reproducing all of it

```sh
npm ci
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

# Offline inputs (~25 minutes, mostly the 1 GB download)
.venv/bin/python training/mocap/download.py --out data/cmu
.venv/bin/python pose/build_dataset.py --source data/cmu --out pose/data/cmu3d.npz
.venv/bin/python training/motions/export_poses.py --source data/cmu \
    --out training/motions/generated
node training/motions/build-bundle.mjs
node training/motions/retarget.mjs
node training/motions/retarget.mjs --no-ik --out angles-analytical

# Benchmarks
npm run build -w web
npm run preview -w web -- --port 4173 --host 127.0.0.1 &
node bench/latency.mjs  --json bench/results/latency.json
node bench/coldload.mjs --json bench/results/coldload.json
node bench/pushes.mjs   --json bench/results/pushes.json --trials 2
.venv/bin/python bench/tracking.py --json bench/results/tracking.json
.venv/bin/python bench/recovery.py --checkpoint training/runs/<id>/best.pt \
    --json bench/results/recovery.json
```

Retraining the policy from scratch is about 20 minutes on 8 cores.

Every number in this document was produced by a script in `bench/`, by the
test suite, or by `git`/`wc` over the repository. Nothing is estimated and
nothing is rounded in the project's favour.
