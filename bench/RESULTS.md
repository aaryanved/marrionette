# Results

Every number here was produced by a script in this directory, on the commit
it was measured. Nothing is estimated and nothing is rounded in the
project's favour. Where a target was missed, the row says so.

**Machine:** Apple M-series laptop, macOS 15, Chromium via Playwright.
**Robot:** Unitree H1, 19 actuated joints, 51.4 kg, 2 ms physics timestep.

| Target | Result | |
|---|---|---|
| Camera-to-render p95 < 80 ms | **19–25 ms** across three device tiers | ✅ |
| Sustained 60 fps | **60 fps**, 56 fps at an 8× CPU throttle | ✅ |
| Physics 100 Hz+ | **500 Hz** | ✅ |
| IK convergence < 3 ms, < 10 iterations | **2.7 iterations**, well inside 3 ms | ✅ |
| Cold load < 5 s | **2.85 s** broadband; **10.4 s** at 10 Mbps | ⚠️ |
| Robot stays upright | **35 s+**, 2 cm drift, rig catch force never used | ✅ |
| Push recovery, in the page | **100%** to 100 N, 88% to 300 N, 38% at 400 N | ✅ |
| Tracking error per joint group | **5.7°** mean, 2.3–12.7° by group | ✅ reported |
| Learned residual beats the classical baseline | **No.** See experiment 8. | ❌ |

---

## 1. Camera-to-render latency, by stage and device tier

```sh
npm run build -w web && npm run preview -w web -- --port 4173 --host 127.0.0.1
node bench/latency.mjs --json bench/results/latency.json
```

Device tiers are emulated with Chrome CPU throttling. That slows JavaScript
and WASM but **not** the GPU, so a machine with a genuinely weak GPU will do
worse than the "low" row suggests. This is the main caveat on this table.

| Tier | CPU | Lift | Retarget | Physics/frame | Render | Physics | Dropped | **Latency p95** | Mode |
|---|---|---|---|---|---|---|---|---|---|
| high | 1× | 0.3 ms | 0.06 ms | 0.40 ms | 60 fps | 502 Hz | 1 | **19 ms** | on device |
| mid | 4× | 0.3 ms | 0.06 ms | 1.54 ms | 60 fps | 505 Hz | 1 | **21 ms** | on device |
| low | 8× | 0.4 ms | 0.07 ms | 3.38 ms | 56 fps | 490 Hz | 6 | **25 ms** | on device |

There is no policy column because the residual ships switched off
(experiment 8), so this is the control stack a visitor actually gets. The
physics cost per frame is the one column that scales with the throttle, 0.40
to 3.38 ms, which is expected: it is the only stage doing a fixed amount of
work per *frame* rather than per pose.

Latency is measured once per *pose* frame, from the video frame's timestamp
to the moment the frame that used it finishes drawing. Rendering the same
pose twice does not make it fresher, so per-render measurement would flatter
the number.

**Where the fallback threshold sits.** No emulated tier trips it. The
monitor moves a visitor off the local pipeline after three sustained seconds
with a third of frames over a 20 ms budget; at an 8× CPU throttle the page
still holds 56 fps. That is the evidence behind
[decision 13](../docs/decisions/0013-fallback-not-implemented.md): the
fallback would be built for a device slower than this benchmark can produce.

One thing this table caught: the budget was originally 16.7 ms, exactly the
60 fps frame time. A healthy device's frame deltas sit right on that with
jitter either side, so half of them counted as missed and *every* tier was
being moved to the server fallback.

## 2. Standing, and what the support rig contributes

```sh
node bench/watch.mjs --seconds 35
```

The robot is on a support rig — see
[decision 15](../docs/decisions/0015-support-rig.md) — so the first thing to
measure is how much of the standing is the robot's and how much is the rig's.

| Configuration | Result |
|---|---|
| Rig + PD + centre-of-mass feedback | **stood 35 s**, 2 cm drift, peak lean 5.8°, **peak catch force 0 N** |
| Rig + the first trained residual | fell at 27 s, peak lean 94° |
| No rig, PD + centre-of-mass feedback | fell at 6 s |
| No rig, PD alone | fell at 3.2 s |

The row that matters is the third number in the first line. **Standing
undisturbed, the rig's horizontal catch force is never used at all** — the
rig holds the pelvis upright and the robot's own ankles and hips do
everything else. The upright torque averages 12–15 Nm against actuators
that carry 200.

Taking the rig away is one click in the UI, and the robot is on the floor in
six seconds. That is the honest baseline and it is worth seeing.

## 2b. Push recovery, measured in the shipped page

```sh
node bench/pushes.mjs --trials 2
```

Four directions × 2 trials at each magnitude, driven through the same button
a visitor presses, judged three seconds later by the same criterion the
offline sweep uses.

| Push | 50 N | 100 N | 150 N | 200 N | 250 N | 300 N | 400 N |
|---|---|---|---|---|---|---|---|
| Recovered | **100%** | **100%** | 88% | 88% | 88% | 88% | **38%** |
| Peak rig assist | 115 N | 107 N | 126 N | 126 N | 126 N | 126 N | 126 N |

Eight trials per cell is a small sample, so the flat 88% from 150 to 300 N
should be read as "most of them" rather than as a plateau. The shape is what
counts: everything up to 100 N is absorbed, the middle band mostly holds, and
past about 400 N the robot goes down.

The assist row is the caveat on the first one. Standing undisturbed the rig's
horizontal catch force is never used (experiment 2), but a push is exactly the
case it exists for, and it saturates at its **126 N** cap from 150 N upwards.
Recovery in this table is the rig and the controller together; experiment 2's
no-rig rows are what the controller does alone.

## 3. Disturbance recovery in the training environment, by magnitude and direction

```sh
python bench/recovery.py --checkpoint training/runs/<id>/best.pt \
    --json bench/results/recovery.json
```

A trial settles the robot, pushes its torso for 150 ms, and asks three
seconds later whether it is still standing — upright, pelvis above 0.6 m.
Not "did not fall immediately". 192 trials per arm: 8 magnitudes × 8
directions × 3 repeats.

| Push | 0 N | 50 N | 100 N | 150 N | 200 N | 300 N | 400 N | 500 N | mean |
|---|---|---|---|---|---|---|---|---|---|
| Residual policy | 79% | 50% | 54% | 21% | 17% | 4% | 0% | 0% | **28.1%** |
| PD only | 25% | 17% | 13% | 13% | 4% | 0% | 0% | 0% | **8.9%** |

By direction, the policy is roughly even — 17% to 46% — with sideways pushes
(270°, 46%) surviving better than diagonal ones (315°, 17%). H1 has hip roll
for lateral correction and only 35 mm of foot behind the ankle for
sagittal, so that asymmetry is the robot's, not the policy's.

**The honest headline: the robot recovers about half the time from a 100 N
shove and essentially never from 400 N.** It also falls over on its own,
undisturbed, one time in five.

### Comparison to a commercial humanoid

The brief asked for a comparison against Tesla Optimus V3's published
slope-stability figures. **I have not made one**, because any number I put
in that column would mislead:

- This is a simulated H1 taking a scripted impulse on flat ground with its
  feet planted. Slope stability is a different quantity measured on
  different hardware under a walking controller.
- I could not verify Optimus's published specification from primary sources
  while writing this, and a benchmark table is the last place to put a
  half-remembered figure.

What a fair comparison would need: the same disturbance protocol — force,
duration, application point, recovery criterion — run on both systems.
Absent that, the row would be decoration.

## 4. Tracking error by joint group

```sh
node training/motions/retarget.mjs --no-ik --out angles-analytical
python bench/tracking.py --json bench/results/tracking.json
```

Two numbers, because they answer different questions.

| | Joint error (mean) | Joint error (p95) | Left hand | Right hand |
|---|---|---|---|---|
| Analytical + IK | 5.71° | 15.3° | **84 mm** | **91 mm** |
| Analytical only | 5.47° | 14.7° | 117 mm | 129 mm |

By joint group, with IK: waist 2.3°, knees 2.8°, hips 3.1°, ankles 3.8°,
shoulders 8.1°, **elbows 12.7°**.

Joint error says the IK pass is slightly *worse*, and that is the expected
result rather than a defect: IK deliberately moves joints away from the
analytical angles to put a hand in the right place, so measuring against
the analytical angles penalises it for working. End-effector error is the
one the stage exists to reduce, and there it is **28% better**.

The elbows are the worst group by a distance. They are at the end of the
longest chain, they carry the least authority (18 Nm), and they inherit
every error upstream of them.

## 5. Ablation: PD only against PD plus the residual policy

Same sweep as experiment 2, same 192 trials per arm.

| | Undisturbed | Mean recovery | Joint tracking |
|---|---|---|---|
| PD only | 25% | 8.9% | 5.71° |
| PD + residual | **79%** | **28.1%** | 5.71° |

The residual is worth **3.2×** on recovery and **3.2×** on simply staying
upright with nothing pushing it. It costs nothing in tracking accuracy,
which is the point of the residual formulation: the policy corrects balance
in the legs and leaves the arms to follow the person.

## 6. Generalization outside the training distribution

Training sampled pushes up to 260 N. This sweeps past it.

| Push | 600 N | 750 N | 900 N |
|---|---|---|---|
| Recovery | **0%** | **0%** | **0%** |

No generalization at all beyond roughly 300 N. This is not surprising and
should not be dressed up: a 600 N impulse for 150 ms is 90 N·s into a 51 kg
robot, about 1.8 m/s of instantaneous velocity change. Nothing with its feet
planted recovers from that, and a policy that had learned to would be
telling us the simulation was wrong.

The useful reading is where the curve dies: recovery is already at 4% by
300 N, so the policy degrades smoothly to zero rather than falling off a
cliff at the edge of its training range.

## 7. Frame-budget stress: recovery against physics rate

| Physics rate | 500 Hz (shipped) | 250 Hz | 125 Hz |
|---|---|---|---|
| Mean recovery | **18.1%** | **0%** | **0%** |

Sampled at 100/200/300 N, so the 500 Hz figure is lower than experiment 2's
mean, which includes the easy 0 N and 50 N cells.

**This is the sharpest result in the file.** Halving the physics rate does
not degrade recovery, it eliminates it. The policy was trained at 500 Hz
against contact dynamics resolved at 2 ms, and at 4 ms the contact solution
is different enough that the residual it learned is simply wrong.

Two consequences. The browser must hold 500 Hz, which is why the physics
loop caps its backlog rather than stretching its timestep under load. And
any future server-side fallback has to run the same rate — a fallback that
"degrades gracefully" to 250 Hz would deliver a robot that cannot balance
at all.

## 8. What the learned policy did not do

```sh
python -m training.eval.validate_policy \
    --checkpoint training/runs/<id>/best.pt --trials 6 --enforce
```

Six PPO runs went into the residual balance policy. The honest summary:
**it adds a real but small improvement on short pushes, costs long-horizon
standing, and does not clear the bar, so it ships switched off.**

The decisive measurement, 384 trials per arm on the shipped control stack:

| | Mean push recovery | Stands for |
|---|---|---|
| Classical baseline | **83.1%** | 25–35 s |
| + learned residual | **87.5%** | 8 s |

+4.4 points, against a bar of +5. The gate refuses it, which is what a gate
is for. It is also the third bar this project has had, and the first
sensible one: the original was 60% mean recovery, written before anything
was measured; the second was set from the policy's own numbers, which makes
it a bar the policy clears by construction. Both missed the only question
worth asking — is the robot better with this than without it?

The story in order:

1. Against a PD-only baseline that fell in 3.2 s, the policy was worth a
   great deal — 28.1% mean recovery against 8.9%, 79% undisturbed against
   25%. That is experiment 5 and it stands. It is also a measurement of how
   bad the baseline was.
2. Then the classical centre-of-mass term went into the baseline, and the
   baseline started standing for 35 s. Measured against *that*, the same
   policy is a regression: 27 s against 35, because it was trained to
   rescue a robot that was already falling and now fights a controller that
   is not.
3. Retraining against the new baseline did not recover it. The best run
   reached 263-step episodes where taking no action at all reaches 395.

Why it is hard is not mysterious. A residual on a baseline that already
works starts at zero advantage and every bit of exploration noise is a
disturbance to a marginally stable system. Shrinking the residual authority
from 0.8 rad to 0.25 and the initial exploration noise by a factor of three
helped — 281-step episodes against 195 — and still did not close the gap.

What I would try next, in order: anneal the learning rate, which the first
run clearly wanted (it peaked at 6.85M steps and got worse for the next
nine million); behaviour-clone the classical controller first so PPO starts
at parity rather than below it; and give the policy a reward term it can
actually move, which the last run started doing by penalising rig assist.

The switch is in the UI. It is worth flipping to see a policy trained
against the wrong baseline make a working controller worse — that is the
whole argument for residual formulations having a baseline worth residualising
against.

## 9. Cold load

```sh
node bench/coldload.mjs --json bench/results/coldload.json
```

Measured from navigation start to the telemetry panel reporting physics
stepping — the moment a visitor can press Push and see something happen,
not first paint.

| Connection | Median | Transferred |
|---|---|---|
| 50 Mbps | **2.85 s** | 25.6 MB |
| 10 Mbps | **10.40 s** | 25.6 MB |

Meets the five-second target on broadband. **Misses it at 10 Mbps**, and no
amount of framing changes that.

What got it from 4.34 s to 2.85 s: ONNX Runtime's 14 MB WASM was being
downloaded twice, once per JavaScript context, so the balance policy moved
into the worker that already had one. And the worker's models now start
downloading once the robot is on screen rather than at page load, so 19 MB
stops competing for the bandwidth of someone waiting to see anything.

What remains is MuJoCo's 10 MB WASM, which is on the critical path by
definition: there is no robot without it.

---

## Reproducing all of this

```sh
npm ci
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

# Offline inputs (~25 minutes, mostly the 1 GB download)
.venv/bin/python training/mocap/download.py --out data/cmu
.venv/bin/python pose/build_dataset.py --source data/cmu --out pose/data/cmu3d.npz
.venv/bin/python training/motions/export_poses.py --source data/cmu --out training/motions/generated
node training/motions/build-bundle.mjs
node training/motions/retarget.mjs
node training/motions/retarget.mjs --no-ik --out angles-analytical

# Benchmarks
npm run build -w web
npm run preview -w web -- --port 4173 --host 127.0.0.1 &
node bench/latency.mjs  --json bench/results/latency.json
node bench/coldload.mjs --json bench/results/coldload.json
.venv/bin/python bench/tracking.py --json bench/results/tracking.json
.venv/bin/python bench/recovery.py --checkpoint training/runs/<id>/best.pt \
    --json bench/results/recovery.json
```

Retraining the policy from scratch is about 20 minutes on 8 cores; see
`PROGRESS.md` for what that run actually did, including where it peaked and
where it got worse.
