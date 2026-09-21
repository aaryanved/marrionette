# Marionette

Webcam motion capture driving a physically simulated humanoid robot, entirely
in the browser. Your video never leaves the tab.

![A Unitree H1 humanoid standing on a grid floor with one arm extended, following a tracked pose. An instrument panel on the left reports perception, control, simulation and per-stage timing; controls along the bottom offer a camera preview, a push pad and switches for the support rig and balance policy.](docs/screenshot.png)

Stand in front of a camera and a Unitree H1 — 19 actuated joints, 51 kg,
simulated by MuJoCo at 500 Hz under real gravity and contact — follows your
arms. Shove it with the Push control and watch it recover, or not. Pose
estimation, 3D lifting, retargeting, physics and control all run
client-side; the only thing that ever crosses the network is a benchmark
summary, and only if you ask it to.

**The robot is on a support rig, and the page says so.** A 51 kg biped with
40 Nm ankles cannot stay upright with its feet planted while its arms follow
a person — it goes down in about three seconds. So it is on a gantry, like
every humanoid in every lab, and the rig is capped, drawn in the scene,
reported live in newtons, and switchable off in one click. Standing
undisturbed it contributes **zero** horizontal force; it only holds the
pelvis upright.

**Live demo:**
[marrionette-rd11oz6pv-big-bhalla-codes-alot.vercel.app](https://marrionette-rd11oz6pv-big-bhalla-codes-alot.vercel.app)
— deployed and working, but currently behind Vercel's deployment
protection, so it asks for a login instead of loading. One toggle in the
project's settings makes it public; see [Deployment](#deployment).

## Privacy

Camera frames and pose data do not leave the browser. There is no upload
path for them, no analytics, no session recording, and no third-party
request of any kind: the WASM runtimes, the models and the fonts are all
served from this origin.

The claim is enforced by a test. `e2e/pipeline.spec.ts` grants the camera,
runs a live session, and fails if any request leaves the origin or carries a
request body at all. Details in [`docs/privacy.md`](docs/privacy.md).

## Architecture

![Pipeline from camera through pose estimation, lifting, retargeting, control and physics to the renderer](docs/architecture.svg)

The interesting part is the middle. Human and robot skeletons disagree about
bone lengths, joint ranges and degrees of freedom, so motion is transferred
in three stages that can each be measured on their own:

1. **Analytical retargeting** — closed-form decomposition of limb axes into
   the robot's joint axes. No iteration, no failure mode, 0.06 ms.
2. **IK correction** — damped least squares on end-effector targets scaled by
   limb-length ratio, with a null-space pull back towards the analytical
   pose. Converges in 2.7 iterations; hands land 28% closer than without it.
3. **Physics tracking control** — PD with a contact-aware feed-forward term,
   plus a learned residual for balance, because a kinematically valid pose
   can still be one the robot cannot hold.

Full write-up: [`docs/retargeting.md`](docs/retargeting.md).

## What the numbers actually are

| | |
|---|---|
| Camera-to-render latency | **19–25 ms p95** across three device tiers |
| Render / physics | **60 fps / 500 Hz** |
| Cold load | **2.85 s** on broadband, **10.4 s** at 10 Mbps |
| 2D→3D lifting | **74.8 mm** MPJPE on held-out subjects |
| Hand placement | **84–91 mm** from the person's, scaled |
| Standing | **35 s+**, 2 cm drift, rig catch force never used |
| Push recovery, in the page | **100%** to 100 N, ~80% to 300 N, 38% at 400 N |
| Unassisted, rig off | falls in **6 s** — one click away |

All of it reproducible by a script: [`bench/RESULTS.md`](bench/RESULTS.md).

## Known limitations

Stated plainly, because most of these are visible within a minute of using
it.

- **The robot is on a support rig.** Without it, H1 cannot stand while its
  arms follow a person: 3.2 s with PD alone, 6 s with centre-of-mass
  feedback. The rig holds the pelvis upright; it contributes no horizontal
  force at all while the robot is standing still, and it is capped so a
  500 N shove still puts the robot on the floor. Switchable off.
- **The learned balance policy ships switched off.** On 384 trials a side it
  recovers 87.5% of pushes against the classical controller's 83.1% — a real
  +4.4 points, under the +5 it has to clear — and it costs long-horizon
  standing, 8 s against 25. It was worth 3.2× against the old PD-only
  baseline that fell in three seconds, which is mostly a measurement of how
  bad that baseline was. Six training runs; the honest write-up is
  [experiment 8](bench/RESULTS.md).
- **Halving the physics rate eliminates the policy's recovery entirely** —
  18% at 500 Hz, 0% at 250 Hz. It learned against contact dynamics resolved
  at 2 ms.
- **The legs do not follow you.** They hold a neutral stance and balance. A
  webcam sees people shift weight and take small steps that a robot with
  planted feet cannot reproduce; replaying those angles walks the centre of
  mass out of the support polygon in about a second.
- **Reference motions are narrow.** Filtered to people standing, which
  rejects two thirds of the CMU database. The policy has never seen
  crouching, sitting or single-leg support.
- **The elbows track worst**, 12.7° against 2.3° at the waist: longest chain,
  least torque, every upstream error inherited.
- **The server-side physics fallback is not built.** The detection, the mode
  switch and the labelling are; the worker pool they would switch to is not.
  [Decision 13](docs/decisions/0013-fallback-not-implemented.md) explains why
  the measurements did not support building it.
- **Device tiers are emulated** with CPU throttling, which does not throttle
  the GPU. A weak GPU will do worse than the benchmark suggests.
- **No stepping.** The feet stay where they are. That is the single change
  that would remove the need for a rig, and it needs a reference pipeline
  that plans foot contacts rather than one that retargets joint angles.

## Running it

```sh
npm install
npm run dev -w web       # http://127.0.0.1:5173
```

The dev server binds to `127.0.0.1` because `getUserMedia` needs a secure
context, and localhost qualifies. A clean checkout runs without the Python
toolchain: the models, the compiled robot and the fallback clip are all
committed.

### Tests

```sh
npm run typecheck        # retarget, control, web
npm test                 # 110 unit tests
npx playwright install chromium
npx playwright test      # 9 end-to-end, against a production build
cd api && go test ./...  # backend
```

### Rebuilding the offline artifacts

```sh
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

# ~1 GB download, a few minutes
.venv/bin/python training/mocap/download.py --out data/cmu

# Lifting model: ~8 min to build the dataset, ~11 min to train
.venv/bin/python pose/build_dataset.py --source data/cmu --out pose/data/cmu3d.npz
.venv/bin/python pose/train_lifting.py --dataset pose/data/cmu3d.npz --epochs 80

# Reference motions, retargeted by the same engine the browser runs
.venv/bin/python training/motions/export_poses.py --source data/cmu --out training/motions/generated
node training/motions/build-bundle.mjs && node training/motions/retarget.mjs

# Balance policy: ~20 minutes on 8 cores, no GPU
.venv/bin/python -m training.train_balance --motions training/motions/generated \
    --steps 15000000 --workers 8
.venv/bin/python -m training.eval.validate_policy --checkpoint training/runs/<id>/best.pt --enforce
.venv/bin/python -m training.eval.export_onnx --checkpoint training/runs/<id>/best.pt

# Robot assets
.venv/bin/python physics/build_web_model.py
.venv/bin/python physics/export_meshes.py
```

Both training scripts refuse to export a model that misses their committed
quality bar, so a bad run cannot quietly replace a good checkpoint.

## Controls

| | |
|---|---|
| Arrow keys, or the pad | Push the robot's torso in that direction |
| Space, or Reset | Stand it back up |
| Support rig | Take the robot off the gantry and watch what happens |
| Balance policy | Switch the learned residual in; it ships off, and [why](bench/RESULTS.md) |

## Cameras

If you are on a Mac with an iPhone nearby, `getUserMedia` will very often
hand you the phone rather than the lens above your screen. The picker
prefers built-in cameras, lists everything it can see once permission has
been granted, remembers your choice, and follows devices arriving and
leaving mid-session.

## Deployment

The static frontend deploys to Vercel from `vercel.json`; the build is
`npm run build -w web` and the output is `web/dist`.

The current deployment is live and serving the build in this repository, but
sits behind Vercel's deployment protection, so it returns a login redirect
rather than the page. Turning that off is a project security setting and has
not been changed here — it is at **Project → Settings → Deployment
Protection → Vercel Authentication → Disabled**.

The thin Go backend and its Postgres are not deployed. Nothing in the demo
depends on them.

## Layout

| Path | |
|---|---|
| `web/` | React + TypeScript app, three.js renderer, workers |
| `retarget/` | Retargeting engine: analytical pass, IK, smoothing |
| `control/` | PD controller, observation contract, residual application |
| `physics/` | H1 model and the browser asset build |
| `pose/` | Lifting model: data, training, export, evaluation |
| `training/` | PPO pipeline, environment, motion ingestion |
| `api/` | Go benchmark-summary service |
| `bench/` | Benchmark scripts and measured results |
| `docs/` | Architecture, retargeting, privacy, failure modes, decisions |

## Documentation

- [Architecture](docs/architecture.md)
- [Retargeting](docs/retargeting.md) — the part with the most room to be wrong
- [Privacy](docs/privacy.md)
- [Failure modes](docs/failure-modes.md)
- [Decision records](docs/decisions/) — 13 of them, written as the decisions were made
- [Results](bench/RESULTS.md)
- [Progress log](PROGRESS.md)

## Licences

The Unitree H1 description is from
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie),
BSD-3-Clause, vendored with its licence in `physics/h1/`. Motion capture is
from the [CMU Graphics Lab Motion Capture Database](http://mocap.cs.cmu.edu/),
free for all uses.
