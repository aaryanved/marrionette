# Marionette

Webcam motion capture driving a physically simulated humanoid robot, entirely
in the browser. Your video never leaves the tab.

> **Build status:** phase 2 of 8. Pose estimation, the camera fallback path,
> the privacy scaffold, and the physically simulated robot are in. The
> retargeting engine and the trained balance policy are not, so the robot
> does not yet follow you — it falls over, which is exactly what phase 2 is
> supposed to prove. `PROGRESS.md` is the authoritative record of what works
> today; nothing in this README describes software that does not exist.

## What it does today

Opening the page starts a bundled motion clip immediately — no onboarding, no
modal, no permission wall. Granting the camera switches the pipeline to live
MediaPipe pose estimation running as WASM in the tab, with a skeleton overlay
on the preview. Declining the camera leaves the clip running.

The centre of the page is a Unitree H1 humanoid simulated by MuJoCo compiled
to WASM: 19 actuated joints, 51.4 kg, stepping at 500 Hz under real gravity,
joint limits, and contact. There is no controller yet, so it collapses from
its home pose. Reset stands it back up.

## Privacy

Camera frames and pose data do not leave the browser. There is no upload path
for them, no analytics, and no third-party request of any kind: the WASM
runtime, the pose model, and the fonts are all served from this origin. The
claim is enforced by a test — `e2e/pipeline.spec.ts` grants the camera, runs a
live session, and fails if any request leaves the origin or carries a body.

Details: [`docs/privacy.md`](docs/privacy.md).

## Running it

```sh
npm install
npm run dev -w web       # http://127.0.0.1:5173
```

The dev server binds to `127.0.0.1` because `getUserMedia` requires a secure
context, and localhost qualifies.

## Tests

```sh
npm run typecheck        # retarget + web
npm test                 # unit tests
npx playwright install chromium
npx playwright test      # end-to-end, against a production build
```

The end-to-end suite builds the app and drives it in Chromium with a synthetic
camera device, so both the granted and the denied permission paths are covered
without hardware.

## Layout

| Path | What lives there |
|---|---|
| `web/` | React + TypeScript app, renderers, pose sources |
| `retarget/` | Retargeting engine and the shared skeleton definitions |
| `physics/` | MuJoCo humanoid model and the browser asset build |
| `control/` | PD controller and residual policy inference |
| `training/` | Offline PPO pipeline and evaluation |
| `api/` | Thin Go benchmark-results backend |
| `bench/` | Benchmark scripts and measured results |
| `docs/` | Architecture, retargeting, privacy, decision records |

## Offline toolchain

The committed browser assets (`h1.mjb`, `h1.glb`, the fallback clip) are
rebuilt with Python:

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python physics/build_web_model.py
.venv/bin/python physics/export_meshes.py
node web/scripts/generate-fallback-clip.mjs
```

A clean checkout does not need any of this to run the app; see
[`physics/README.md`](physics/README.md).

## Documentation

- [Architecture](docs/architecture.md)
- [Privacy](docs/privacy.md)
- [Decision records](docs/decisions/)
- [Progress log](PROGRESS.md)
