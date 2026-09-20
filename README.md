# Marionette

Webcam motion capture driving a physically simulated humanoid robot, entirely
in the browser. Your video never leaves the tab.

> **Build status:** phase 1 of 8. Pose estimation, the camera fallback path,
> and the privacy scaffold are in. The robot, the physics, the retargeting
> engine, and the trained balance policy are not yet. `PROGRESS.md` is the
> authoritative record of what works today; nothing in this README describes
> software that does not exist.

## What it does today

Opening the page starts a bundled motion clip immediately — no onboarding, no
modal, no permission wall. Granting the camera switches the pipeline to live
MediaPipe pose estimation running as WASM in the tab, with a skeleton overlay
on the preview and the tracked figure at full size on the stage. Declining the
camera leaves the clip running.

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
| `physics/` | MuJoCo humanoid config and WASM build setup |
| `control/` | PD controller and residual policy inference |
| `training/` | Offline PPO pipeline and evaluation |
| `api/` | Thin Go benchmark-results backend |
| `bench/` | Benchmark scripts and measured results |
| `docs/` | Architecture, retargeting, privacy, decision records |

## Documentation

- [Architecture](docs/architecture.md)
- [Privacy](docs/privacy.md)
- [Decision records](docs/decisions/)
- [Progress log](PROGRESS.md)
