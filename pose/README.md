# Pose

2D-to-3D lifting: MediaPipe gives normalized image-space landmarks, and the
retargeting engine needs a 3D pose. This directory trains the small model
that bridges them, and exports it to ONNX for ONNX Runtime Web.

## Why lift at all

MediaPipe already emits world landmarks. They are noisy enough that
retargeting from them produces a visibly unsteady robot, particularly in
depth, and depth is exactly what decides whether a limb reads as reaching
forward or sideways. The lifting model is trained specifically on the
seventeen joints the retargeter reads, so its capacity goes where the robot
can use it.

Both paths stay live: if the lifting model fails to load, the worker falls
back to MediaPipe's world landmarks and the telemetry panel says so, rather
than the robot going still.

## Data

The CMU Graphics Lab Motion Capture Database — 2,512 usable clips, 112
subjects, free for all uses, no registration. See
[decision 8](../docs/decisions/0008-cmu-mocap-dataset.md) for why not
Human3.6M or AMASS.

There are no paired images and none are needed: the 2D half of each training
pair is produced by projecting a 3D pose through a randomized virtual camera,
so the camera is the augmentation and a single stored set of 3D poses
supports unlimited viewpoints.

## Reproducing the model

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# ~1 GB download, a few minutes
.venv/bin/python training/mocap/download.py --out data/cmu

# ~8 minutes: forward kinematics over every clip
.venv/bin/python pose/build_dataset.py --source data/cmu --out pose/data/cmu3d.npz

# ~11 minutes on an M-series laptop, no GPU cluster required
.venv/bin/python pose/train_lifting.py --dataset pose/data/cmu3d.npz --epochs 80

# score the exported ONNX file, not the PyTorch model
.venv/bin/python pose/eval_lifting.py --dataset pose/data/cmu3d.npz
```

`train_lifting.py` refuses to export a model that does not clear the
committed quality bar, so a bad run cannot quietly replace a good
checkpoint. Measured results are in `lifting-metrics.json` and
`../bench/RESULTS.md`.

## Validation split

Held out by **subject**, not by frame: every tenth subject. Consecutive mocap
frames are near-duplicates of each other, so a random frame split would score
the model on poses it had effectively memorized and report a number that has
nothing to do with generalization.

## Conventions

| | |
|---|---|
| Model input | 17 joints × (x, y), centred on the hip midpoint, divided by the projected torso length |
| Model output | 17 joints × (x, y, z) in metres, root-relative |
| Axes | x right, y down, z away from the camera — the same convention as MediaPipe's world landmarks |

The input normalization exists twice, once in `lifting_data.py` and once in
`web/src/pose/lifting.ts`. If the two drift apart the model keeps running and
produces plausible nonsense, so `export_lifting_fixtures.py` pins them
together and `web/tests/lifting.test.ts` fails when they disagree.
