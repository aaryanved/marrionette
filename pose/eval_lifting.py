#!/usr/bin/env python3
"""Evaluate the shipped lifting model on held-out subjects.

Loads the exported ONNX file — the exact artifact the browser downloads — and
scores it with ONNX Runtime rather than PyTorch, so what is measured is what
ships. Reports overall MPJPE plus a breakdown by joint and by camera
elevation, because a lifting model's error is not uniform and a single
average hides where it actually struggles.

Usage:
  python pose/eval_lifting.py --dataset pose/data/cmu3d.npz
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from pose.joints import JOINT_NAMES, NUM_JOINTS  # noqa: E402
from pose.lifting_data import CameraRanges, mpjpe_mm, project  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_MODEL = REPO / "web" / "public" / "models" / "lifting.onnx"
VALIDATION_MODULUS = 10


def run(session: ort.InferenceSession, inputs: np.ndarray) -> np.ndarray:
    outputs = []
    for start in range(0, len(inputs), 8192):
        chunk = inputs[start : start + 8192]
        outputs.append(session.run(None, {"keypoints2d": chunk})[0])
    return np.concatenate(outputs)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=pathlib.Path, required=True)
    parser.add_argument("--model", type=pathlib.Path, default=DEFAULT_MODEL)
    parser.add_argument("--noise-px", type=float, default=6.0)
    parser.add_argument("--samples", type=int, default=40000)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--json", type=pathlib.Path, default=None)
    args = parser.parse_args()

    data = np.load(args.dataset, allow_pickle=True)
    poses = data["poses"].astype(np.float32)
    subject = data["subject"]
    held_out = poses[(subject % VALIDATION_MODULUS) == 0]

    rng = np.random.default_rng(args.seed)
    if len(held_out) > args.samples:
        held_out = held_out[rng.choice(len(held_out), args.samples, replace=False)]

    session = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])

    inputs, targets = project(held_out, np.random.default_rng(args.seed), noise_px=args.noise_px)
    predicted = run(session, inputs)

    per_joint = np.linalg.norm(
        predicted.reshape(-1, NUM_JOINTS, 3) - targets.reshape(-1, NUM_JOINTS, 3), axis=-1
    ).mean(axis=0) * 1000.0

    # Error by camera elevation, evaluated on separate draws so each band is
    # scored on cameras actually inside it.
    by_elevation = {}
    for low, high in [(-10, 5), (5, 15), (15, 30)]:
        band_inputs, band_targets = project(
            held_out,
            np.random.default_rng(args.seed + int(high)),
            ranges=CameraRanges(elevation_deg=(float(low), float(high))),
            noise_px=args.noise_px,
        )
        by_elevation[f"{low}..{high}deg"] = round(
            mpjpe_mm(run(session, band_inputs), band_targets), 1
        )

    report = {
        "model": str(args.model.relative_to(REPO)),
        "model_bytes": args.model.stat().st_size,
        "samples": int(len(held_out)),
        "noise_px": args.noise_px,
        "mpjpe_mm": round(mpjpe_mm(predicted, targets), 1),
        "mpjpe_by_joint_mm": {
            name: round(float(value), 1) for name, value in zip(JOINT_NAMES, per_joint)
        },
        "mpjpe_by_camera_elevation_mm": by_elevation,
    }

    print(json.dumps(report, indent=2))
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
