#!/usr/bin/env python3
"""Export fixtures that pin the browser's input normalization to Python's.

The lifting model is trained on 2D inputs normalized one way in Python and
fed 2D inputs normalized another way in TypeScript. If those two ever drift
apart the model still runs, still produces plausible-looking numbers, and is
quietly wrong. These fixtures make the drift a test failure instead.

Each fixture carries landmarks as MediaPipe would emit them — x normalized
against frame width, y against frame height, both in [0, 1] — alongside the
normalized vector Python produces from the same projection.

Usage: python pose/export_lifting_fixtures.py
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from pose.joints import JOINT_NAMES, MEDIAPIPE_INDEX  # noqa: E402
from pose.lifting_data import CameraRanges, camera_basis, normalize_2d, sample_cameras  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parent.parent
OUT = REPO / "web" / "tests" / "fixtures" / "lifting-normalization.json"

IMAGE_WIDTH = 1280
IMAGE_HEIGHT = 720


def main() -> int:
    dataset = REPO / "pose" / "data" / "cmu3d.npz"
    if not dataset.exists():
        raise SystemExit(
            f"{dataset} not found; run pose/build_dataset.py first "
            "(see pose/README.md)"
        )

    data = np.load(dataset, allow_pickle=True)
    poses = data["poses"].astype(np.float64)

    rng = np.random.default_rng(99)
    picks = rng.choice(len(poses), 12, replace=False)
    selected = poses[picks]

    azimuth, elevation, roll, distance, focal, target = sample_cameras(
        len(selected), rng, CameraRanges()
    )
    rotation, position = camera_basis(azimuth, elevation, roll, distance, target)

    camera_points = np.einsum("nij,nkj->nki", rotation, selected) + np.einsum(
        "nij,nj->ni", rotation, -position
    )[:, None, :]
    depth = np.clip(camera_points[..., 2], 0.3, None)
    pixels = camera_points[..., :2] / depth[..., None] * focal[:, None, None]

    # Place the projection inside an image, then normalize the way MediaPipe
    # does: x by width, y by height.
    centred = pixels + np.array([IMAGE_WIDTH / 2, IMAGE_HEIGHT / 2])
    landmarks = centred / np.array([IMAGE_WIDTH, IMAGE_HEIGHT])

    normalized = normalize_2d(pixels).reshape(len(selected), -1)

    fixtures = []
    for i in range(len(selected)):
        fixtures.append(
            {
                # Sparse map: only the joints the lifting model reads, keyed
                # by their MediaPipe landmark index.
                "landmarks": {
                    str(MEDIAPIPE_INDEX[name]): [
                        round(float(landmarks[i, j, 0]), 9),
                        round(float(landmarks[i, j, 1]), 9),
                    ]
                    for j, name in enumerate(JOINT_NAMES)
                },
                "expected": [round(float(v), 7) for v in normalized[i]],
            }
        )

    payload = {
        "generator": "pose/export_lifting_fixtures.py",
        "imageWidth": IMAGE_WIDTH,
        "imageHeight": IMAGE_HEIGHT,
        "aspect": IMAGE_WIDTH / IMAGE_HEIGHT,
        "joints": JOINT_NAMES,
        "fixtures": fixtures,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=1) + "\n")
    print(f"wrote {OUT.relative_to(REPO)} with {len(fixtures)} fixtures")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
