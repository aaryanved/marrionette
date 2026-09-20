#!/usr/bin/env python3
"""Build the 3D pose dataset for the lifting model.

Walks an extracted CMU Motion Capture Database, runs forward kinematics over
every clip, and writes the joints the retargeting engine reads as a single
compressed array of root-relative 3D poses in metres.

Only 3D is stored. The 2D halves of the training pairs are generated during
training by projecting through randomized virtual cameras, so one dataset
supports any amount of camera augmentation without being rebuilt.

Usage:
  python pose/build_dataset.py --source <extracted-cmu-dir> --out pose/data/cmu3d.npz
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from pose.joints import CMU_SOURCE, JOINT_NAMES, LEFT_HIP, RIGHT_HIP  # noqa: E402
from training.mocap.cmu import (  # noqa: E402
    forward_kinematics,
    iter_clips,
    parse_amc,
    parse_asf,
)

# CMU motions are 120 Hz. Every 4th frame is 30 Hz, which matches the camera
# and removes the near-duplicate frames that would otherwise dominate.
DEFAULT_STRIDE = 4


def clip_poses(asf_path: pathlib.Path, amc_path: pathlib.Path, stride: int) -> np.ndarray | None:
    skeleton = parse_asf(asf_path)
    if any(name not in skeleton.bones for name in CMU_SOURCE.values()):
        return None

    frames = parse_amc(amc_path)
    if len(frames) < stride:
        return None

    poses = []
    for frame in frames[::stride]:
        positions = forward_kinematics(skeleton, frame)
        pose = np.array([positions[CMU_SOURCE[name]] for name in JOINT_NAMES])
        poses.append(pose)

    if not poses:
        return None

    poses = np.asarray(poses, dtype=np.float32)
    # Root-centre on the hip midpoint: the model predicts a pose, not a
    # position in the capture volume.
    root = (poses[:, LEFT_HIP] + poses[:, RIGHT_HIP]) / 2
    return poses - root[:, None, :]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, default=pathlib.Path("pose/data/cmu3d.npz"))
    parser.add_argument("--stride", type=int, default=DEFAULT_STRIDE)
    parser.add_argument("--limit-clips", type=int, default=0, help="0 means all")
    args = parser.parse_args()

    source = args.source
    if (source / "all_asfamc" / "subjects").is_dir():
        source = source / "all_asfamc" / "subjects"

    all_poses: list[np.ndarray] = []
    subjects: list[int] = []
    started = time.time()
    skipped = 0

    clips = list(iter_clips(source))
    if args.limit_clips:
        clips = clips[: args.limit_clips]

    for index, (asf, amc) in enumerate(clips):
        poses = clip_poses(asf, amc, args.stride)
        if poses is None:
            skipped += 1
            continue
        subject = int(asf.parent.name)
        all_poses.append(poses)
        subjects.append(subject)
        if (index + 1) % 200 == 0:
            frames = sum(len(p) for p in all_poses)
            print(
                f"{index + 1}/{len(clips)} clips, {frames} frames, "
                f"{time.time() - started:.0f}s",
                flush=True,
            )

    poses = np.concatenate(all_poses, axis=0)
    clip_subject = np.concatenate(
        [np.full(len(p), s, dtype=np.int16) for p, s in zip(all_poses, subjects)]
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        poses=poses.astype(np.float32),
        subject=clip_subject,
        joint_names=np.array(JOINT_NAMES),
        stride=args.stride,
    )

    size_mb = args.out.stat().st_size / 1e6
    print(
        f"wrote {args.out} — {len(poses)} poses from {len(all_poses)} clips "
        f"across {len(set(subjects))} subjects ({size_mb:.1f} MB, {skipped} clips skipped)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
