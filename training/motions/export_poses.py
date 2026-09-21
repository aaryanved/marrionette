#!/usr/bin/env python3
"""Export CMU clips as contiguous 3D pose sequences for retargeting.

The lifting dataset shuffles poses into one pool; reference motions need the
opposite — clips kept whole and in order, because the policy is learning to
track motion through time.

Writes a raw float32 blob plus a JSON manifest, which is the handoff to the
Node retargeting step. Raw rather than npz because the next stage is
JavaScript, and a flat buffer is the one format both sides agree on without
a dependency.

Usage:
  python training/motions/export_poses.py --source data/cmu --out training/motions/generated
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from pose.joints import CMU_SOURCE, JOINT_NAMES, LEFT_HIP, RIGHT_HIP  # noqa: E402
from training.mocap.cmu import (  # noqa: E402
    forward_kinematics,
    iter_clips,
    parse_amc,
    parse_asf,
)

# CMU is 120 Hz; the control loop and the camera are 30.
STRIDE = 4
FPS = 30

# Clips shorter than this have no useful motion in them; longer ones are
# usually a single take that drifts far from anything a person does in front
# of a webcam.
MIN_FRAMES = 60
MAX_FRAMES = 1200


# Parsing an AMC is the slow part and a few CMU takes run for minutes. A
# size check skips them before any work happens; nothing a person does in
# front of a webcam needs a five-minute reference.
MAX_AMC_BYTES = 6_000_000


def clip_poses(asf_path: pathlib.Path, amc_path: pathlib.Path) -> np.ndarray | None:
    if amc_path.stat().st_size > MAX_AMC_BYTES:
        return None

    skeleton = parse_asf(asf_path)
    if any(name not in skeleton.bones for name in CMU_SOURCE.values()):
        return None

    frames = parse_amc(amc_path)[::STRIDE][:MAX_FRAMES]
    if len(frames) < MIN_FRAMES:
        return None

    # Forward kinematics once per frame, then index the joints out of it.
    poses = np.empty((len(frames), len(JOINT_NAMES), 3), dtype=np.float32)
    for f, frame in enumerate(frames):
        positions = forward_kinematics(skeleton, frame)
        for j, name in enumerate(JOINT_NAMES):
            poses[f, j] = positions[CMU_SOURCE[name]]

    root = (poses[:, LEFT_HIP] + poses[:, RIGHT_HIP]) / 2
    return poses - root[:, None, :]


def standing_score(poses: np.ndarray) -> dict[str, float]:
    """Summarise how much a clip looks like a person standing in a room.

    The demo is driven by someone in front of a webcam: upright, on both
    feet, moving their arms and turning. CMU is mostly locomotion, floor
    work and sports, and a balance policy trained to track a reference that
    spends its time in a deep crouch learns to crouch. These numbers are
    what the filter below keys on.
    """
    index = {name: i for i, name in enumerate(JOINT_NAMES)}
    hip = (poses[:, index["leftHip"]] + poses[:, index["rightHip"]]) / 2
    shoulder = (poses[:, index["leftShoulder"]] + poses[:, index["rightShoulder"]]) / 2

    flexions = []
    for side in ("left", "right"):
        upper = poses[:, index[f"{side}Knee"]] - poses[:, index[f"{side}Hip"]]
        lower = poses[:, index[f"{side}Ankle"]] - poses[:, index[f"{side}Knee"]]
        direct = poses[:, index[f"{side}Ankle"]] - poses[:, index[f"{side}Hip"]]
        a = np.linalg.norm(upper, axis=1)
        b = np.linalg.norm(lower, axis=1)
        c = np.linalg.norm(direct, axis=1)
        cosine = np.clip((a**2 + b**2 - c**2) / (2 * a * b), -1.0, 1.0)
        flexions.append(np.pi - np.arccos(cosine))
    knee = float(np.median(np.concatenate(flexions)))

    # Torso vertical, in the pose's own units: shoulders well above hips.
    torso = shoulder - hip
    uprightness = float(np.median(torso[:, 1] / (np.linalg.norm(torso, axis=1) + 1e-6)))

    # How much the hips travel vertically, relative to leg length: jumping,
    # sitting and floor work all show up here.
    leg = float(np.median(np.linalg.norm(poses[:, index["leftAnkle"]] - poses[:, index["leftHip"]], axis=1)))
    bob = float(np.percentile(hip[:, 1], 95) - np.percentile(hip[:, 1], 5)) / max(leg, 1e-6)

    return {"knee": knee, "upright": uprightness, "bob": bob}


# A clip is kept when the person spends it upright on both feet. The knee
# threshold is the important one: CMU's median knee flexion is 0.60 rad
# across everything, and a reference that crouches teaches the policy to
# crouch.
MAX_MEDIAN_KNEE_RAD = 0.45
MIN_UPRIGHTNESS = 0.9
MAX_HIP_BOB = 0.35


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--max-clips", type=int, default=1200)
    parser.add_argument("--subject-stride", type=int, default=3,
                        help="take every Nth subject, for variety without bulk")
    args = parser.parse_args()

    source = args.source
    if (source / "all_asfamc" / "subjects").is_dir():
        source = source / "all_asfamc" / "subjects"

    clips = list(iter_clips(source))
    subjects = sorted({asf.parent.name for asf, _ in clips})
    keep = set(subjects[:: args.subject_stride])
    clips = [pair for pair in clips if pair[0].parent.name in keep][: args.max_clips]

    sequences: list[np.ndarray] = []
    names: list[str] = []
    rejected: list[tuple[str, dict[str, float]]] = []
    started = time.time()
    for index, (asf, amc) in enumerate(clips):
        poses = clip_poses(asf, amc)
        if poses is None:
            continue

        score = standing_score(poses)
        if (
            score["knee"] > MAX_MEDIAN_KNEE_RAD
            or score["upright"] < MIN_UPRIGHTNESS
            or score["bob"] > MAX_HIP_BOB
        ):
            rejected.append((f"{asf.parent.name}/{amc.stem}", score))
            continue

        sequences.append(poses)
        names.append(f"{asf.parent.name}/{amc.stem}")
        if len(sequences) % 25 == 0:
            frames = sum(len(s) for s in sequences)
            print(
                f"  {index + 1}/{len(clips)} clips scanned, {len(sequences)} kept, "
                f"{frames} frames, {time.time() - started:.0f}s",
                flush=True,
            )

    stacked = np.concatenate(sequences, axis=0)
    offsets = np.cumsum([0] + [len(s) for s in sequences]).tolist()

    args.out.mkdir(parents=True, exist_ok=True)
    blob = args.out / "poses3d.f32"
    stacked.astype(np.float32).tofile(blob)

    manifest = {
        "blob": blob.name,
        "fps": FPS,
        "jointNames": JOINT_NAMES,
        "jointCount": len(JOINT_NAMES),
        "frameCount": int(len(stacked)),
        "clips": [
            {"name": name, "start": int(a), "end": int(b)}
            for name, a, b in zip(names, offsets[:-1], offsets[1:])
        ],
    }
    (args.out / "poses3d.json").write_text(json.dumps(manifest, indent=1) + "\n")

    print(
        f"wrote {len(sequences)} clips, {len(stacked)} frames "
        f"({blob.stat().st_size / 1e6:.1f} MB) from {len(keep)} subjects; "
        f"{len(rejected)} clips rejected as not-standing"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
