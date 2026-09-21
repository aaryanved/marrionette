#!/usr/bin/env python3
"""Benchmark 3: tracking error by joint group, with and without IK.

Two numbers, because they answer different questions.

*Joint error* is how far the robot's realized pose ends up from the pose the
retargeter asked for. Reported per joint group in degrees, because a single
whole-body average hides the thing that matters: the knees carry 51 kg and
the elbows carry an arm, and they do not miss by the same amount.

*End-effector error* is how far the robot's hands and feet end up from where
the person's are, scaled to the robot's proportions. This is the one the IK
stage exists to reduce, and the one that decides whether a reach reads as a
reach. Joint error alone would make the IK pass look like a regression: it
deliberately moves joints away from the analytical angles to put a hand in
the right place.

Usage:
  python bench/tracking.py --motions training/motions/generated --json bench/results/tracking.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from training.envs.h1_balance import (  # noqa: E402
    EnvConfig,
    H1BalanceEnv,
    PushSchedule,
    ReferenceLibrary,
)

REPO = pathlib.Path(__file__).resolve().parent.parent

JOINT_GROUPS = {
    "hips": ("hip_yaw", "hip_roll", "hip_pitch"),
    "knees": ("knee",),
    "ankles": ("ankle",),
    "waist": ("torso",),
    "shoulders": ("shoulder_pitch", "shoulder_roll", "shoulder_yaw"),
    "elbows": ("elbow",),
}


def group_of(name: str) -> str:
    for group, suffixes in JOINT_GROUPS.items():
        if any(name.endswith(suffix) for suffix in suffixes):
            return group
    return "other"


CHAIN_ROOTS = {
    "leftLeg": ("pelvis", "left_ankle_link"),
    "rightLeg": ("pelvis", "right_ankle_link"),
    "leftArm": ("torso_link", "left_hand"),
    "rightArm": ("torso_link", "right_hand"),
}


def end_effector_positions(env) -> dict[str, np.ndarray]:
    """Realized end-effector positions, in the frame the targets live in."""
    import mujoco

    out = {}
    for chain, (root, target) in CHAIN_ROOTS.items():
        root_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, root)
        rotation = env.data.xmat[root_id].reshape(3, 3)
        origin = env.data.xpos[root_id]

        body_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, target)
        if body_id >= 0:
            position = env.data.xpos[body_id]
        else:
            site_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_SITE, target)
            position = env.data.site_xpos[site_id]

        out[chain] = rotation.T @ (position - origin)
    return out


def load_targets(motions: pathlib.Path, stem: str):
    manifest = json.loads((motions / f"{stem}.json").read_text())
    if "targetBlob" not in manifest:
        return None, None
    chains = manifest["chains"]
    blob = np.fromfile(motions / manifest["targetBlob"], dtype=np.float32)
    return chains, blob.reshape(-1, len(chains), 3)


def measure(
    motions: pathlib.Path,
    stem: str,
    episodes: int,
    seed: int,
    neutral_legs: bool,
) -> dict:
    """Roll the PD controller out and record |reference - realized|.

    Only frames where the robot is still standing count: once it is falling,
    joint error is measuring the fall, not the controller.
    """
    reference = ReferenceLibrary(motions, stem=stem)
    env = H1BalanceEnv(
        reference,
        EnvConfig(pushes=PushSchedule(enabled=False), neutral_legs=neutral_legs),
        seed=seed,
    )

    chains, targets = load_targets(motions, stem)

    errors: list[np.ndarray] = []
    reach_errors: dict[str, list[float]] = {}
    standing_frames = 0
    total_frames = 0

    for _ in range(episodes):
        # Remember which slice of the reference this episode is tracking, so
        # the end-effector targets line up frame for frame.
        env.reset()
        offset = env._window_offset
        while True:
            _, _, done, info = env.step(np.zeros(env.action_size))
            total_frames += 1
            if not info["fell"]:
                target = env._window[min(env._step - 1, len(env._window) - 1)]
                errors.append(np.abs(env.data.qpos[env.qpos_adr] - target))
                standing_frames += 1

                if targets is not None and offset is not None:
                    frame = offset + min(env._step - 1, len(env._window) - 1)
                    if frame < len(targets):
                        realized = end_effector_positions(env)
                        for c, chain in enumerate(chains):
                            # Arms only: the legs deliberately hold a neutral
                            # stance rather than following the person, so a
                            # foot "error" here would be measuring a design
                            # decision, not the IK stage.
                            if "Leg" in chain:
                                continue
                            distance = float(
                                np.linalg.norm(realized[chain] - targets[frame, c])
                            )
                            reach_errors.setdefault(chain, []).append(distance)
            if done:
                break

    stacked = np.array(errors)
    per_joint = np.degrees(stacked.mean(axis=0))

    grouped: dict[str, list[float]] = {}
    for name, value in zip(env.joint_names, per_joint):
        grouped.setdefault(group_of(name), []).append(float(value))

    return {
        "reference": stem,
        "neutral_legs": neutral_legs,
        "episodes": episodes,
        "frames_scored": standing_frames,
        "frames_total": total_frames,
        "mean_error_deg": round(float(per_joint.mean()), 3),
        "p95_error_deg": round(float(np.degrees(np.percentile(stacked, 95))), 3),
        "by_group_deg": {
            group: round(float(np.mean(values)), 3) for group, values in sorted(grouped.items())
        },
        "by_joint_deg": {
            name: round(float(value), 3) for name, value in zip(env.joint_names, per_joint)
        },
        "end_effector_error_mm": {
            chain: round(float(np.mean(values)) * 1000, 1)
            for chain, values in sorted(reach_errors.items())
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motions", type=pathlib.Path,
                        default=REPO / "training" / "motions" / "generated")
    parser.add_argument("--episodes", type=int, default=12)
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--json", type=pathlib.Path, default=None)
    args = parser.parse_args()

    arms = [
        ("analytical + IK", "angles"),
        ("analytical only", "angles-analytical"),
    ]

    report = {"benchmark": "tracking-error", "arms": []}
    for label, stem in arms:
        if not (args.motions / f"{stem}.json").exists():
            print(f"skipping {label}: {stem}.json not found "
                  f"(run training/motions/retarget.mjs --no-ik --out {stem})")
            continue
        result = measure(args.motions, stem, args.episodes, args.seed, neutral_legs=True)
        result["arm"] = label
        report["arms"].append(result)
        print(
            f"{label:18s} joints mean {result['mean_error_deg']:6.3f} deg  "
            f"p95 {result['p95_error_deg']:6.3f} deg  "
            + "  ".join(f"{k} {v:.2f}" for k, v in result["by_group_deg"].items())
        )
        if result["end_effector_error_mm"]:
            print(
                " " * 18
                + "  hands  "
                + "  ".join(
                    f"{k} {v:.0f} mm" for k, v in result["end_effector_error_mm"].items()
                )
            )

    print()
    print(json.dumps(report, indent=2)[:400] + " ...")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n")
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
