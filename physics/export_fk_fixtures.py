#!/usr/bin/env python3
"""Export forward-kinematics fixtures for the retargeting round-trip tests.

The analytical retargeter turns limb directions into robot joint angles. The
strongest test of that is a round trip: sample joint angles inside the robot's
limits, run MuJoCo forward kinematics to get the limb directions those angles
produce, and check the retargeter recovers the angles it started from.

This script produces the fixtures for that test. Generating them from MuJoCo
rather than from the retargeter's own math means the test compares the
implementation against the simulator, not against itself.

Usage: python physics/export_fk_fixtures.py [--samples 200]
"""

from __future__ import annotations

import argparse
import json
import pathlib

import mujoco
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
SOURCE = HERE / "generated" / "h1_web.xml"
OUT = REPO / "retarget" / "tests" / "fixtures" / "h1-fk.json"

JOINTS = [
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle",
    "torso",
    "left_shoulder_pitch", "left_shoulder_roll", "left_shoulder_yaw", "left_elbow",
    "right_shoulder_pitch", "right_shoulder_roll", "right_shoulder_yaw", "right_elbow",
]


def body_id(model, name):
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)


def site_id(model, name):
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name)


def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def frame_of(model, data, body):
    """Rotation matrix of a body, world <- body."""
    return data.xmat[body_id(model, body)].reshape(3, 3)


def limb_directions(model, data) -> dict:
    """Limb unit directions, each expressed in the frame it is solved in.

    Directions are link axes rather than the vectors between body origins.
    The two differ slightly on the arms, where the elbow link carries an
    18.5 mm lateral offset: the link axis is the actual kinematic axis the
    joint angles rotate, so solving against it is exact, while solving
    against the body-to-body vector bakes in a few degrees of error.
    """
    pelvis = frame_of(model, data, "pelvis")
    torso = frame_of(model, data, "torso_link")

    def axis(body, local):
        return frame_of(model, data, body) @ np.array(local, dtype=float)

    def in_pelvis(v):
        return pelvis.T @ unit(v)

    def in_torso(v):
        return torso.T @ unit(v)

    down = [0.0, 0.0, -1.0]
    forward = [1.0, 0.0, 0.0]

    out = {}
    for side in ("left", "right"):
        out[f"{side}Thigh"] = in_pelvis(axis(f"{side}_hip_pitch_link", down))
        out[f"{side}Shank"] = in_pelvis(axis(f"{side}_knee_link", down))
        out[f"{side}Foot"] = in_pelvis(axis(f"{side}_ankle_link", forward))
        out[f"{side}UpperArm"] = in_torso(axis(f"{side}_shoulder_yaw_link", down))
        out[f"{side}Forearm"] = in_torso(axis(f"{side}_elbow_link", down))

    # Torso yaw relative to the pelvis, as the direction the chest faces.
    out["torsoForward"] = in_pelvis(torso @ np.array([1.0, 0.0, 0.0]))
    return {k: [round(float(x), 9) for x in v] for k, v in out.items()}


def end_effectors(model, data) -> dict:
    """End-effector site positions in their chain's root frame.

    Legs are rooted at the pelvis and arms at the chest, matching the frames
    the IK solver works in.
    """
    # These have to match the chain definitions in export_joint_map.py: legs
    # end at the ankle joint, arms at the hand site.
    out = {}
    for chain, root, kind, name in [
        ("leftLeg", "pelvis", "body", "left_ankle_link"),
        ("rightLeg", "pelvis", "body", "right_ankle_link"),
        ("leftArm", "torso_link", "site", "left_hand"),
        ("rightArm", "torso_link", "site", "right_hand"),
    ]:
        rotation = frame_of(model, data, root)
        origin = data.xpos[body_id(model, root)]
        position = (
            data.xpos[body_id(model, name)]
            if kind == "body"
            else data.site_xpos[site_id(model, name)]
        )
        local = rotation.T @ (position - origin)
        out[chain] = [round(float(v), 9) for v in local]
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_path(str(SOURCE))
    data = mujoco.MjData(model)
    rng = np.random.default_rng(args.seed)

    joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in JOINTS]
    qpos_adr = [int(model.jnt_qposadr[j]) for j in joint_ids]
    ranges = np.array([model.jnt_range[j] for j in joint_ids])

    samples = []
    for i in range(args.samples):
        mujoco.mj_resetData(model, data)
        # Keep the root at the origin and upright so every direction below is
        # unambiguous; the retargeter solves in body-local frames anyway.
        data.qpos[:7] = [0, 0, 1.0, 1, 0, 0, 0]

        if i == 0:
            angles = np.zeros(len(joint_ids))  # the zero pose, always included
        else:
            # Stay a little inside the limits: exactly at a limit the joint is
            # a boundary case for the solver and for the clamp alike.
            low, high = ranges[:, 0], ranges[:, 1]
            margin = 0.05 * (high - low)
            angles = rng.uniform(low + margin, high - margin)
            # The knee must stay flexed enough that the leg is not a straight
            # line, where the knee axis is undefined.
            for knee in (3, 8):
                angles[knee] = max(angles[knee], 0.12)

        for adr, angle in zip(qpos_adr, angles):
            data.qpos[adr] = angle

        mujoco.mj_forward(model, data)
        samples.append(
            {
                "angles": {name: round(float(a), 9) for name, a in zip(JOINTS, angles)},
                "directions": limb_directions(model, data),
                "endEffectors": end_effectors(model, data),
            }
        )

    payload = {
        "source": "physics/generated/h1_web.xml",
        "generator": "physics/export_fk_fixtures.py",
        "seed": args.seed,
        "joints": JOINTS,
        "samples": samples,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload) + "\n")
    print(f"wrote {OUT.relative_to(REPO)} with {len(samples)} samples")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
