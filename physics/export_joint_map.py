#!/usr/bin/env python3
"""Export the robot's joint map and link geometry for the retargeting engine.

The retargeter needs the robot's joint order, joint limits, torque limits and
segment lengths. Hardcoding them in TypeScript would let them drift away from
the MJCF silently, so they are generated from the compiled model instead and
committed as JSON.

Usage: python physics/export_joint_map.py
"""

from __future__ import annotations

import json
import pathlib

import mujoco
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
SOURCE = HERE / "generated" / "h1_web.xml"
OUT = REPO / "retarget" / "src" / "generated" / "h1.json"


def body_id(model: mujoco.MjModel, name: str) -> int:
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)


def link_offset(model: mujoco.MjModel, name: str) -> list[float]:
    """Position of a body in its parent's frame."""
    return [round(float(v), 6) for v in model.body_pos[body_id(model, name)]]


def segment_length(model: mujoco.MjModel, child: str) -> float:
    return round(float(np.linalg.norm(model.body_pos[body_id(model, child)])), 6)


CHAINS = {
    "leftLeg": {
        "root": "pelvis",
        "bodies": [
            "left_hip_yaw_link",
            "left_hip_roll_link",
            "left_hip_pitch_link",
            "left_knee_link",
            "left_ankle_link",
        ],
        # The leg's IK end-effector is the ankle joint, not the foot site.
        # MediaPipe's end-of-leg landmark is the ankle, and the target
        # scaling compares robot reach against human reach: measuring one to
        # the sole and the other to the ankle makes the robot bend its knees
        # to reach a target that is too close.
        "site": None,
        "body": "left_ankle_link",
    },
    "rightLeg": {
        "root": "pelvis",
        "bodies": [
            "right_hip_yaw_link",
            "right_hip_roll_link",
            "right_hip_pitch_link",
            "right_knee_link",
            "right_ankle_link",
        ],
        "site": None,
        "body": "right_ankle_link",
    },
    "leftArm": {
        "root": "torso_link",
        "bodies": [
            "left_shoulder_pitch_link",
            "left_shoulder_roll_link",
            "left_shoulder_yaw_link",
            "left_elbow_link",
        ],
        "site": "left_hand",
    },
    "rightArm": {
        "root": "torso_link",
        "bodies": [
            "right_shoulder_pitch_link",
            "right_shoulder_roll_link",
            "right_shoulder_yaw_link",
            "right_elbow_link",
        ],
        "site": "right_hand",
    },
}


def export_chains(model: mujoco.MjModel) -> dict:
    """Kinematic chains for the IK stage.

    Each link carries its own pose in its parent's frame and the axis of the
    joint that drives it, which is everything a forward-kinematics pass and a
    geometric Jacobian need. Reading it from the compiled model keeps the IK
    solver and the simulation describing the same robot.
    """
    chains = {}
    for name, spec in CHAINS.items():
        links = []
        for body in spec["bodies"]:
            bid = body_id(model, body)
            joint = int(model.body_jntadr[bid])
            links.append(
                {
                    "body": body,
                    "joint": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint),
                    "pos": [round(float(v), 6) for v in model.body_pos[bid]],
                    # MuJoCo quaternion order: w, x, y, z.
                    "quat": [round(float(v), 6) for v in model.body_quat[bid]],
                    "axis": [int(round(v)) for v in model.jnt_axis[joint]],
                }
            )

        if spec["site"] is None:
            end_effector = {"body": spec["body"], "pos": [0.0, 0.0, 0.0]}
        else:
            site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, spec["site"])
            end_effector = {
                "site": spec["site"],
                "pos": [round(float(v), 6) for v in model.site_pos[site]],
            }

        chains[name] = {
            "root": spec["root"],
            "links": links,
            "endEffector": end_effector,
        }
    return chains


def main() -> int:
    model = mujoco.MjModel.from_xml_path(str(SOURCE))

    joints = []
    for actuator in range(model.nu):
        joint = int(model.actuator_trnid[actuator, 0])
        low, high = model.jnt_range[joint]
        joints.append(
            {
                "name": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint),
                # Index into MjData.ctrl and into the actuator ordering.
                "actuator": actuator,
                # Index into MjData.qpos / qvel. The free root occupies the
                # first 7 qpos and 6 qvel entries.
                "qposAdr": int(model.jnt_qposadr[joint]),
                "dofAdr": int(model.jnt_dofadr[joint]),
                "axis": [int(round(v)) for v in model.jnt_axis[joint]],
                "range": [round(float(low), 6), round(float(high), 6)],
                "torqueLimit": round(float(model.actuator_ctrlrange[actuator, 1]), 3),
                "damping": round(float(model.dof_damping[model.jnt_dofadr[joint]]), 6),
                "armature": round(float(model.dof_armature[model.jnt_dofadr[joint]]), 6),
            }
        )

    # Shoulder joint frames are tilted about X relative to the torso; the
    # analytical retargeting has to undo that before decomposing a direction.
    def tilt_about_x(name: str) -> float:
        quat = model.body_quat[body_id(model, name)]
        return round(float(2.0 * np.arctan2(quat[1], quat[0])), 6)

    payload = {
        "model": "unitree_h1",
        "source": "physics/generated/h1_web.xml",
        "generator": "physics/export_joint_map.py",
        "timestep": round(float(model.opt.timestep), 6),
        "mass": round(float(model.body_mass.sum()), 4),
        "nq": int(model.nq),
        "nv": int(model.nv),
        "nu": int(model.nu),
        "joints": joints,
        "segments": {
            "thigh": segment_length(model, "left_knee_link"),
            "shank": segment_length(model, "left_ankle_link"),
            "upperArm": segment_length(model, "left_shoulder_yaw_link")
            + segment_length(model, "left_elbow_link"),
            "hipHalfWidth": round(
                abs(float(model.body_pos[body_id(model, "left_hip_yaw_link")][1])), 6
            ),
            "shoulderHalfWidth": round(
                abs(float(model.body_pos[body_id(model, "left_shoulder_pitch_link")][1])), 6
            ),
            "pelvisToShoulder": round(
                float(model.body_pos[body_id(model, "left_shoulder_pitch_link")][2]), 6
            ),
        },
        "offsets": {
            "leftShoulderTilt": tilt_about_x("left_shoulder_pitch_link"),
            "rightShoulderTilt": tilt_about_x("right_shoulder_pitch_link"),
            "leftHipYawLink": link_offset(model, "left_hip_yaw_link"),
            "rightHipYawLink": link_offset(model, "right_hip_yaw_link"),
        },
        "chains": export_chains(model),
        "homeQpos": [round(float(v), 6) for v in model.key_qpos[0]],
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {OUT.relative_to(REPO)} with {len(joints)} joints")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
