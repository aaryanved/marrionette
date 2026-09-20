"""Read the CMU Graphics Lab Motion Capture Database.

The database ships as ASF skeleton files plus AMC motion files. An ASF gives
a bone hierarchy with each bone's rest direction, length and a fixed axis
rotation; an AMC gives per-frame Euler angles per bone. Forward kinematics
over the two produces 3D joint positions, which is all this project needs:
the lifting model trains on (projected 2D, 3D) pairs, and the RL pipeline
uses the same 3D trajectories as reference motions.

CMU was chosen over Human3.6M and AMASS because it is free for all uses and
needs no registration, so the training pipeline in this repository can be run
from a clean checkout by anyone. See docs/decisions/0008-cmu-mocap-dataset.md.

Coordinates follow the ASF convention: y up, lengths converted from the
file's 0.45-inch units into metres.
"""

from __future__ import annotations

import dataclasses
import pathlib
import re
from typing import Iterator

import numpy as np

# ASF lengths are in units of 1/0.45 inch. 2.54 cm per inch, metres out.
ASF_UNIT_TO_METRES = (1.0 / 0.45) * 2.54 / 100.0

AXIS_INDEX = {"x": 0, "y": 1, "z": 2}


def _rotation(axis: str, angle_rad: float) -> np.ndarray:
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)


def euler_to_matrix(angles_rad: np.ndarray, order: str = "xyz") -> np.ndarray:
    """Rotation matrix for intrinsic rotations applied in `order`.

    ASF states an axis order such as XYZ meaning "rotate about x, then y,
    then z", which composes as Rz @ Ry @ Rx.
    """
    matrix = np.eye(3)
    for axis in order:
        matrix = _rotation(axis, float(angles_rad[AXIS_INDEX[axis]])) @ matrix
    return matrix


@dataclasses.dataclass
class Bone:
    name: str
    direction: np.ndarray
    length: float
    axis: np.ndarray
    dof: list[str]
    parent: str | None = None
    children: list[str] = dataclasses.field(default_factory=list)

    @property
    def offset(self) -> np.ndarray:
        """Rest-pose vector from this bone's parent joint to its own."""
        return self.direction * self.length


@dataclasses.dataclass
class Skeleton:
    name: str
    bones: dict[str, Bone]
    root_order: list[str]

    @property
    def joint_names(self) -> list[str]:
        return list(self.bones.keys())


def _tokens(line: str) -> list[str]:
    return line.strip().split()


def parse_asf(path: pathlib.Path) -> Skeleton:
    lines = [line for line in path.read_text(errors="replace").splitlines()]
    bones: dict[str, Bone] = {
        "root": Bone(
            name="root",
            direction=np.zeros(3),
            length=0.0,
            axis=np.zeros(3),
            dof=["tx", "ty", "tz", "rx", "ry", "rz"],
        )
    }
    root_order: list[str] = ["tx", "ty", "tz", "rx", "ry", "rz"]

    section = None
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if stripped.startswith(":"):
            section = stripped.split()[0][1:]
            if section == "root":
                i += 1
                while i < len(lines) and not lines[i].strip().startswith(":"):
                    parts = _tokens(lines[i])
                    if parts and parts[0] == "order":
                        root_order = [p.lower() for p in parts[1:]]
                    i += 1
                continue
            i += 1
            continue

        if section == "bonedata" and stripped == "begin":
            name = ""
            direction = np.zeros(3)
            length = 0.0
            axis = np.zeros(3)
            dof: list[str] = []
            i += 1
            while i < len(lines) and lines[i].strip() != "end":
                parts = _tokens(lines[i])
                if not parts:
                    i += 1
                    continue
                key = parts[0]
                if key == "name":
                    name = parts[1]
                elif key == "direction":
                    direction = np.array([float(v) for v in parts[1:4]])
                elif key == "length":
                    length = float(parts[1])
                elif key == "axis":
                    axis = np.array([float(v) for v in parts[1:4]])
                elif key == "dof":
                    dof = [p.lower() for p in parts[1:]]
                i += 1
            bones[name] = Bone(
                name=name,
                direction=direction * ASF_UNIT_TO_METRES,
                length=length,
                axis=np.deg2rad(axis),
                dof=dof,
            )

        elif section == "hierarchy" and stripped and stripped not in {"begin", "end"}:
            parts = _tokens(stripped)
            parent, children = parts[0], parts[1:]
            for child in children:
                if child in bones:
                    bones[child].parent = parent
                    bones[parent].children.append(child)

        i += 1

    return Skeleton(name=path.stem, bones=bones, root_order=root_order)


def parse_amc(path: pathlib.Path) -> list[dict[str, list[float]]]:
    """Per-frame bone angle channels, in the order the AMC lists them."""
    frames: list[dict[str, list[float]]] = []
    current: dict[str, list[float]] | None = None

    for line in path.read_text(errors="replace").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith(":"):
            continue
        if re.fullmatch(r"\d+", stripped):
            if current is not None:
                frames.append(current)
            current = {}
            continue
        if current is None:
            continue
        parts = stripped.split()
        current[parts[0]] = [float(v) for v in parts[1:]]

    if current is not None:
        frames.append(current)
    return frames


def forward_kinematics(
    skeleton: Skeleton, frame: dict[str, list[float]]
) -> dict[str, np.ndarray]:
    """3D joint positions in metres for one AMC frame.

    Each bone contributes `C · R · C⁻¹` where C is its fixed axis rotation
    and R the frame's Euler rotation. A joint's position is the distal end of
    its own bone, which is the ASF convention: `lfemur` is the knee, not the
    hip.
    """
    positions: dict[str, np.ndarray] = {}
    rotations: dict[str, np.ndarray] = {}

    root_channels = frame.get("root", [0.0] * 6)
    root_values = dict(zip(skeleton.root_order, root_channels))
    root_translation = (
        np.array(
            [root_values.get("tx", 0.0), root_values.get("ty", 0.0), root_values.get("tz", 0.0)]
        )
        * ASF_UNIT_TO_METRES
    )
    root_rotation = np.deg2rad(
        [root_values.get("rx", 0.0), root_values.get("ry", 0.0), root_values.get("rz", 0.0)]
    )

    positions["root"] = root_translation
    rotations["root"] = euler_to_matrix(np.asarray(root_rotation))

    stack = list(skeleton.bones["root"].children)
    while stack:
        name = stack.pop()
        bone = skeleton.bones[name]
        parent = bone.parent or "root"

        angles = np.zeros(3)
        channels = frame.get(name, [])
        for value, dof in zip(channels, bone.dof):
            if dof.startswith("r"):
                angles[AXIS_INDEX[dof[1]]] = np.deg2rad(value)

        c = euler_to_matrix(bone.axis)
        local = c @ euler_to_matrix(angles) @ c.T
        rotations[name] = rotations[parent] @ local
        positions[name] = positions[parent] + rotations[name] @ bone.offset

        stack.extend(bone.children)

    return positions


def iter_clips(root: pathlib.Path) -> Iterator[tuple[pathlib.Path, pathlib.Path]]:
    """Yield (asf, amc) pairs for every motion in an extracted database."""
    for subject_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        asf = next(subject_dir.glob("*.asf"), None)
        if asf is None:
            continue
        for amc in sorted(subject_dir.glob("*.amc")):
            yield asf, amc
