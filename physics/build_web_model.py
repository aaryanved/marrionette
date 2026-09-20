#!/usr/bin/env python3
"""Compile the browser physics model.

The Menagerie H1 description carries ~14 MB of STL visual meshes. The browser
does not need any of them to simulate: every body has an explicit <inertial>,
and every collision geom is a primitive, so the visual meshes contribute
nothing to the dynamics. Rendering meshes is the renderer's job, and it gets
them as compressed glTF instead.

This script strips visual geometry and mesh assets from the MJCF, swaps the
textured ground for a plain plane, compiles the result to MuJoCo's binary
format, and verifies that the stripped model produces bit-comparable dynamics
to the full one before writing anything.

Usage: python physics/build_web_model.py
"""

from __future__ import annotations

import argparse
import copy
import pathlib
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
SOURCE = HERE / "h1" / "h1.xml"
OUT_XML = HERE / "generated" / "h1_web.xml"
OUT_MJB = REPO / "web" / "public" / "physics" / "h1.mjb"

# Keyframe from the Menagerie scene: a natural standing pose with the knees
# slightly bent, which is where the controller will hold the robot.
HOME_QPOS = (
    "0 0 0.98 1 0 0 0 "
    "0 0 -0.4 0.8 -0.4 "
    "0 0 -0.4 0.8 -0.4 "
    "0 0 0 0 0 0 0 0 0"
)

# End-effector sites. MuJoCo sites are massless and collision-free, so adding
# them cannot change the dynamics, and they give the IK stage and the renderer
# named points to aim at. Positions are the link tip offsets read off the
# Menagerie collision geometry.
SITES = {
    "left_elbow_link": ("left_hand", "0 0 -0.26"),
    "right_elbow_link": ("right_hand", "0 0 -0.26"),
    "left_ankle_link": ("left_foot", "0.06 0 -0.05"),
    "right_ankle_link": ("right_foot", "0.06 0 -0.05"),
    "torso_link": ("chest", "0 0 0.3"),
}

WEB_SCENE = """
  <visual>
    <global azimuth="160" elevation="-20"/>
  </visual>

  <worldbody>
    <geom name="floor" size="0 0 0.05" type="plane" rgba="0.3 0.32 0.36 1"/>
  </worldbody>

  <keyframe>
    <key name="home" qpos="{home}"/>
  </keyframe>
"""


def strip_visuals(tree: ET.ElementTree) -> ET.ElementTree:
    """Remove mesh assets and every geom that only exists to be looked at."""
    root = copy.deepcopy(tree.getroot())

    for parent in root.iter():
        for geom in list(parent.findall("geom")):
            if geom.get("class") == "visual" or geom.get("type") == "mesh":
                parent.remove(geom)

    for asset in root.findall("asset"):
        for mesh in list(asset.findall("mesh")):
            asset.remove(mesh)
        if len(asset) == 0:
            root.remove(asset)

    # The mesh directory no longer exists relative to the generated file.
    for compiler in root.findall("compiler"):
        compiler.attrib.pop("meshdir", None)

    for body in root.iter("body"):
        site = SITES.get(body.get("name", ""))
        if site is not None:
            name, pos = site
            ET.SubElement(body, "site", {"name": name, "pos": pos, "group": "4"})

    # The visual default class is now unused; leaving it would reference a
    # material that no longer has a texture behind it.
    for default in root.iter("default"):
        for child in list(default.findall("default")):
            if child.get("class") == "visual":
                default.remove(child)

    return ET.ElementTree(root)


def build_web_xml() -> str:
    stripped = strip_visuals(ET.parse(SOURCE))
    root = stripped.getroot()
    root.set("model", "h1_web")

    scene = ET.fromstring(f"<wrapper>{WEB_SCENE.format(home=HOME_QPOS)}</wrapper>")
    for element in scene:
        root.append(element)

    ET.indent(stripped, space="  ")
    return ET.tostring(root, encoding="unicode")


def compare_dynamics(full: mujoco.MjModel, web: mujoco.MjModel, steps: int = 600) -> float:
    """Roll both models out from the same perturbed state and compare."""
    assert full.nq == web.nq and full.nv == web.nv and full.nu == web.nu

    rng = np.random.default_rng(0)
    ctrl = rng.uniform(-1.0, 1.0, size=(steps, full.nu)) * 8.0

    trajectories = []
    for model in (full, web):
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, 0)
        # Nudge off the keyframe so contact and constraint paths are exercised.
        data.qvel[:6] = [0.15, -0.1, 0.0, 0.05, 0.1, -0.05]
        states = []
        for i in range(steps):
            data.ctrl[:] = ctrl[i]
            mujoco.mj_step(model, data)
            states.append(data.qpos.copy())
        trajectories.append(np.array(states))

    return float(np.abs(trajectories[0] - trajectories[1]).max())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tolerance",
        type=float,
        default=1e-9,
        help="maximum allowed qpos divergence over the verification rollout",
    )
    args = parser.parse_args()

    xml = build_web_xml()
    OUT_XML.parent.mkdir(parents=True, exist_ok=True)
    OUT_XML.write_text(xml)

    web_model = mujoco.MjModel.from_xml_path(str(OUT_XML))
    full_model = mujoco.MjModel.from_xml_path(str(HERE / "h1" / "scene.xml"))

    divergence = compare_dynamics(full_model, web_model)
    print(f"max |qpos| divergence over 600 steps: {divergence:.3e}")
    if divergence > args.tolerance:
        print(f"FAIL: stripping visuals changed the dynamics (> {args.tolerance:g})")
        return 1

    OUT_MJB.parent.mkdir(parents=True, exist_ok=True)
    mujoco.mj_saveModel(web_model, str(OUT_MJB))
    size = OUT_MJB.stat().st_size
    print(f"wrote {OUT_XML.relative_to(REPO)}")
    print(f"wrote {OUT_MJB.relative_to(REPO)} ({size / 1024:.0f} KB)")
    print(
        f"nq={web_model.nq} nv={web_model.nv} nu={web_model.nu} "
        f"nbody={web_model.nbody} ngeom={web_model.ngeom} "
        f"timestep={web_model.opt.timestep}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
