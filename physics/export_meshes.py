#!/usr/bin/env python3
"""Export the H1 visual meshes as a single compressed glTF for the renderer.

Geometry is read from the compiled MuJoCo model rather than from the STL
files, so the vertices and the geom frames are exactly the ones MuJoCo uses.
Every visual geom becomes a node parented to a node named after its body; the
renderer then only has to copy body transforms out of the simulation each
frame and assign them to the matching node.

Meshes are decimated because the browser does not need 286k triangles of
machined detail to read as a humanoid.

Usage: python physics/export_meshes.py [--ratio 0.12]
"""

from __future__ import annotations

import argparse
import pathlib

import fast_simplification
import mujoco
import numpy as np
import trimesh

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
SOURCE = HERE / "h1" / "scene.xml"
OUT_GLB = REPO / "web" / "public" / "physics" / "h1.glb"


def mesh_for_geom(model: mujoco.MjModel, geom_id: int) -> trimesh.Trimesh:
    mesh_id = int(model.geom_dataid[geom_id])
    vert_start = int(model.mesh_vertadr[mesh_id])
    vert_count = int(model.mesh_vertnum[mesh_id])
    face_start = int(model.mesh_faceadr[mesh_id])
    face_count = int(model.mesh_facenum[mesh_id])

    vertices = model.mesh_vert[vert_start : vert_start + vert_count].astype(np.float64)
    faces = model.mesh_face[face_start : face_start + face_count].astype(np.int64)
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)


def decimate(mesh: trimesh.Trimesh, ratio: float) -> trimesh.Trimesh:
    if ratio >= 1.0 or len(mesh.faces) < 256:
        return mesh
    vertices, faces = fast_simplification.simplify(
        mesh.vertices.astype(np.float32),
        mesh.faces.astype(np.int32),
        target_reduction=1.0 - ratio,
    )
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ratio",
        type=float,
        default=0.12,
        help="fraction of triangles to keep per mesh",
    )
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_path(str(SOURCE))
    scene = trimesh.Scene()

    before = 0
    after = 0
    exported = 0

    for geom_id in range(model.ngeom):
        if model.geom_type[geom_id] != mujoco.mjtGeom.mjGEOM_MESH:
            continue

        body_id = int(model.geom_bodyid[geom_id])
        body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id)

        mesh = mesh_for_geom(model, geom_id)
        before += len(mesh.faces)
        mesh = decimate(mesh, args.ratio)
        after += len(mesh.faces)

        # Place the mesh in its body's frame; the renderer supplies the body
        # frame itself from the simulation each step.
        transform = np.eye(4)
        quat = model.geom_quat[geom_id]  # MuJoCo order: w x y z
        transform[:3, :3] = trimesh.transformations.quaternion_matrix(quat)[:3, :3]
        transform[:3, 3] = model.geom_pos[geom_id]

        scene.add_geometry(
            mesh,
            node_name=f"{body_name}__geom{geom_id}",
            geom_name=f"{body_name}__mesh{geom_id}",
            parent_node_name=scene.graph.base_frame,
            transform=transform,
            metadata={"body": body_name},
        )
        exported += 1

    OUT_GLB.parent.mkdir(parents=True, exist_ok=True)
    OUT_GLB.write_bytes(trimesh.exchange.gltf.export_glb(scene, include_normals=True))

    size = OUT_GLB.stat().st_size
    print(f"exported {exported} visual meshes")
    print(f"triangles {before} -> {after} ({after / before:.1%})")
    print(f"wrote {OUT_GLB.relative_to(REPO)} ({size / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
