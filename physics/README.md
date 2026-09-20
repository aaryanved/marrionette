# Physics

The robot is the [Unitree H1](https://www.unitree.com/h1/) description from
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie),
vendored under `h1/` with its original BSD-3-Clause licence. See
[decision 6](../docs/decisions/0006-unitree-h1-over-g1.md).

| | |
|---|---|
| Actuated joints | 19 (5 per leg, 4 per arm, 1 waist) |
| Generalized coordinates | 26 (`nq`), 25 velocities (`nv`) |
| Mass | 51.4 kg |
| Timestep | 2 ms (500 Hz) |
| Actuation | direct torque, per-joint limits from the description |

## Build steps

Both scripts need the Python environment from the repository root:

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

### `build_web_model.py`

Strips visual mesh geoms, swaps the textured ground for a plain plane, and
compiles to `web/public/physics/h1.mjb` (51 KB). It verifies that stripping
did not change the dynamics by rolling the full and stripped models out for
600 steps under identical random torques, and refuses to write the binary if
the joint trajectories diverge at all. See
[decision 7](../docs/decisions/0007-precompiled-physics-model.md).

```sh
.venv/bin/python physics/build_web_model.py
```

### `export_meshes.py`

Exports the visual meshes as one decimated glTF at
`web/public/physics/h1.glb` (1.0 MB, 286k triangles down to 44k). Geometry is
read from the compiled model so the vertices and geom frames are exactly the
ones MuJoCo uses; each node is named `<body>__geom<id>` so the renderer can
attach it to the right simulated body.

```sh
.venv/bin/python physics/export_meshes.py --ratio 0.12
```

Both outputs are committed, so a clean checkout of the web app runs without
the Python toolchain.

## Generated files

`generated/h1_web.xml` is the stripped MJCF, committed so the model the
browser runs can be read and diffed rather than only inspected as a binary.
