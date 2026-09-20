# 7. Ship a precompiled, mesh-free model to the browser

Status: accepted

## Decision

`physics/build_web_model.py` strips the visual mesh geoms from the H1 MJCF and
compiles the result to MuJoCo's `.mjb` binary, which is what the browser
downloads: 51 KB rather than the 14 MB of STL the description carries.
Rendering meshes are exported separately by `physics/export_meshes.py` as a
single decimated glTF (1.0 MB, 44k triangles).

## Alternatives considered

- **Ship the MJCF and the STL files and let MuJoCo compile in the browser.**
  Simplest, and what every MuJoCo web demo does. It costs 14 MB of downloads
  and a model compile on the main thread before the first frame.
- **Ship the full model as `.mjb` without stripping.** Still one file and no
  compile step, but the binary is 56 MB because it embeds every mesh and the
  scene's procedural textures.
- **Render from MuJoCo's own geometry list instead of a glTF.** Removes the
  second asset entirely, at the cost of a robot drawn as capsules and
  cylinders.

## Reason

The solver does not need the visual meshes: every H1 body carries an explicit
`<inertial>`, and every collision geom is a primitive, so the meshes
contribute nothing to the dynamics. The build script does not take that on
faith — it rolls both models out for 600 steps under the same random torques
and refuses to write the binary unless the joint trajectories match exactly.
They do, to 0.0.

Splitting physics from appearance also means the two can be tuned
independently: mesh decimation is a rendering trade-off and cannot silently
change how the robot behaves.

## What would change it

Mesh-based collision geometry, for a task where primitive colliders are too
coarse. The stripping step would then have to keep collision meshes and drop
only the visual ones.
