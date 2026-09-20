# 5. MuJoCo as the physics engine

Status: accepted

## Decision

MuJoCo 3.13 for both the offline training pipeline and the in-browser
simulation, using the official `@mujoco/mujoco` WASM bindings published by
Google DeepMind.

## Alternatives considered

- **Isaac Lab.** Excellent for massively parallel GPU training, and the
  natural choice if the training budget were a cluster. It does not run in a
  browser, which would mean two different physics engines — one for training,
  one for the demo — and a policy trained against dynamics the demo does not
  reproduce.
- **Genesis.** Fast and pleasant to work with, but young, and likewise has no
  browser story.
- **Rapier or a game physics engine via WASM.** Would run in the browser
  happily. Contact and joint modelling are tuned for games rather than for
  robot dynamics, and no humanoid policy literature targets them, so nothing
  learned offline would transfer.

## Reason

The same engine has to run in training and in the demo, or the residual
balance policy is being validated against dynamics the visitor never sees.
MuJoCo is the only option that runs natively for training and as WASM in the
browser, with the identical solver and the identical model file. Its rigid
body solver is also fast enough that PPO training fits on a laptop, which the
GPU-first alternatives are not designed for.

The official WASM bindings matter here: the model compiles to MuJoCo's `.mjb`
binary format natively and loads directly in the browser, and the package
version tracks the engine version, so there is no question of the two builds
drifting apart.

## What would change it

A browser-capable engine with a validated humanoid contact model, or a
training scale that a laptop genuinely cannot reach — at which point the
answer is likely MuJoCo Warp or MJX for training and MuJoCo WASM for the demo,
which is still the same model file.
