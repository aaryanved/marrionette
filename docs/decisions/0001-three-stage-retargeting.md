# 1. Split retargeting into analytical, IK, and control stages

Status: accepted

## Decision

Human motion reaches the robot through three composable stages rather than a
single mapping:

1. **Analytical retargeting** — per-joint angle transfer, normalized by bone
   length ratio and clamped to the robot's joint limits.
2. **IK correction** — damped least squares on end-effector targets, with a
   secondary objective pulling towards the analytical solution.
3. **Physics tracking control** — PD with gravity compensation, plus a learned
   residual policy for balance.

## Alternatives considered

- **End-to-end learned pixels-to-torques.** Needs paired human/robot motion at
  a scale that does not exist publicly. It is also a single opaque failure
  mode: when the robot does the wrong thing there is nothing to inspect.
- **Analytical retargeting only.** Cheap and fully deterministic, but limb
  proportion differences misplace hands and feet by a large margin, and a
  kinematically valid pose is routinely dynamically unrealizable.
- **Direct joint copying into a kinematic robot, no physics.** Looks correct
  and proves nothing: the whole point is that the robot obeys gravity and
  contact.

## Reason

Each boundary between stages carries data we can measure: retargeted joint
angles, IK residuals, realized joint angles under physics. That means every
class of failure has an owner, and the benchmark suite can ablate one stage at
a time. It is also the only version of this that a single person can debug.

## What would change it

A public dataset of paired human and humanoid-robot motion large enough to
train a direct mapping, or evidence that the IK stage contributes less than
the tracking error it is meant to remove.
