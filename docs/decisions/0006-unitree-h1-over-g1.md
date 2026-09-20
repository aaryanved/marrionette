# 6. Unitree H1 as the robot

Status: accepted

## Decision

The Unitree H1 description from MuJoCo Menagerie (BSD-3-Clause), vendored
under `physics/h1/`.

## Alternatives considered

- **Unitree G1.** More degrees of freedom, including ankle roll and a waist,
  and a more expressive upper body. Its Menagerie assets are 34 MB against
  H1's 14 MB, and the extra joints make both retargeting and the RL problem
  harder before the simple version works.
- **The MuJoCo `humanoid.xml` benchmark model.** Easiest to balance and
  completely unpersuasive: the point is a real robot description with real
  joint limits and real mass distribution, not a figure tuned to be easy.

## Reason

H1 is 19 actuated joints, 51 kg, with an explicit inertial for every body and
primitive collision geometry — a clean, well-documented description that maps
limb-for-limb onto a human skeleton. Its constraints are also usefully hard:
hip yaw and roll are limited to ±0.43 rad and there is no ankle roll at all,
so retargeted human motion genuinely has to be projected into a smaller joint
space rather than copied across. That is the problem worth solving.

## What would change it

Upper-body motion that the four-joint H1 arm cannot express well enough to be
recognisable. G1 is the upgrade path, and the retargeting code is written
against a joint map rather than hardcoded joint names so that the swap is
mostly a configuration change.
