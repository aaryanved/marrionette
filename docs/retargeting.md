# Retargeting

Human and robot skeletons disagree about almost everything. A person's thigh
is 42 cm, H1's is 40. A person can rotate a hip inward 40 degrees; H1's hip
yaw stops at 25. A person has an ankle that rolls; H1 does not. Copy joint
angles across and you get a robot that is nearly right and falls over
immediately, because "nearly right" in joint space is a centre of mass in the
wrong place.

This is the part of the project with the most room to be quietly wrong, so
it is split into stages that can each be measured on their own.

## The three stages

### 1. Analytical

**In:** limb direction unit vectors, in body-local frames.
**Out:** a joint angle per actuator.
**Cost:** ~0.02 ms. No iteration, no failure mode.

Each joint is recovered in closed form by decomposing a limb's axis into the
robot's own joint axes, in the order the kinematic chain applies them. Legs
are `Rz(yaw)·Rx(roll)·Ry(pitch)` with the thigh along −z. Arms are
`Rx(tilt)·Ry(pitch)·Rx(roll−tilt)·Rz(yaw)`, where the tilt is H1's 25 degree
shoulder mounting rotation — read from the model, not assumed.

Two details took real work:

- **The shoulder has more than one answer.** A given upper-arm direction has
  two exact roll/pitch decompositions, and H1's shoulder roll range is wide
  enough to reach both. The elbow hinge adds a third ambiguity: a slightly
  hyperextended elbow flips the normal of the arm's bending plane, which the
  robot can express either as a negative elbow angle or as a half-turn of
  shoulder yaw. The solver enumerates all four candidates.
- **Joint ranges wider than a half turn.** H1's shoulder yaw spans 5.75 rad.
  Wrapping an angle into (−π, π] — the obvious thing — reports perfectly
  reachable poses as out of range. Each angle is shifted by whole turns onto
  the branch its own joint can reach.

Among the candidates, reachability wins lexicographically: a pose that needs
no clamping always beats one that does, however slightly, because clamping
changes where the limb actually points. Only then does the tidier pose win.

### 2. IK correction

**In:** the analytical pose, plus end-effector targets.
**Out:** an adjusted pose.
**Cost:** 2.7 iterations on average, well inside the 3 ms budget.
**Failure mode:** hits the iteration cap → that limb keeps its analytical
angles for the frame, and a counter increments.

Equal joint angles do not put a robot's hand where a person's is, because the
arm is a different length. Damped least squares moves the end-effector
towards where the person's actually is, with a null-space term pulling the
rest of the limb back towards the analytical solution so a hand position is
not bought with an unnatural elbow.

Targets are the person's hand and foot positions **rescaled by the ratio of
robot limb to human limb**. Scaling rather than copying is what makes a
short person and a tall person drive the robot the same way: what transfers
is the fraction of reach used, not the metres.

> One bug worth recording, because it was invisible in every unit test and
> obvious in the aggregate. The scaling compared the robot's reach *measured
> to the sole of its foot* against the person's *measured to their ankle*.
> Every leg target came out too close, and the robot bent its knees to reach
> it: retargeted knee flexion averaged 0.72 rad against a source median of
> 0.36. The live demo would have stood in a permanent crouch. Matching the
> end-effectors on both sides of the comparison fixed it exactly.

Damping is what keeps this safe near singularities — a straight leg, an
extended arm — where an undamped pseudo-inverse turns a millimetre of
end-effector error into an enormous joint velocity.

### 3. Physics tracking control

**In:** the retargeted pose.
**Out:** joint torques.
**Cost:** 0.5 ms per rendered frame, stepping at 500 Hz.

A PD controller with a contact-aware feed-forward term drives the robot
towards the reference, and a learned residual policy corrects for balance.
See [decision 9](decisions/0009-contact-aware-gravity-compensation.md) for
why the feed-forward term is `bias − filtered constraint` rather than the
textbook `bias`, and [decision 10](decisions/0010-residual-policy-over-end-to-end.md)
for why the policy is a residual rather than a replacement.

## Coordinate frames

Everything is body-local. Limb directions are expressed in frames built from
the person's own hips and shoulders, not in world axes, so the retargeted
pose is the same whether someone faces the camera square on or at an angle,
and turning on the spot shows up as waist rotation rather than whole-body
drift.

| Frame | Built from | Used for |
|---|---|---|
| Pelvis | Hip midpoint, spine up, hip-to-hip left | Leg and foot axes, waist yaw |
| Chest | Shoulder midpoint, same up, shoulder-to-shoulder left | Arm axes |

Axis conventions, converted once at the boundary:

| Source | Convention |
|---|---|
| MediaPipe landmarks | x right, y down, z away from camera |
| Lifting model output | the same, deliberately — so both drive the same code |
| CMU motion capture | y up; negated into the above |
| Robot | x forward, y left, z up |

## Above the waist and below it

The reference drives the robot's arms and waist. Its legs hold a fixed
neutral stance, and the balance policy moves them. A webcam sees someone
shifting their weight and taking small steps that a robot with its feet
planted cannot reproduce; replaying those angles walks the centre of mass
out of the support polygon within a second or two. See
[decision 12](decisions/0012-legs-balance-arms-follow.md).

## How it is checked

The engine is anchored to MuJoCo rather than to itself.
`physics/export_fk_fixtures.py` samples 200 joint configurations inside the
robot's limits and records the limb axes and end-effector positions MuJoCo's
own forward kinematics produces. The tests then check that:

- our forward model reproduces MuJoCo's axes to better than 1e-6;
- the solver returns a pose that reproduces the directions it was given;
- the chosen solution is always reachable, so clamping never changes it;
- leg and waist angles come back exactly. Shoulder angles are checked by
  pose rather than by value, because more than one is correct and the solver
  deliberately prefers the tidier one.

The same engine runs in the browser and in the training pipeline — bundled
for Node with esbuild — so the policy is trained against references the demo
actually produces. A second implementation in Python would have drifted.

## What it does not do

- **Fingers, faces, feet.** MediaPipe tracks them; H1 has no joints for them.
- **Foot placement.** The robot's feet stay where they are. Stepping needs a
  reference pipeline that plans contacts, not one that copies angles.
- **Anything at a high frame rate from a bad angle.** The lifting model is
  trained on cameras between −10 and 30 degrees of elevation. Point a camera
  at the ceiling and the 3D pose degrades before retargeting ever sees it.
