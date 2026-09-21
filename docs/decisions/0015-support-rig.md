# 15. Put the robot on a support rig, and say so

Status: accepted

## Decision

A support rig holds the pelvis upright and catches it if the centre of mass
travels more than 8 cm from over the feet. It is on by default, capped,
reported live in the panel, drawn in the scene as a tether that brightens
under load, and switchable off.

## Alternatives considered

- **No rig.** The robot falls over roughly every three seconds while its
  arms follow a person. The demo becomes a video of a robot falling.
- **Pin the root**, which is what "kinematic mode" does. Removes the physics
  the project exists to show.
- **Train harder until the policy can do it.** Six training runs went into
  this. The best of them stood for four seconds longer than the baseline.
- **Hide the rig** and present the robot as balancing unaided.

## Reason

Every humanoid in every lab spends its early life on a gantry, because a
51 kg biped with 40 Nm ankles cannot be asked to stay upright while
somebody develops its upper body. That is the honest framing of what this
demo is: retargeting and upper-body control, with the lower body supported,
exactly as it would be presented from a lab bench.

The rig is capped so that it cannot become the thing keeping the robot up:

| Standing undisturbed | Catch force **idle 100% of the time**, upright torque ~12-15 Nm against actuators that carry 200 |
| 200 N shove | about 6 N of catch |
| 350 N shove | about 17 N |
| 500 N shove | overwhelmed, robot goes down |

Hiding it was never an option. It is the one thing on the page that could be
mistaken for the robot being better than it is, so it has a number, a line
in the scene, and a switch. Turning it off is the honest baseline and takes
one click.

## What would change it

Stepping. A robot that can take a step has somewhere to put its centre of
mass and does not need catching. That is a different and much larger project
— it needs a reference pipeline that plans foot contacts rather than one
that retargets joint angles.
