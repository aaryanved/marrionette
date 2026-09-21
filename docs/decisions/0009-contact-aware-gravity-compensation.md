# 9. Feed forward bias minus constraint forces, not bias alone

Status: accepted

## Decision

The PD controller's feed-forward term is `qfrc_bias` minus a **low-pass
filtered** `qfrc_constraint`, not `qfrc_bias` alone and not the raw
difference.

## Alternatives considered

- **`qfrc_bias` alone**, which is the textbook gravity-compensation term and
  what every fixed-base manipulator uses.
- **`qfrc_bias - qfrc_constraint` unfiltered**, which is what static
  equilibrium literally says. It is wrong in closed loop; see below.
- **No feed-forward at all**, leaning entirely on stiffness. Workable, but it
  requires the controller to hold a permanent error to generate the holding
  torque, and the error is proportional to the load.
- **Raising leg stiffness until the sag is small.** Treats the symptom, costs
  stability margin at the physics rate, and leaves the arms — where the
  feed-forward is worth thirty times — no better off.

## Reason

A humanoid standing on the ground is not a fixed-base arm. Most of its weight
is being carried by the floor, and those contact forces live in
`qfrc_constraint`, not in the bias. Feeding forward the bias alone tells the
legs to carry a load the ground is already carrying, and the knees sag by
about 0.2 rad under 51 kg.

Static equilibrium says what the right term is directly:

    M q̈ + qfrc_bias = qfrc_actuator + qfrc_constraint

so at rest `qfrc_actuator = qfrc_bias - qfrc_constraint`.

That equation describes an equilibrium, not a control law, and the
difference matters. `qfrc_constraint` is a *result* of the torques being
applied: feed it straight back and the legs push, the ground pushes back
harder, the term grows, and the robot bounces itself off the floor. Measured
on the shipped model from a neutral stance, the unfiltered version is the
worst of the three — the feet repeatedly leave the ground and time-to-fall
drops to 1.4 s, below the 1.9 s of no compensation at all.

Low-pass filtering the constraint term at roughly 16 Hz breaks the loop and
keeps the benefit:

| Feed-forward | Time to fall | Mean knee error |
|---|---|---|
| none | 1.96 s | 0.042 rad |
| `bias` | 1.91 s | 0.044 rad |
| `bias - constraint` | 1.37 s | 0.023 rad |
| `bias - filtered constraint` | **3.08 s** | **0.012 rad** |

The filter is not a detail: it is what turns an identity that holds at
equilibrium into a term that is safe to apply away from one.

## What would change it

Nothing about this is H1-specific, but it does depend on the simulator
exposing constraint forces. A controller running on hardware would need a
contact-force estimate from the robot's own sensors in place of
`qfrc_constraint`. The filter would still be needed, and probably slower: a
measured contact force is far noisier than a solved one.
