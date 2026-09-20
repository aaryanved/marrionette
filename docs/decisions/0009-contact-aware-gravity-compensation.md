# 9. Feed forward bias minus constraint forces, not bias alone

Status: accepted

## Decision

The PD controller's feed-forward term is `qfrc_bias - qfrc_constraint`, not
`qfrc_bias`.

## Alternatives considered

- **`qfrc_bias` alone**, which is the textbook gravity-compensation term and
  what every fixed-base manipulator uses.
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

so at rest `qfrc_actuator = qfrc_bias - qfrc_constraint`. Measured against the
shipped model, that cuts mean knee tracking error from 0.206 rad to 0.021 rad
and extends time-to-fall from 1.3 s to 2.2 s.

## What would change it

Nothing about this is H1-specific, but it does depend on the simulator
exposing constraint forces. A controller running on hardware would need a
contact-force estimate from the robot's own sensors in place of
`qfrc_constraint`, and would want the term low-pass filtered, since a
measured contact force is far noisier than a solved one.
