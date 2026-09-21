# 12. The legs balance, the arms follow

Status: accepted

## Decision

The retargeted reference drives the robot's arms and waist. Its legs are
given a fixed neutral stance instead, and the balance policy's residual is
what actually moves them.

## Alternatives considered

- **Track the person's legs too**, which is what the retargeting engine
  produces and what the first version did.
- **Freeze the legs entirely**, with no residual either. Stable in the
  trivial sense and unable to recover from anything.

## Reason

A webcam sees someone standing in a room. Their legs shift weight and take
small steps, and a robot with its feet planted cannot reproduce that:
replaying those joint angles walks the centre of mass out of the support
polygon within a second or two. Measured in the training environment, an
analytic ankle-and-hip balance controller that holds the robot indefinitely
against a neutral reference survives 1.5 s against a retargeted one. With
the legs neutral, even a zero-action policy survives twice as long as it did
before.

There is also a product argument, and it points the same way. What a visitor
watches is the arms: they wave, the robot waves. Nobody is checking whether
the robot's knee angle matches theirs, and if the robot falls over because
it tried, the demo is over.

So the split is explicit. Above the waist the robot is a puppet; below it,
it is doing its own job.

## What would change it

Foot placement. A robot that can step has somewhere to put its centre of
mass, and then tracking a person's stance becomes reasonable. That needs a
reference pipeline that plans contacts, not one that copies angles.
