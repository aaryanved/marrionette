# 10. Learn a residual on the PD reference, not a replacement for it

Status: accepted

## Decision

The balance policy outputs a residual added to the joint reference the PD
controller is already tracking, clipped to ±0.3 rad. A zero action reproduces
today's behaviour exactly.

## Alternatives considered

- **Learn joint torques directly.** The usual formulation in the locomotion
  literature and the most expressive. It also throws away a controller that
  already tracks a reference to a few thousandths of a radian, and makes
  every failure mode a learned one.
- **Learn absolute joint targets.** Less drastic, but the policy still has to
  learn to reproduce the retargeted motion before it can improve on it, which
  is capacity spent relearning something already known exactly.
- **A hand-written balance controller** — capture point, LIPM, ankle and hip
  strategies. Well understood and no training at all. It would take longer to
  tune than to train, and it does not compose with an arbitrary upper-body
  reference the way a residual does.

## Reason

The residual keeps the learned part small and its failure modes bounded. An
untrained or badly trained policy degrades to the PD baseline rather than to
noise, the output layer is initialized near zero so early training does not
thrash, and the bit that is hard to reason about — balance — is the only bit
that is learned.

It also makes the ablation in the benchmarks a one-line change: run the same
pipeline with the residual forced to zero and you have the PD-only baseline,
measured the same way, with no separate code path to keep honest.

## What would change it

Motions where the reference itself is dynamically impossible for the robot —
running, jumping — where no bounded residual rescues it. That is a different
project: it needs the reference itself to be produced by something that knows
about dynamics, not corrected afterwards.
