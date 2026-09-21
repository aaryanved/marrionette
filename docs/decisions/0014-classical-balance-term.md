# 14. Put centre-of-mass feedback in the baseline controller

Status: accepted

## Decision

The baseline is PD tracking **plus** a classical centre-of-mass feedback
term: ankle correction in the sagittal plane, hip roll in the coronal one,
computed every physics step at 500 Hz. The learned residual sits on top of
that rather than in place of it.

## Alternatives considered

- **PD alone, with the learned policy providing all balance**, which is what
  the project originally aimed at. Measured: the robot falls in 3.2 seconds
  and no policy trained here changed that by more than a second or two.
- **Run the same feedback at the policy's 50 Hz** so there is one control
  rate. Unstable — see below.
- **A full model-based controller**, capture point or LIPM. More capable and
  considerably more to tune than the rest of this project put together.

## Reason

A PD controller tracks joint angles and has no idea where the robot's weight
is. That is fine until the arms move, at which point the centre of mass
leaves the support polygon and the joints keep tracking perfectly all the
way to the floor. Closing that loop is a textbook problem with a textbook
answer, and it is worth **40 seconds upright against 3.2**.

The rate matters more than the gains. The same coefficients applied at 50 Hz
are not a slower version of the same controller, they are an unstable one:
20 ms of delay is a large fraction of the 0.31 s time constant of a falling
humanoid, and every gain that helped at 500 Hz made things worse at 50. That
is also why this is not part of the policy — the policy cannot run fast
enough to do this job.

It clarifies what the learned part is for. With a baseline that already
stands, "residual" means something specific: reduce how often the robot
needs catching, rather than learn to stand from nothing.

## What would change it

A policy that can run at the physics rate, or a robot whose ankles are not
the binding constraint. H1 has 40 Nm at the ankle and 35 mm of foot behind
it; most of this difficulty is that number.
