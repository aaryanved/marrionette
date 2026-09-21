# 11. Filter reference motions to standing

Status: accepted

## Decision

Reference clips are kept only when the person spends them upright on both
feet: median knee flexion under 0.45 rad, torso vertical, and hips that do
not travel more than 35% of leg length. Roughly two thirds of the CMU
database is rejected by this.

## Alternatives considered

- **Use everything.** More data and more variety. CMU's median knee flexion
  across the whole database is 0.60 rad, because most of it is locomotion,
  sports and floor work; a policy trained to track that reference learns to
  crouch, and the robot greets a visitor mid-squat.
- **Filter per frame rather than per clip.** Keeps more data but cuts clips
  into fragments, and the policy is learning to track motion through time.
- **Re-pose the legs to a neutral stance and keep only the upper body.**
  Cleanest reference distribution of all, and it would teach the policy that
  legs never move, which is exactly wrong for recovering from a push.

## Reason

The reference distribution should look like what the demo actually sees: a
person standing in front of a webcam, moving their arms, turning, shifting
weight. Training on the full database optimizes for motion the robot will
never be asked to reproduce, at the cost of the motion it will.

This is a real narrowing and it belongs in the known limitations: the policy
has not seen crouching, sitting or single-leg support, and should not be
expected to handle them.

## What would change it

A demo that wants the robot to follow a person walking or crouching. That
needs a reference pipeline that respects the robot's own dynamics, not a
wider filter.
