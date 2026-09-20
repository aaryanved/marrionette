# 4. Ship a synthetic motion clip as the no-camera fallback

Status: accepted

## Decision

The fallback demo replays `web/public/fallback/sample-motion.json`, generated
by `web/scripts/generate-fallback-clip.mjs`: forward kinematics over a scaled
human skeleton, projected into the same normalized image space MediaPipe
emits. It is not a recording of a person, and the file says so
(`synthetic: true`).

## Alternatives considered

- **Record a real person and commit the video**, running pose estimation on it
  at load. Most faithful, but it commits somebody's likeness to a public
  repository forever and puts a multi-megabyte video in the cold-load path.
- **Commit landmarks extracted from a recorded video.** Removes the video but
  keeps the consent problem, since the landmarks are still one person's body.
- **Freeze the robot in a neutral pose until the camera is granted.** Honest,
  but the page then has nothing to show, and "the demo still works" was the
  requirement.

## Reason

A generated clip has no consent or likeness question, is 360 KB rather than
tens of megabytes, and has exactly known joint trajectories — which makes it a
usable fixture for retargeting tests as well as for the demo. Its limitation
is that it is smoother and more symmetric than a real person, so it must never
be used to claim anything about tracking quality.

## What would change it

Benchmarks that need realistic input noise. Those should use recorded motion
from a dataset with clear redistribution terms, kept out of the default load
path.
