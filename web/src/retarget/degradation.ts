import type { TrackingQuality } from '@marionette/retarget';

/**
 * The degraded paths through the retargeting stage.
 *
 * Both of these are failure modes with a documented behaviour, and both are
 * easy to get subtly wrong inside a worker where nothing is observable. They
 * live here as pure functions so the behaviour can be tested directly rather
 * than inferred from what the robot looks like.
 */

/**
 * Should this frame reuse the last good pose instead of following the
 * landmarks?
 *
 * MediaPipe keeps emitting landmarks when a person is occluded, walks out of
 * frame, or the room goes dark; the coordinates just become noise with low
 * visibility scores. Retargeting that noise produces a violent snap, so the
 * pipeline holds what it had.
 */
export function shouldHoldPose(
  quality: TrackingQuality,
  hasPose3d: boolean,
  holdOnLowConfidence: boolean,
): boolean {
  if (!hasPose3d) return true;
  return holdOnLowConfidence && quality.state === 'lost';
}

/**
 * Should this limb keep its analytical angles instead of the IK result?
 *
 * Reaching the iteration cap without converging means the solver was still
 * moving when it ran out; a half-converged pose is worse than the
 * analytical one it started from, which is always valid.
 */
export function shouldFallBackToAnalytical(
  converged: boolean,
  iterations: number,
  maxIterations: number,
): boolean {
  return !converged && iterations >= maxIterations;
}
