import { describe, expect, it } from 'vitest';
import { assessTracking, LANDMARK_COUNT, type Landmark } from '@marionette/retarget';
import { isStableState } from '../src/physics/simulation.js';
import {
  shouldFallBackToAnalytical,
  shouldHoldPose,
} from '../src/retarget/degradation.js';

/**
 * Failure modes, tested directly.
 *
 * Each of these has a documented behaviour in docs/failure-modes.md, and
 * each is easy to get subtly wrong somewhere unobservable — inside a worker,
 * or inside a physics step. The behaviour is asserted here rather than
 * inferred from what the robot looks like.
 */

function pose(visibility: number): Landmark[] {
  return Array.from({ length: LANDMARK_COUNT }, () => ({
    x: 0.5,
    y: 0.5,
    z: 0,
    visibility,
  }));
}

describe('pose tracking lost', () => {
  it('holds the last pose when the person leaves the frame', () => {
    expect(shouldHoldPose(assessTracking(pose(0.1)), true, true)).toBe(true);
  });

  it('follows a partly occluded person rather than freezing', () => {
    // Degraded is not lost. A person with one arm behind their back should
    // still drive the robot.
    const quality = assessTracking(pose(0.6));
    expect(quality.state).toBe('degraded');
    expect(shouldHoldPose(quality, true, true)).toBe(false);
  });

  it('holds when there is no 3D pose at all', () => {
    expect(shouldHoldPose(assessTracking(pose(0.99)), false, true)).toBe(true);
  });

  it('can be told not to hold, for the benchmark ablation', () => {
    expect(shouldHoldPose(assessTracking(pose(0.1)), true, false)).toBe(false);
  });
});

describe('IK failing to converge', () => {
  it('keeps the analytical pose when the solver runs out of iterations', () => {
    expect(shouldFallBackToAnalytical(false, 10, 10)).toBe(true);
  });

  it('accepts a solution that converged early', () => {
    expect(shouldFallBackToAnalytical(true, 3, 10)).toBe(false);
  });

  it('accepts a close-enough solve that stopped short of the cap', () => {
    // Stopping before the cap without converging means the step size ran
    // out, not that the solver was still travelling.
    expect(shouldFallBackToAnalytical(false, 4, 10)).toBe(false);
  });
});

describe('physics solver instability', () => {
  const qpos = new Float64Array(26);
  const qvel = new Float64Array(25);

  it('accepts an ordinary state', () => {
    qvel.fill(2);
    expect(isStableState(qpos, qvel)).toBe(true);
  });

  it('rejects NaN in position or velocity', () => {
    const badPos = Float64Array.from(qpos);
    badPos[3] = Number.NaN;
    expect(isStableState(badPos, qvel)).toBe(false);

    const badVel = Float64Array.from(qvel);
    badVel[7] = Number.NaN;
    expect(isStableState(qpos, badVel)).toBe(false);
  });

  it('rejects a velocity no humanoid could reach', () => {
    const exploded = Float64Array.from(qvel);
    exploded[0] = 5_000;
    expect(isStableState(qpos, exploded)).toBe(false);
  });

  it('accepts a fast but physical velocity', () => {
    const fast = Float64Array.from(qvel);
    fast[0] = 40;
    expect(isStableState(qpos, fast)).toBe(true);
  });

  it('rejects infinities, which is how a blowup usually arrives', () => {
    const infinite = Float64Array.from(qvel);
    infinite[2] = Number.POSITIVE_INFINITY;
    expect(isStableState(qpos, infinite)).toBe(false);
  });
});
