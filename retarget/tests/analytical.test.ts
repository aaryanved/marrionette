import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import {
  forwardLimbDirections,
  JOINT_NAMES,
  solveAnalytical,
  type LimbDirections,
} from '../src/index.js';

/**
 * Round-trip test against MuJoCo.
 *
 * `physics/export_fk_fixtures.py` samples joint angles inside the robot's
 * limits, runs MuJoCo forward kinematics, and records the limb directions
 * those angles produce. The analytical solver has to recover the angles from
 * the directions. Because the fixtures come from the simulator rather than
 * from this code, the test compares the implementation against the physics
 * engine and not against itself.
 */

interface Fixture {
  joints: string[];
  samples: Array<{
    angles: Record<string, number>;
    directions: Record<string, [number, number, number]>;
  }>;
}

const fixture = JSON.parse(
  readFileSync(new URL('./fixtures/h1-fk.json', import.meta.url), 'utf8'),
) as Fixture;

const TOLERANCE_RAD = 1e-6;
/** Fixture directions are rounded, so exact equality is out. */
const TOLERANCE_DIR = 1e-6;

const LIMB_KEYS = [
  'leftThigh', 'leftShank', 'leftFoot',
  'rightThigh', 'rightShank', 'rightFoot',
  'leftUpperArm', 'leftForearm',
  'rightUpperArm', 'rightForearm',
  'torsoForward',
] as const;

function directionError(
  a: LimbDirections,
  b: Record<string, [number, number, number]>,
): { key: string; error: number } {
  let worst = { key: '', error: 0 };
  for (const key of LIMB_KEYS) {
    const u = a[key];
    const v = b[key]!;
    const error = Math.hypot(u[0] - v[0], u[1] - v[1], u[2] - v[2]);
    if (error > worst.error) worst = { key, error };
  }
  return worst;
}

function solve(sample: Fixture['samples'][number]): Record<string, number> {
  const angles = solveAnalytical(sample.directions as unknown as LimbDirections);
  return Object.fromEntries(JOINT_NAMES.map((name, i) => [name, angles[i]!]));
}

describe('analytical retargeting', () => {
  it('has a fixture for every actuated joint', () => {
    expect(new Set(fixture.joints)).toEqual(new Set(JOINT_NAMES));
    expect(fixture.samples.length).toBeGreaterThanOrEqual(100);
  });

  it('recovers the zero pose exactly', () => {
    const solved = solve(fixture.samples[0]!);
    for (const name of JOINT_NAMES) {
      expect(Math.abs(solved[name]!), `${name} = ${solved[name]}`).toBeLessThan(TOLERANCE_RAD);
    }
  });

  it('forward kinematics matches MuJoCo for every sampled pose', () => {
    // This is the check that anchors the whole stage to the simulator: the
    // limb axes this code computes from a set of joint angles have to be the
    // ones MuJoCo computes from the same angles.
    let worst = { key: '', error: 0, index: -1 };
    fixture.samples.forEach((sample, index) => {
      const angles = JOINT_NAMES.map((name) => sample.angles[name]!);
      const produced = forwardLimbDirections(angles);
      const error = directionError(produced, sample.directions);
      if (error.error > worst.error) worst = { ...error, index };
    });

    expect(
      worst.error,
      `sample ${worst.index} ${worst.key} off by ${worst.error.toExponential(2)}`,
    ).toBeLessThan(TOLERANCE_DIR);
  });

  it('solves a pose that reproduces the directions it was given', () => {
    // A limb direction can have more than one valid joint solution, so the
    // solver is judged on the pose it produces, not on matching the angles
    // the fixture happened to sample.
    let worst = { key: '', error: 0, index: -1 };
    fixture.samples.forEach((sample, index) => {
      // Compare before clamping: the fixtures are all inside the limits, so
      // a clamp here would mean the solver picked an unreachable branch, and
      // the next test is the one that checks reachability.
      const solved = solveAnalytical(sample.directions as unknown as LimbDirections, {
        clampToLimits: false,
      });
      const error = directionError(forwardLimbDirections(solved), sample.directions);
      if (error.error > worst.error) worst = { ...error, index };
    });

    expect(
      worst.error,
      `sample ${worst.index} ${worst.key} off by ${worst.error.toExponential(2)}`,
    ).toBeLessThan(1e-6);
  });

  it('picks a reachable arm solution, not just a correct one', () => {
    // Every fixture pose is inside the joint limits, so clamping must never
    // change the result. If the solver chose an out-of-range branch, the
    // clamp would bend the arm and the directions would stop matching.
    let worst = { key: '', error: 0, index: -1 };
    fixture.samples.forEach((sample, index) => {
      const solved = solveAnalytical(sample.directions as unknown as LimbDirections);
      const error = directionError(forwardLimbDirections(solved), sample.directions);
      if (error.error > worst.error) worst = { ...error, index };
    });

    expect(
      worst.error,
      `sample ${worst.index} ${worst.key} off by ${worst.error.toExponential(2)}`,
    ).toBeLessThan(1e-6);
  });

  it('recovers leg and torso angles exactly', () => {
    // Legs and the waist have a unique decomposition, so the solver must
    // return the angles the fixture sampled. The shoulder does not: its roll
    // range is wide enough that a direction can have two in-range
    // decompositions, and the solver deliberately prefers the tidier one.
    // The preceding tests cover the arms by pose rather than by angle.
    const unique = JOINT_NAMES.filter((name) => !name.includes('shoulder') && !name.includes('elbow'));
    const worst: Record<string, number> = {};

    for (const sample of fixture.samples) {
      const solved = solve(sample);
      for (const name of unique) {
        worst[name] = Math.max(worst[name] ?? 0, Math.abs(solved[name]! - sample.angles[name]!));
      }
    }

    for (const name of unique) {
      expect(worst[name]!, `${name} worst error ${worst[name]!.toExponential(2)} rad`).toBeLessThan(
        TOLERANCE_RAD,
      );
    }
  });

  it('clamps out-of-range targets into the robot joint limits', () => {
    // A human can abduct a hip far past the 0.43 rad H1 allows. The solver
    // must return something the robot can actually hold.
    const directions = structuredClone(fixture.samples[0]!.directions);
    directions.leftThigh = [0, 0.7, -0.714];
    directions.leftShank = [0, 0.7, -0.714];

    const angles = solveAnalytical(directions as unknown as LimbDirections);
    const roll = angles[JOINT_NAMES.indexOf('left_hip_roll')]!;
    expect(roll).toBeLessThanOrEqual(0.43);
    expect(roll).toBeGreaterThanOrEqual(-0.43);

    const unclamped = solveAnalytical(directions as unknown as LimbDirections, {
      clampToLimits: false,
    });
    expect(unclamped[JOINT_NAMES.indexOf('left_hip_roll')]!).toBeGreaterThan(0.43);
  });

  it('does not produce NaN for a fully collapsed, degenerate pose', () => {
    const flat: Record<string, [number, number, number]> = {};
    for (const key of Object.keys(fixture.samples[0]!.directions)) flat[key] = [0, 0, 0];
    const angles = solveAnalytical(flat as unknown as LimbDirections);
    expect(angles.every(Number.isFinite)).toBe(true);
  });
});
