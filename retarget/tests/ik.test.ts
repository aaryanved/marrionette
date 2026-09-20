import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import {
  CHAIN_NAMES,
  chainEndEffector,
  DEFAULT_IK_OPTIONS,
  getChain,
  JOINT_NAMES,
  ROBOT,
  solveChainIK,
  type ChainName,
  type Vec3,
} from '../src/index.js';

/**
 * The chain kinematics are checked against MuJoCo the same way the limb
 * solver is: the fixtures record where MuJoCo puts each end-effector site
 * for a sampled joint configuration, and this code has to agree.
 */

interface Fixture {
  samples: Array<{
    angles: Record<string, number>;
    endEffectors: Record<ChainName, [number, number, number]>;
  }>;
}

const fixture = JSON.parse(
  readFileSync(new URL('./fixtures/h1-fk.json', import.meta.url), 'utf8'),
) as Fixture;

function anglesOf(sample: Fixture['samples'][number]): number[] {
  return JOINT_NAMES.map((name) => sample.angles[name] ?? 0);
}

function distance(a: Vec3, b: readonly number[]): number {
  return Math.hypot(a[0] - b[0]!, a[1] - b[1]!, a[2] - b[2]!);
}

describe('chain kinematics', () => {
  it('places every end-effector where MuJoCo does', () => {
    let worst = { chain: '', error: 0, index: -1 };

    fixture.samples.forEach((sample, index) => {
      const angles = anglesOf(sample);
      for (const name of CHAIN_NAMES) {
        const error = distance(chainEndEffector(getChain(name), angles), sample.endEffectors[name]);
        if (error > worst.error) worst = { chain: name, error, index };
      }
    });

    // Fixtures are rounded to nine decimals, so "exact" means a thousandth
    // of a millimetre, not bit equality.
    expect(
      worst.error,
      `sample ${worst.index} ${worst.chain} off by ${(worst.error * 1000).toFixed(4)} mm`,
    ).toBeLessThan(1e-5);
  });
});

describe('damped least squares IK', () => {
  it('closes the kind of gap limb-length differences actually open', () => {
    // The operating regime: seeded with the analytical solution, asked to
    // move an end-effector by a few centimetres. Displacements are
    // deterministic so a bad run cannot hide behind a lucky seed.
    const noise = (i: number) => {
      const x = Math.sin(i * 127.1) * 43758.5;
      return (x - Math.floor(x)) * 2 - 1;
    };

    let converged = 0;
    let attempted = 0;
    let residualSum = 0;
    let iterationSum = 0;
    let worstIterations = 0;

    for (const name of CHAIN_NAMES) {
      const chain = getChain(name);
      for (let i = 0; i < 80; i += 1) {
        const seed = anglesOf(fixture.samples[i]!);
        const start = chainEndEffector(chain, seed);
        const magnitude = 0.03 + 0.05 * Math.abs(noise(i * 7 + name.length));
        const direction = [noise(i * 3), noise(i * 5 + 1), noise(i * 11 + 2)];
        const length = Math.hypot(...direction);
        const target = [
          start[0] + (direction[0]! / length) * magnitude,
          start[1] + (direction[1]! / length) * magnitude,
          start[2] + (direction[2]! / length) * magnitude,
        ] as Vec3;

        const angles = seed.slice();
        const result = solveChainIK(chain, target, angles, seed);

        attempted += 1;
        residualSum += result.residual;
        iterationSum += result.iterations;
        worstIterations = Math.max(worstIterations, result.iterations);
        if (result.converged) converged += 1;
      }
    }

    // The targets that do not converge are ones displaced outside the
    // workspace, which no amount of iteration would reach.
    expect(converged / attempted).toBeGreaterThan(0.85);
    expect((residualSum / attempted) * 1000).toBeLessThan(10);
    expect(iterationSum / attempted).toBeLessThan(4);
    expect(worstIterations).toBeLessThanOrEqual(DEFAULT_IK_OPTIONS.maxIterations);
  });

  it('never leaves a joint outside its limits', () => {
    const chain = getChain('leftLeg');
    const seed = JOINT_NAMES.map(() => 0);
    const angles = seed.slice();

    // Somewhere the leg cannot possibly reach.
    solveChainIK(chain, [2, 2, 2], angles, seed);

    for (const index of chain.jointIndices) {
      const [low, high] = ROBOT.joints[index]!.range;
      expect(angles[index]!).toBeGreaterThanOrEqual(low);
      expect(angles[index]!).toBeLessThanOrEqual(high);
    }
    expect(angles.every(Number.isFinite)).toBe(true);
  });

  it('stays inside its iteration cap on an unreachable target', () => {
    const chain = getChain('rightArm');
    const seed = JOINT_NAMES.map(() => 0);
    const angles = seed.slice();
    const result = solveChainIK(chain, [0, -5, 0], angles, seed);

    expect(result.converged).toBe(false);
    expect(result.iterations).toBe(DEFAULT_IK_OPTIONS.maxIterations);
  });

  it('keeps the solution near the seed when the target is already met', () => {
    const chain = getChain('leftArm');
    const seed = anglesOf(fixture.samples[7]!);
    const angles = seed.slice();
    const target = [...chainEndEffector(chain, seed)] as Vec3;

    solveChainIK(chain, target, angles, seed);

    for (const index of chain.jointIndices) {
      expect(Math.abs(angles[index]! - seed[index]!)).toBeLessThan(1e-9);
    }
  });

  it('solves all four chains inside the frame budget', () => {
    const seed = JOINT_NAMES.map(() => 0);
    const targets = CHAIN_NAMES.map((name) => ({
      chain: getChain(name),
      target: [...chainEndEffector(getChain(name), anglesOf(fixture.samples[11]!))] as Vec3,
    }));

    // Warm up, then measure: the budget is per frame for all four limbs.
    for (let i = 0; i < 50; i += 1) {
      for (const { chain, target } of targets) solveChainIK(chain, target, seed.slice(), seed);
    }

    const iterations = 200;
    const started = performance.now();
    for (let i = 0; i < iterations; i += 1) {
      const angles = seed.slice();
      for (const { chain, target } of targets) solveChainIK(chain, target, angles, seed);
    }
    const perFrameMs = (performance.now() - started) / iterations;

    expect(perFrameMs, `${perFrameMs.toFixed(3)} ms per frame`).toBeLessThan(3);
  });
});
