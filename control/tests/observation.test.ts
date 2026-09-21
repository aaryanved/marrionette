import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { JOINT_NAMES } from '@marionette/retarget';
import {
  NEUTRAL_REFERENCE,
  OBSERVATION_SIZE,
  ObservationBuilder,
  RESIDUAL_SCALE,
  applyResidual,
  composeReference,
} from '../src/index.js';

/**
 * The observation layout and the residual scales are a contract between the
 * training environment and the browser. Get either wrong and nothing
 * crashes: the network still runs and still returns numbers in range, it is
 * just describing a different robot. These fixtures, generated from the
 * environment itself, turn that into a test failure.
 */

interface Fixture {
  observationSize: number;
  qposAdr: number[];
  dofAdr: number[];
  residualScale: number[];
  neutralReference: Array<number | null>;
  jointNames: string[];
  controlDt: number;
  fixtures: Array<{
    pelvisRotation: number[];
    qpos: number[];
    qvel: number[];
    centreOfMass: number[];
    previousCentreOfMass: number[];
    footPositions: number[];
    reference: number[];
    nextReference: number[];
    previousAction: number[];
    expected: number[];
  }>;
}

const fixture = JSON.parse(
  readFileSync(new URL('./fixtures/observation.json', import.meta.url), 'utf8'),
) as Fixture;

describe('observation contract', () => {
  it('agrees with the training environment on size and joint order', () => {
    expect(OBSERVATION_SIZE).toBe(fixture.observationSize);
    expect(fixture.jointNames).toEqual([...JOINT_NAMES]);
  });

  it('agrees on the residual scales', () => {
    expect([...RESIDUAL_SCALE]).toEqual(fixture.residualScale);
  });

  it('agrees on which joints hold a neutral stance', () => {
    expect([...NEUTRAL_REFERENCE]).toEqual(fixture.neutralReference);
  });

  it('composes the reference from the person above the waist only', () => {
    const retargeted = fixture.fixtures[0]!.reference.map((_, i) => i * 0.01);
    const out = new Float64Array(retargeted.length);
    composeReference(retargeted, out);

    retargeted.forEach((value, i) => {
      const neutral = fixture.neutralReference[i];
      expect(out[i]!).toBeCloseTo(neutral === null ? value : neutral, 9);
    });
  });

  it('builds the same observation the environment built', () => {
    const builder = new ObservationBuilder();
    let worst = { index: -1, component: -1, error: 0 };

    fixture.fixtures.forEach((sample, index) => {
      const values = builder.build({
        pelvisRotation: sample.pelvisRotation,
        qpos: sample.qpos,
        qvel: sample.qvel,
        centreOfMass: sample.centreOfMass,
        previousCentreOfMass: sample.previousCentreOfMass,
        controlDt: fixture.controlDt,
        footPositions: sample.footPositions,
        reference: sample.reference,
        nextReference: sample.nextReference,
        previousAction: sample.previousAction,
        qposAdr: fixture.qposAdr,
        dofAdr: fixture.dofAdr,
      });

      for (let i = 0; i < OBSERVATION_SIZE; i += 1) {
        const error = Math.abs(values[i]! - sample.expected[i]!);
        if (error > worst.error) worst = { index, component: i, error };
      }
    });

    expect(
      worst.error,
      `sample ${worst.index} component ${worst.component} off by ${worst.error.toExponential(2)}`,
    ).toBeLessThan(1e-5);
  });

  it('reports zero centre-of-mass velocity when nothing moved', () => {
    const builder = new ObservationBuilder();
    const sample = fixture.fixtures[0]!;
    const values = builder.build({
      pelvisRotation: sample.pelvisRotation,
      qpos: sample.qpos,
      qvel: sample.qvel,
      centreOfMass: sample.centreOfMass,
      previousCentreOfMass: sample.centreOfMass,
      controlDt: fixture.controlDt,
      footPositions: sample.footPositions,
      reference: sample.reference,
      nextReference: sample.nextReference,
      previousAction: sample.previousAction,
      qposAdr: fixture.qposAdr,
      dofAdr: fixture.dofAdr,
    });
    expect(values[87]).toBe(0);
    expect(values[88]).toBe(0);
  });
});

describe('applyResidual', () => {
  it('returns the reference untouched for a zero residual', () => {
    const reference = fixture.fixtures[0]!.reference;
    const out = new Float64Array(reference.length);
    applyResidual(reference, null, out);
    reference.forEach((value, i) => expect(out[i]!).toBeCloseTo(value, 9));
  });

  it('scales the residual per joint and clamps to the joint limits', () => {
    const reference = new Array(JOINT_NAMES.length).fill(0);
    const residual = new Array(JOINT_NAMES.length).fill(1);
    const out = new Float64Array(JOINT_NAMES.length);
    applyResidual(reference, residual, out);

    const knee = JOINT_NAMES.indexOf('left_knee');
    const elbow = JOINT_NAMES.indexOf('left_elbow');
    expect(out[knee]!).toBeCloseTo(RESIDUAL_SCALE[knee]!, 9);
    expect(out[elbow]!).toBeCloseTo(RESIDUAL_SCALE[elbow]!, 9);

    // Hip yaw's range is only +-0.43, narrower than the leg residual scale.
    const hipYaw = JOINT_NAMES.indexOf('left_hip_yaw');
    expect(out[hipYaw]!).toBeCloseTo(0.43, 9);
  });
});
