import { describe, expect, it } from 'vitest';
import { JOINT_NAMES, ROBOT } from '@marionette/retarget';
import {
  applyBalance,
  computeSupport,
  DEFAULT_SUPPORT_RIG,
  pelvisTiltDegrees,
} from '../src/index.js';

/** Identity rotation, row-major: a perfectly upright pelvis. */
const UPRIGHT = [1, 0, 0, 0, 1, 0, 0, 0, 1];

/** Pelvis pitched forward by `radians` about the y axis. */
function pitched(radians: number): number[] {
  const c = Math.cos(radians);
  const s = Math.sin(radians);
  return [c, 0, s, 0, 1, 0, -s, 0, c];
}

function zeroTarget(): Float64Array {
  return new Float64Array(ROBOT.joints.length);
}

const ANKLE = JOINT_NAMES.indexOf('left_ankle');
const HIP_ROLL = JOINT_NAMES.indexOf('left_hip_roll');
const KNEE = JOINT_NAMES.indexOf('left_knee');

describe('centre-of-mass feedback', () => {
  it('does nothing when the weight is over the feet', () => {
    const target = zeroTarget();
    applyBalance(target, { offset: [0, 0], velocity: [0, 0] });
    expect(Array.from(target).every((value) => value === 0)).toBe(true);
  });

  it('moves the ankles when the weight goes forward', () => {
    const target = zeroTarget();
    const correction = applyBalance(target, { offset: [0.03, 0], velocity: [0, 0] });
    expect(correction).toBeGreaterThan(0);
    expect(target[ANKLE]!).toBeCloseTo(correction, 9);
  });

  it('reverses when the weight goes the other way', () => {
    const forward = zeroTarget();
    const back = zeroTarget();
    applyBalance(forward, { offset: [0.03, 0], velocity: [0, 0] });
    applyBalance(back, { offset: [-0.03, 0], velocity: [0, 0] });
    expect(Math.sign(forward[ANKLE]!)).toBe(-Math.sign(back[ANKLE]!));
  });

  it('uses the hips for sideways lean, not the ankles', () => {
    // H1 has no ankle roll, so lateral balance has to come from the hips.
    const target = zeroTarget();
    applyBalance(target, { offset: [0, 0.03], velocity: [0, 0] });
    expect(target[HIP_ROLL]!).not.toBe(0);
    expect(target[ANKLE]!).toBe(0);
  });

  it('anticipates: velocity alone produces a correction', () => {
    // A centre of mass still over the feet but moving fast is already lost
    // by the time position says so.
    const target = zeroTarget();
    applyBalance(target, { offset: [0, 0], velocity: [0.4, 0] });
    expect(target[ANKLE]!).toBeGreaterThan(0);
  });

  it('leaves joints it has no business touching alone', () => {
    const target = zeroTarget();
    applyBalance(target, { offset: [0.05, 0.05], velocity: [0.3, 0.3] });
    expect(target[KNEE]!).toBe(0);
  });

  it('never pushes a joint outside its limits', () => {
    const target = zeroTarget();
    applyBalance(target, { offset: [10, 10], velocity: [10, 10] });
    ROBOT.joints.forEach((joint, i) => {
      expect(target[i]!).toBeGreaterThanOrEqual(joint.range[0]);
      expect(target[i]!).toBeLessThanOrEqual(joint.range[1]);
    });
  });
});

describe('support rig', () => {
  const state = {
    pelvisRotation: UPRIGHT,
    angularVelocity: [0, 0, 0] as [number, number, number],
    offset: [0, 0] as [number, number],
    velocity: [0, 0] as [number, number],
    massKg: 51.4,
  };

  it('is idle when the robot is upright and over its feet', () => {
    const wrench = computeSupport(state);
    expect(wrench.forceMagnitude).toBe(0);
    expect(wrench.torqueMagnitude).toBeCloseTo(0, 9);
  });

  it('stays out of the way inside the deadband', () => {
    // Five centimetres of sway is the robot balancing, not falling.
    const wrench = computeSupport({ ...state, offset: [0.05, 0] });
    expect(wrench.forceMagnitude).toBe(0);
  });

  it('catches the robot beyond the deadband', () => {
    const wrench = computeSupport({ ...state, offset: [0.15, 0] });
    expect(wrench.forceMagnitude).toBeGreaterThan(0);
    // Pulling back towards the feet, not pushing further out.
    expect(wrench.force[0]).toBeLessThan(0);
  });

  it('never exceeds its force cap', () => {
    const wrench = computeSupport({ ...state, offset: [5, 5], velocity: [10, 10] });
    const cap = DEFAULT_SUPPORT_RIG.catchLimitBodyWeights * state.massKg * 9.81;
    expect(wrench.forceMagnitude).toBeLessThanOrEqual(cap + 1e-9);
  });

  it('rights a tilted pelvis, harder the further it has tipped', () => {
    const small = computeSupport({ ...state, pelvisRotation: pitched(0.05) });
    const large = computeSupport({ ...state, pelvisRotation: pitched(0.3) });
    expect(large.torqueMagnitude).toBeGreaterThan(small.torqueMagnitude);
  });

  it('never exceeds its torque cap', () => {
    const wrench = computeSupport({
      ...state,
      pelvisRotation: pitched(1.4),
      angularVelocity: [20, 20, 0],
    });
    expect(wrench.torqueMagnitude).toBeLessThanOrEqual(DEFAULT_SUPPORT_RIG.uprightLimit + 1e-9);
  });

  it('leaves yaw alone, so the waist can still turn with the person', () => {
    const wrench = computeSupport({ ...state, angularVelocity: [0, 0, 5] });
    expect(wrench.torque[2]).toBe(0);
  });
});

describe('pelvisTiltDegrees', () => {
  it('reads zero when upright and grows as the robot leans', () => {
    expect(pelvisTiltDegrees(UPRIGHT)).toBeCloseTo(0, 6);
    expect(pelvisTiltDegrees(pitched(Math.PI / 6))).toBeCloseTo(30, 4);
  });
});
