import { clamp, ROBOT } from '@marionette/retarget';

/**
 * Classical balance: a centre-of-mass feedback term on top of the tracked
 * reference.
 *
 * The PD controller tracks joint angles perfectly well and has no idea where
 * the robot's weight is. This closes that loop the way the textbooks do —
 * push the centre of pressure towards where the centre of mass is heading —
 * using the two joints that can move it: the ankles in the sagittal plane
 * and the hip rolls in the coronal one.
 *
 * It runs inside the physics loop at 500 Hz. That is not incidental: the
 * same gains applied at the policy's 50 Hz are unstable, because 20 ms of
 * delay is a large fraction of the 0.31 s time constant of a falling
 * humanoid.
 *
 * This is the baseline. The learned residual sits on top of it and handles
 * what a fixed linear law cannot.
 */

export interface BalanceGains {
  /** Ankle correction per metre of sagittal centre-of-mass offset. */
  anklePosition: number;
  /** Ankle correction per metre per second of sagittal velocity. */
  ankleVelocity: number;
  /** Hip roll correction per metre of lateral offset. */
  hipRollPosition: number;
  hipRollVelocity: number;
  /** Largest correction either joint may be given, in radians. */
  limit: number;
}

/**
 * Tuned by sweep against the shipped model with the reference motion
 * running. Holds the robot for 40 s where the PD controller alone falls in
 * 3.2 s.
 */
export const DEFAULT_BALANCE_GAINS: BalanceGains = {
  anklePosition: 25,
  ankleVelocity: 5,
  hipRollPosition: 25,
  hipRollVelocity: 5,
  limit: 0.5,
};

const ANKLES = ROBOT.joints
  .map((joint, i) => (joint.name.endsWith('ankle') ? i : -1))
  .filter((i) => i >= 0);
const HIP_ROLLS = ROBOT.joints
  .map((joint, i) => (joint.name.endsWith('hip_roll') ? i : -1))
  .filter((i) => i >= 0);

export interface BalanceState {
  /** Sagittal and lateral centre-of-mass offset from the feet, in metres. */
  offset: readonly [number, number];
  /** Horizontal centre-of-mass velocity, in metres per second. */
  velocity: readonly [number, number];
}

/**
 * Add the balance correction to a joint target vector, in place.
 *
 * @returns the sagittal correction applied, in radians, for telemetry
 */
export function applyBalance(
  target: Float64Array,
  state: BalanceState,
  gains: BalanceGains = DEFAULT_BALANCE_GAINS,
): number {
  const sagittal = clamp(
    gains.anklePosition * state.offset[0] + gains.ankleVelocity * state.velocity[0],
    -gains.limit,
    gains.limit,
  );
  const lateral = clamp(
    gains.hipRollPosition * state.offset[1] + gains.hipRollVelocity * state.velocity[1],
    -gains.limit,
    gains.limit,
  );

  for (const i of ANKLES) {
    const [low, high] = ROBOT.joints[i]!.range;
    target[i] = clamp((target[i] ?? 0) + sagittal, low, high);
  }
  for (const i of HIP_ROLLS) {
    const [low, high] = ROBOT.joints[i]!.range;
    target[i] = clamp((target[i] ?? 0) + lateral, low, high);
  }

  return sagittal;
}
