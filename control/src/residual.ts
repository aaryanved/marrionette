import { clamp, ROBOT } from '@marionette/retarget';

/**
 * How the policy's residual becomes a joint target.
 *
 * The policy outputs a number in [-1, 1] per joint. These scales turn that
 * into radians, and they are deliberately not uniform: the legs are what
 * balance the robot and need real authority, while the arms are what a
 * viewer is watching and should stay close to the person's motion.
 *
 * These constants mirror `EnvConfig.residual_scale_*` in
 * `training/envs/h1_balance.py`. They are part of the policy's contract —
 * the same network output means something different if the scale changes —
 * so the fixture test pins them to the training environment's values.
 */

const WAIST_SCALE = 0.4;
const ARM_SCALE = 0.2;
const LEG_SCALE = 0.8;

const UPPER_BODY_PREFIXES = [
  'torso',
  'left_shoulder',
  'right_shoulder',
  'left_elbow',
  'right_elbow',
];

function scaleFor(name: string): number {
  if (name === 'torso') return WAIST_SCALE;
  if (UPPER_BODY_PREFIXES.some((prefix) => name.startsWith(prefix))) return ARM_SCALE;
  return LEG_SCALE;
}

export const RESIDUAL_SCALE: readonly number[] = ROBOT.joints.map((joint) => scaleFor(joint.name));

/**
 * The stance the legs hold while the arms follow the person.
 *
 * A webcam sees someone standing in a room; their legs shift weight and take
 * small steps that a robot with its feet planted cannot reproduce, and
 * replaying those angles walks the centre of mass out of the support
 * polygon. Above the waist the robot is a puppet; below it, it is balancing.
 * Mirrors NEUTRAL_LEG_POSE in `training/envs/h1_balance.py`; see
 * docs/decisions/0012-legs-balance-arms-follow.md.
 */
const NEUTRAL_LEG_POSE: Record<string, number> = {
  hip_yaw: 0,
  hip_roll: 0,
  hip_pitch: 0,
  knee: 0.1,
  ankle: -0.1,
};

function neutralFor(name: string): number | null {
  for (const [suffix, value] of Object.entries(NEUTRAL_LEG_POSE)) {
    if (name.endsWith(suffix)) return value;
  }
  return null;
}

/** Neutral stance value per joint, or null where the reference is followed. */
export const NEUTRAL_REFERENCE: readonly (number | null)[] = ROBOT.joints.map((joint) =>
  neutralFor(joint.name),
);

/**
 * Build the reference the controller tracks: the person's motion above the
 * waist, a fixed stance below it.
 */
export function composeReference(retargeted: ArrayLike<number>, out: Float64Array): Float64Array {
  for (let i = 0; i < ROBOT.joints.length; i += 1) {
    const neutral = NEUTRAL_REFERENCE[i];
    out[i] = neutral === null || neutral === undefined ? (retargeted[i] ?? 0) : neutral;
  }
  return out;
}

/**
 * Combine a reference pose with the policy's residual, clamped to the
 * robot's joint limits.
 *
 * With a zero residual this returns the reference unchanged, which is the
 * property the whole design rests on: an absent or failed policy leaves the
 * PD controller doing exactly what it did before.
 */
export function applyResidual(
  reference: ArrayLike<number>,
  residual: ArrayLike<number> | null,
  out: Float64Array,
): Float64Array {
  for (let i = 0; i < ROBOT.joints.length; i += 1) {
    const base = reference[i] ?? 0;
    const delta = residual ? (residual[i] ?? 0) * RESIDUAL_SCALE[i]! : 0;
    const [low, high] = ROBOT.joints[i]!.range;
    out[i] = clamp(base + delta, low, high);
  }
  return out;
}
