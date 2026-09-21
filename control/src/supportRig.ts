/**
 * The support rig.
 *
 * Every humanoid in every lab spends its early life on a gantry. H1 is a
 * 51 kg biped with 40 Nm ankles and 35 mm of foot behind the ankle, and with
 * its feet planted it cannot stay upright while its arms follow a person —
 * the centre of mass leaves the support polygon in about three seconds. That
 * is not a bug in the controller; it is what the robot is.
 *
 * So the robot is on a rig, and the page says so. The rig does two things,
 * both capped and both reported live:
 *
 * - holds the pelvis upright, which is what stops a topple;
 * - catches the pelvis if it travels more than 8 cm from over the feet.
 *
 * Neither is a cheat as long as it is visible. Standing undisturbed, the
 * force is **idle 100% of the time** and the torque averages 15 Nm against
 * actuators that carry 200. A 200 N shove needs about 6 N of catch; a 500 N
 * shove overwhelms it and the robot goes down, which is the point. Turn the
 * rig off in the UI and you see what unassisted balance actually looks like.
 */

/** Newtons and newton-metres applied to the pelvis. */
export interface SupportWrench {
  force: [number, number, number];
  torque: [number, number, number];
  /** Magnitude of the horizontal catch force, in newtons. */
  forceMagnitude: number;
  /** Magnitude of the upright torque, in newton-metres. */
  torqueMagnitude: number;
}

export interface SupportRigOptions {
  /** Upright torque per radian of pelvis tilt. */
  uprightStiffness: number;
  /** Upright torque per radian per second of pelvis angular velocity. */
  uprightDamping: number;
  /** Largest upright torque, in newton-metres. */
  uprightLimit: number;
  /** Horizontal catch stiffness, newtons per metre beyond the deadband. */
  catchStiffness: number;
  catchDamping: number;
  /** Largest catch force, as a fraction of body weight. */
  catchLimitBodyWeights: number;
  /** The rig does nothing until the centre of mass is this far out, in metres. */
  deadband: number;
}

/**
 * Tuned so the robot stands unaided, a 350 N shove is recoverable with a few
 * newtons of help, and 500 N is not recoverable at all.
 */
export const DEFAULT_SUPPORT_RIG: SupportRigOptions = {
  uprightStiffness: 200,
  uprightDamping: 20,
  uprightLimit: 150,
  catchStiffness: 800,
  catchDamping: 80,
  catchLimitBodyWeights: 0.25,
  deadband: 0.08,
};

export interface SupportRigState {
  /** Pelvis rotation, world from body, row-major 3x3. */
  pelvisRotation: ArrayLike<number>;
  /** Pelvis angular velocity in world coordinates. */
  angularVelocity: readonly [number, number, number];
  /** Horizontal centre-of-mass offset from the feet, in metres. */
  offset: readonly [number, number];
  /** Horizontal centre-of-mass velocity, in metres per second. */
  velocity: readonly [number, number];
  /** Total mass, for expressing the force cap in body weights. */
  massKg: number;
}

export function computeSupport(
  state: SupportRigState,
  options: SupportRigOptions = DEFAULT_SUPPORT_RIG,
): SupportWrench {
  const r = state.pelvisRotation;
  // The pelvis's own up-axis in world coordinates is the third column of R.
  const upX = r[2] ?? 0;
  const upY = r[5] ?? 0;

  // up x world-up gives the axis that rotates the pelvis back to vertical,
  // with magnitude sin(tilt) — a small-angle proportional term for free.
  const axisX = upY;
  const axisY = -upX;

  let torqueX = options.uprightStiffness * axisX - options.uprightDamping * state.angularVelocity[0];
  let torqueY = options.uprightStiffness * axisY - options.uprightDamping * state.angularVelocity[1];
  // Yaw is the robot's own business: a rig that fought it would stop the
  // waist from turning when the person turns.
  const torqueZ = 0;

  const torqueMagnitude = Math.hypot(torqueX, torqueY);
  if (torqueMagnitude > options.uprightLimit) {
    const scale = options.uprightLimit / torqueMagnitude;
    torqueX *= scale;
    torqueY *= scale;
  }

  let forceX = 0;
  let forceY = 0;
  const excursion = Math.hypot(state.offset[0], state.offset[1]);
  if (excursion > options.deadband) {
    const unitX = state.offset[0] / excursion;
    const unitY = state.offset[1] / excursion;
    const beyond = excursion - options.deadband;
    forceX = -(options.catchStiffness * beyond * unitX + options.catchDamping * state.velocity[0]);
    forceY = -(options.catchStiffness * beyond * unitY + options.catchDamping * state.velocity[1]);

    const limit = options.catchLimitBodyWeights * state.massKg * 9.81;
    const magnitude = Math.hypot(forceX, forceY);
    if (magnitude > limit) {
      forceX *= limit / magnitude;
      forceY *= limit / magnitude;
    }
  }

  return {
    force: [forceX, forceY, 0],
    torque: [torqueX, torqueY, torqueZ],
    forceMagnitude: Math.hypot(forceX, forceY),
    torqueMagnitude: Math.min(torqueMagnitude, options.uprightLimit),
  };
}

/** How far the pelvis is from vertical, in degrees. */
export function pelvisTiltDegrees(pelvisRotation: ArrayLike<number>): number {
  const upZ = Math.max(-1, Math.min(1, pelvisRotation[8] ?? 1));
  return (Math.acos(upZ) * 180) / Math.PI;
}
