import {
  clamp,
  cross,
  scale as scaleVec,
  length,
  normalize,
  rotX,
  rotY,
  rotZ,
  signedAngleAbout,
  wrapIntoRange,
  wrapPi,
  type Vec3,
} from './math.js';
import { ROBOT, clampAngles, jointIndex, jointLimits, zeroAngles } from './robot.js';

/**
 * Analytical retargeting: limb directions in, robot joint angles out.
 *
 * Every joint is solved in closed form by decomposing a limb's direction into
 * the robot's own joint axes, in the order the kinematic chain applies them.
 * No iteration, no solver, no failure mode beyond a degenerate input, which
 * makes this the stage that always produces an answer — the IK pass refines
 * it, and the controller has something usable even if IK does not converge.
 *
 * Conventions: robot frame is x forward, y left, z up. Leg chain is
 * Rz(yaw)·Rx(roll)·Ry(pitch) with the thigh along -z. Arm chain is
 * Rx(tilt)·Ry(pitch)·Rx(roll - tilt)·Rz(yaw) with the upper arm along -z;
 * the tilt is the H1 shoulder's 25 degree mounting rotation, read from the
 * model rather than assumed.
 */

export interface LimbDirections {
  /** Thigh axis, pointing hip to knee, in the pelvis frame. */
  leftThigh: Vec3;
  /** Shank axis, pointing knee to ankle, in the pelvis frame. */
  leftShank: Vec3;
  /** Foot axis, pointing ankle to toe, in the pelvis frame. */
  leftFoot: Vec3;
  rightThigh: Vec3;
  rightShank: Vec3;
  rightFoot: Vec3;
  /** Upper arm axis, shoulder to elbow, in the torso frame. */
  leftUpperArm: Vec3;
  /** Forearm axis, elbow to hand, in the torso frame. */
  leftForearm: Vec3;
  rightUpperArm: Vec3;
  rightForearm: Vec3;
  /** The direction the chest faces, in the pelvis frame. */
  torsoForward: Vec3;
}

const DOWN: Vec3 = [0, 0, -1];
const FORWARD: Vec3 = [1, 0, 0];
const AXIS_Y: Vec3 = [0, 1, 0];

/** Below this, two limb segments are collinear and their joint axis is noise. */
const DEGENERATE = 1e-3;

export interface SolveOptions {
  /**
   * Clamp the result to the robot's joint limits. On by default: an
   * unclamped pose is not something the robot can hold, and the point of this
   * stage is to produce a reachable reference.
   */
  clampToLimits?: boolean;
}

/**
 * Solve every joint angle from limb directions.
 *
 * @returns angles in actuator order, matching `ROBOT.joints`.
 */
export function solveAnalytical(
  directions: LimbDirections,
  options: SolveOptions = {},
): number[] {
  const angles = zeroAngles();

  solveLeg(angles, 'left', directions.leftThigh, directions.leftShank, directions.leftFoot);
  solveLeg(angles, 'right', directions.rightThigh, directions.rightShank, directions.rightFoot);

  angles[jointIndex('torso')] = torsoYaw(directions.torsoForward);

  solveArm(
    angles,
    'left',
    ROBOT.offsets.leftShoulderTilt,
    directions.leftUpperArm,
    directions.leftForearm,
  );
  solveArm(
    angles,
    'right',
    ROBOT.offsets.rightShoulderTilt,
    directions.rightUpperArm,
    directions.rightForearm,
  );

  return options.clampToLimits === false ? angles : clampAngles(angles);
}

function torsoYaw(forward: Vec3): number {
  const f = normalize(forward, FORWARD);
  return Math.atan2(f[1], f[0]);
}

/**
 * Leg chain: hip yaw about z, hip roll about x, hip pitch about y, then knee
 * and ankle about the same y.
 */
function solveLeg(
  angles: number[],
  side: 'left' | 'right',
  thighDir: Vec3,
  shankDir: Vec3,
  footDir: Vec3,
): void {
  const thigh = normalize(thighDir, DOWN);
  const shank = normalize(shankDir, DOWN);

  // The knee's hinge axis is the normal of the plane the leg bends in. With
  // a straight leg it is undefined, so hip yaw falls back to zero rather than
  // amplifying noise.
  const kneeNormal = cross(thigh, shank);
  const yaw = length(kneeNormal) < DEGENERATE ? 0 : Math.atan2(-kneeNormal[0], kneeNormal[1]);

  // Undo the yaw and read roll and pitch straight off the thigh direction.
  const d = rotZ(thigh, -yaw);
  const roll = Math.atan2(d[1], -d[2]);
  const pitch = Math.atan2(-d[0], Math.hypot(d[1], d[2]));

  // The hinge axis the knee and ankle actually turn about, in pelvis frame.
  const hingeAxis = rotZ(rotX(AXIS_Y, roll), yaw);
  const knee = signedAngleAbout(thigh, shank, hingeAxis);

  // Neutral foot direction is the shank frame's forward axis.
  const footNeutral = rotZ(rotX(rotY(FORWARD, pitch + knee), roll), yaw);
  const ankle = signedAngleAbout(footNeutral, normalize(footDir, footNeutral), hingeAxis);

  angles[jointIndex(`${side}_hip_yaw`)] = yaw;
  angles[jointIndex(`${side}_hip_roll`)] = roll;
  angles[jointIndex(`${side}_hip_pitch`)] = pitch;
  angles[jointIndex(`${side}_knee`)] = knee;
  angles[jointIndex(`${side}_ankle`)] = ankle;
}

interface ArmSolution {
  pitch: number;
  roll: number;
  yaw: number;
  elbow: number;
}

/**
 * Arm chain: shoulder pitch about y, roll about x, yaw about z, then elbow
 * about y. The shoulder is mounted on a fixed tilt about x, so the target
 * direction is rotated into the untilted frame before being decomposed.
 *
 * An upper-arm direction has two exact decompositions — roll and pi minus
 * roll, with the pitch flipped to match — and H1's shoulder roll range is
 * wide enough to reach both. They place the upper arm identically, so the
 * choice is made on whether the resulting angles are inside the joint limits,
 * and then on which pose is closer to neutral.
 */
function solveArm(
  angles: number[],
  side: 'left' | 'right',
  tilt: number,
  upperArmDir: Vec3,
  forearmDir: Vec3,
): void {
  const upper = normalize(upperArmDir, DOWN);
  const forearm = normalize(forearmDir, DOWN);

  const u = rotX(upper, -tilt);
  const principal = Math.asin(clamp(u[1], -1, 1));

  // Four candidates: two shoulder roll/pitch branches, each with the elbow
  // hinge taken in either direction. The hinge sign matters because a
  // slightly hyperextended elbow flips the normal of the arm's bending
  // plane, which the robot can express either as a negative elbow angle or
  // as a half-turn of shoulder yaw with a positive one.
  const branches: Array<[number, number]> = [
    [principal, Math.atan2(-u[0], -u[2])],
    [wrapPi(Math.PI - principal), Math.atan2(u[0], u[2])],
  ];
  const candidates: ArmSolution[] = [];
  for (const [rollOffset, pitch] of branches) {
    for (const hingeSign of [1, -1] as const) {
      candidates.push(completeArm(side, tilt, upper, forearm, rollOffset, pitch, hingeSign));
    }
  }

  const best = pickArmSolution(side, candidates);
  angles[jointIndex(`${side}_shoulder_pitch`)] = best.pitch;
  angles[jointIndex(`${side}_shoulder_roll`)] = best.roll;
  angles[jointIndex(`${side}_shoulder_yaw`)] = best.yaw;
  angles[jointIndex(`${side}_elbow`)] = best.elbow;
}

/** Given a shoulder roll/pitch branch, solve the yaw and elbow that go with it. */
function completeArm(
  side: 'left' | 'right',
  tilt: number,
  upper: Vec3,
  forearm: Vec3,
  rollOffset: number,
  pitch: number,
  hingeSign: 1 | -1,
): ArmSolution {
  // The elbow hinge is the normal of the plane the arm bends in; the shoulder
  // yaw is whatever twist puts the robot's hinge on that normal.
  const elbowNormal = cross(upper, forearm);
  let yaw = 0;
  if (length(elbowNormal) >= DEGENERATE) {
    const n = normalize(scaleVec(elbowNormal, hingeSign), AXIS_Y);
    // Undo the fixed tilt, the pitch and the roll: what is left of the hinge
    // is Rz(yaw) applied to the robot's own y axis.
    const b = rotX(rotY(rotX(n, -tilt), -pitch), -rollOffset);
    yaw = Math.atan2(-b[0], b[1]);
  }

  const hingeAxis = rotX(rotY(rotX(rotZ(AXIS_Y, yaw), rollOffset), pitch), tilt);
  // Each angle is shifted by whole turns onto the branch its own joint can
  // actually reach. The flipped shoulder branch naturally lands outside
  // (-pi, pi], and H1's shoulder yaw range is wider than a half turn in one
  // direction, so neither raw atan2 output nor a plain wrap is correct.
  const into = (value: number, joint: string) => {
    const [low, high] = jointLimits(`${side}_${joint}`);
    return wrapIntoRange(value, low, high);
  };

  return {
    pitch: into(pitch, 'shoulder_pitch'),
    roll: into(rollOffset + tilt, 'shoulder_roll'),
    yaw: into(yaw, 'shoulder_yaw'),
    elbow: into(signedAngleAbout(upper, forearm, hingeAxis), 'elbow'),
  };
}

const ARM_JOINTS = ['shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow'] as const;

function pickArmSolution(side: 'left' | 'right', candidates: ArmSolution[]): ArmSolution {
  let best = candidates[0]!;
  let bestScore = Number.POSITIVE_INFINITY;

  for (const candidate of candidates) {
    const values = [candidate.pitch, candidate.roll, candidate.yaw, candidate.elbow];
    let violation = 0;
    let magnitude = 0;
    for (let i = 0; i < ARM_JOINTS.length; i += 1) {
      const [low, high] = jointLimits(`${side}_${ARM_JOINTS[i]}`);
      const value = values[i]!;
      violation += Math.max(0, low - value) + Math.max(0, value - high);
      magnitude += Math.abs(value);
    }
    // Reachability is lexicographically first: a candidate that needs no
    // clamping always beats one that does, however slightly, because
    // clamping changes where the limb actually points. Only among reachable
    // candidates does tidiness break the tie.
    const score = violation * 1e6 + magnitude;
    if (score < bestScore) {
      bestScore = score;
      best = candidate;
    }
  }

  return best;
}
