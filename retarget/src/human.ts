import {
  cross,
  length,
  normalize,
  orthonormalBasis,
  sub,
  toLocal,
  type Basis,
  type Vec3,
} from './math.js';
import { ROBOT } from './robot.js';
import { LANDMARK, type Landmark } from './skeleton.js';
import type { LimbDirections } from './analytical.js';

/**
 * Bridge from a tracked human to the robot's joint space.
 *
 * Two coordinate changes happen here. First, MediaPipe world landmarks are
 * in metres with x to the image's right, y down and z towards the camera;
 * the robot is x forward, y left, z up. Second, and more importantly, limb
 * directions are expressed in body-local frames built from the person's own
 * hips and shoulders, not in world axes — so the retargeted pose is the same
 * whether the person faces the camera square on or at an angle, and turning
 * on the spot shows up as waist rotation rather than as a whole-body drift.
 *
 * Bone lengths deliberately do not enter the analytical pass: it transfers
 * joint angles, and a unit direction already carries no length. Where lengths
 * do matter is the IK stage, which aims at end-effector positions; the scale
 * factors it needs are computed here by `measureHuman`.
 */

/** Convert a MediaPipe world landmark into the robot's axis convention. */
export function toRobotAxes(landmark: Landmark): Vec3 {
  return [-landmark.z, landmark.x, -landmark.y];
}

export interface HumanFrames {
  /** Pelvis frame: x forward, y left, z up, origin at the hip midpoint. */
  pelvis: Basis;
  /** Chest frame, built the same way from the shoulders. */
  torso: Basis;
  hipCenter: Vec3;
  shoulderCenter: Vec3;
}

export interface HumanScale {
  /** Measured segment lengths in metres. */
  thigh: number;
  shank: number;
  upperArm: number;
  shoulderWidth: number;
  /** Robot segment length divided by the person's, per limb. */
  ratio: {
    thigh: number;
    shank: number;
    upperArm: number;
  };
}

function point(pose: readonly Landmark[], index: number): Vec3 {
  const landmark = pose[index];
  return landmark ? toRobotAxes(landmark) : [0, 0, 0];
}

function mid(a: Vec3, b: Vec3): Vec3 {
  return [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2];
}

/**
 * Build the body-local frames. `up` runs hips to shoulders and `left` runs
 * right hip to left hip, each orthonormalized against the other, so neither
 * a lean nor a twist tips the frame over.
 */
export function humanFrames(pose: readonly Landmark[]): HumanFrames {
  const leftHip = point(pose, LANDMARK.leftHip);
  const rightHip = point(pose, LANDMARK.rightHip);
  const leftShoulder = point(pose, LANDMARK.leftShoulder);
  const rightShoulder = point(pose, LANDMARK.rightShoulder);

  const hipCenter = mid(leftHip, rightHip);
  const shoulderCenter = mid(leftShoulder, rightShoulder);

  const up = normalize(sub(shoulderCenter, hipCenter), [0, 0, 1]);
  const hipLeft = normalize(sub(leftHip, rightHip), [0, 1, 0]);
  const shoulderLeft = normalize(sub(leftShoulder, rightShoulder), [0, 1, 0]);

  return {
    pelvis: basisFrom(up, hipLeft),
    torso: basisFrom(up, shoulderLeft),
    hipCenter,
    shoulderCenter,
  };
}

/** Right-handed frame with z along `up` and y as close to `left` as possible. */
function basisFrom(up: Vec3, left: Vec3): Basis {
  const forward = cross(left, up);
  return orthonormalBasis(forward, up);
}

/** Measure the person, and how their limbs compare to the robot's. */
export function measureHuman(pose: readonly Landmark[]): HumanScale {
  const segment = (a: number, b: number) => length(sub(point(pose, a), point(pose, b)));

  const thigh = (segment(LANDMARK.leftHip, LANDMARK.leftKnee) +
    segment(LANDMARK.rightHip, LANDMARK.rightKnee)) / 2;
  const shank = (segment(LANDMARK.leftKnee, LANDMARK.leftAnkle) +
    segment(LANDMARK.rightKnee, LANDMARK.rightAnkle)) / 2;
  const upperArm = (segment(LANDMARK.leftShoulder, LANDMARK.leftElbow) +
    segment(LANDMARK.rightShoulder, LANDMARK.rightElbow)) / 2;
  const shoulderWidth = segment(LANDMARK.leftShoulder, LANDMARK.rightShoulder);

  const safe = (value: number) => (value > 1e-3 ? value : 1);

  return {
    thigh,
    shank,
    upperArm,
    shoulderWidth,
    ratio: {
      thigh: ROBOT.segments.thigh / safe(thigh),
      shank: ROBOT.segments.shank / safe(shank),
      upperArm: ROBOT.segments.upperArm / safe(upperArm),
    },
  };
}

/**
 * Extract the limb directions the analytical solver consumes.
 *
 * Leg and foot axes are expressed in the pelvis frame and arm axes in the
 * chest frame, matching how the robot's own kinematic chains are rooted.
 */
export function limbDirectionsFromPose(pose: readonly Landmark[]): LimbDirections {
  const frames = humanFrames(pose);
  const p = (index: number) => point(pose, index);

  const inPelvis = (a: Vec3, b: Vec3) => normalize(toLocal(frames.pelvis, sub(a, b)));
  const inTorso = (a: Vec3, b: Vec3) => normalize(toLocal(frames.torso, sub(a, b)));

  return {
    leftThigh: inPelvis(p(LANDMARK.leftKnee), p(LANDMARK.leftHip)),
    leftShank: inPelvis(p(LANDMARK.leftAnkle), p(LANDMARK.leftKnee)),
    leftFoot: inPelvis(p(LANDMARK.leftFootIndex), p(LANDMARK.leftHeel)),
    rightThigh: inPelvis(p(LANDMARK.rightKnee), p(LANDMARK.rightHip)),
    rightShank: inPelvis(p(LANDMARK.rightAnkle), p(LANDMARK.rightKnee)),
    rightFoot: inPelvis(p(LANDMARK.rightFootIndex), p(LANDMARK.rightHeel)),
    leftUpperArm: inTorso(p(LANDMARK.leftElbow), p(LANDMARK.leftShoulder)),
    leftForearm: inTorso(p(LANDMARK.leftWrist), p(LANDMARK.leftElbow)),
    rightUpperArm: inTorso(p(LANDMARK.rightElbow), p(LANDMARK.rightShoulder)),
    rightForearm: inTorso(p(LANDMARK.rightWrist), p(LANDMARK.rightElbow)),
    torsoForward: normalize(toLocal(frames.pelvis, frames.torso.x), [1, 0, 0]),
  };
}
