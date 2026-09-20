import { rotX, rotY, rotZ, type Vec3 } from './math.js';
import { ROBOT, jointIndex } from './robot.js';
import type { LimbDirections } from './analytical.js';

/**
 * Forward kinematics for the limb axes the retargeter solves against.
 *
 * This is the exact inverse of `solveAnalytical` and exists for two reasons:
 * the tests use it to check that a solved pose reproduces the directions it
 * was solved from (a limb direction can have more than one valid joint
 * solution, so comparing angles alone is too strict), and the IK stage needs
 * a cheap forward model to build its Jacobian from.
 *
 * It is validated directly against MuJoCo: the fixture tests feed it the
 * sampled joint angles and compare its output to MuJoCo's own forward
 * kinematics for the same angles.
 */

const DOWN: Vec3 = [0, 0, -1];
const FORWARD: Vec3 = [1, 0, 0];

export function forwardLimbDirections(angles: readonly number[]): LimbDirections {
  const at = (name: string) => angles[jointIndex(name)] ?? 0;

  const leg = (side: 'left' | 'right') => {
    const yaw = at(`${side}_hip_yaw`);
    const roll = at(`${side}_hip_roll`);
    const pitch = at(`${side}_hip_pitch`);
    const knee = at(`${side}_knee`);
    const ankle = at(`${side}_ankle`);

    const chain = (v: Vec3, pitchTotal: number) => rotZ(rotX(rotY(v, pitchTotal), roll), yaw);
    return {
      thigh: chain(DOWN, pitch),
      shank: chain(DOWN, pitch + knee),
      foot: chain(FORWARD, pitch + knee + ankle),
    };
  };

  const arm = (side: 'left' | 'right', tilt: number) => {
    const pitch = at(`${side}_shoulder_pitch`);
    const roll = at(`${side}_shoulder_roll`) - tilt;
    const yaw = at(`${side}_shoulder_yaw`);
    const elbow = at(`${side}_elbow`);

    const shoulder = (v: Vec3) => rotX(rotY(rotX(rotZ(v, yaw), roll), pitch), tilt);
    return {
      upperArm: shoulder(DOWN),
      // The elbow turns about the shoulder frame's y axis.
      forearm: shoulder(rotY(DOWN, elbow)),
    };
  };

  const left = leg('left');
  const right = leg('right');
  const leftArm = arm('left', ROBOT.offsets.leftShoulderTilt);
  const rightArm = arm('right', ROBOT.offsets.rightShoulderTilt);

  return {
    leftThigh: left.thigh,
    leftShank: left.shank,
    leftFoot: left.foot,
    rightThigh: right.thigh,
    rightShank: right.shank,
    rightFoot: right.foot,
    leftUpperArm: leftArm.upperArm,
    leftForearm: leftArm.forearm,
    rightUpperArm: rightArm.upperArm,
    rightForearm: rightArm.forearm,
    torsoForward: rotZ(FORWARD, at('torso')),
  };
}
