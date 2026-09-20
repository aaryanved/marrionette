import h1 from './generated/h1.json' with { type: 'json' };
import { clamp } from './math.js';

/**
 * The robot's joint map, generated from the MJCF by
 * `physics/export_joint_map.py`. Nothing here is typed in by hand, so joint
 * limits and ordering cannot drift away from the model the simulation runs.
 */

export interface RobotJoint {
  name: string;
  /** Index into MjData.ctrl. Also this joint's index in the angle vector. */
  actuator: number;
  /** Index into MjData.qpos. */
  qposAdr: number;
  /** Index into MjData.qvel. */
  dofAdr: number;
  axis: readonly number[];
  range: readonly [number, number];
  torqueLimit: number;
  damping: number;
  armature: number;
}

export interface RobotSegments {
  thigh: number;
  shank: number;
  upperArm: number;
  hipHalfWidth: number;
  shoulderHalfWidth: number;
  pelvisToShoulder: number;
}

export interface RobotModel {
  model: string;
  timestep: number;
  mass: number;
  nq: number;
  nv: number;
  nu: number;
  joints: RobotJoint[];
  segments: RobotSegments;
  offsets: {
    leftShoulderTilt: number;
    rightShoulderTilt: number;
  };
  homeQpos: number[];
}

export const ROBOT = h1 as unknown as RobotModel;

export const JOINT_NAMES: readonly string[] = ROBOT.joints.map((joint) => joint.name);

const INDEX_BY_NAME = new Map(ROBOT.joints.map((joint, i) => [joint.name, i]));

export function jointIndex(name: string): number {
  const index = INDEX_BY_NAME.get(name);
  if (index === undefined) throw new Error(`unknown joint: ${name}`);
  return index;
}

export function jointLimits(name: string): readonly [number, number] {
  return ROBOT.joints[jointIndex(name)]!.range;
}

/** Clamp one joint to its own limits. */
export function clampJoint(name: string, value: number): number {
  const [low, high] = jointLimits(name);
  return clamp(value, low, high);
}

/** Clamp a full joint vector, in actuator order, in place. */
export function clampAngles(angles: number[]): number[] {
  for (let i = 0; i < ROBOT.joints.length; i += 1) {
    const { range } = ROBOT.joints[i]!;
    angles[i] = clamp(angles[i] ?? 0, range[0], range[1]);
  }
  return angles;
}

/** A zero-filled joint vector in actuator order. */
export function zeroAngles(): number[] {
  return new Array<number>(ROBOT.joints.length).fill(0);
}

/** Joint angles of the model's home keyframe, in actuator order. */
export function homeAngles(): number[] {
  return ROBOT.joints.map((joint) => ROBOT.homeQpos[joint.qposAdr] ?? 0);
}
