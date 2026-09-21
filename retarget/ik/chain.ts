import {
  add,
  cross,
  IDENTITY_QUAT,
  quatFromAxisAngle,
  quatMultiply,
  quatRotate,
  type Quat,
  type Vec3,
} from '../src/math.js';
import { ROBOT, jointIndex } from '../src/robot.js';

/**
 * Forward kinematics and geometric Jacobians for one limb.
 *
 * The chain description — link offsets, link orientations, joint axes, and
 * the end-effector site — is generated from the MJCF by
 * `physics/export_joint_map.py`, so the solver and the simulation are
 * describing the same robot by construction.
 *
 * Positions are in the chain's root frame: the pelvis for legs, the chest
 * for arms. That matches the frames the retargeting engine already works in.
 */

export interface ChainLink {
  body: string;
  joint: string;
  pos: readonly number[];
  quat: readonly number[];
  axis: readonly number[];
}

export interface ChainSpec {
  root: string;
  links: ChainLink[];
  /** Offset from the last link's frame; legs end at the ankle joint itself. */
  endEffector: { site?: string; body?: string; pos: readonly number[] };
}

export type ChainName = 'leftLeg' | 'rightLeg' | 'leftArm' | 'rightArm';

export const CHAIN_NAMES: readonly ChainName[] = [
  'leftLeg',
  'rightLeg',
  'leftArm',
  'rightArm',
];

export interface Chain {
  readonly name: ChainName;
  readonly root: string;
  /** Index into the robot's joint-angle vector, per link. */
  readonly jointIndices: number[];
  readonly links: ChainLink[];
  readonly endEffectorOffset: Vec3;
}

const CHAINS = (ROBOT as unknown as { chains: Record<ChainName, ChainSpec> }).chains;

export function getChain(name: ChainName): Chain {
  const spec = CHAINS[name];
  return {
    name,
    root: spec.root,
    links: spec.links,
    jointIndices: spec.links.map((link) => jointIndex(link.joint)),
    endEffectorOffset: spec.endEffector.pos as unknown as Vec3,
  };
}

export interface ChainPose {
  /** World-in-root-frame origin of each joint. */
  jointOrigins: Vec3[];
  /** Unit joint axis of each joint, in the root frame. */
  jointAxes: Vec3[];
  /** End-effector position in the root frame. */
  endEffector: Vec3;
}

/**
 * Walk the chain, accumulating each link's fixed pose and its joint rotation.
 *
 * `out` is reused between calls so the solver's inner loop allocates nothing.
 */
export function chainForward(
  chain: Chain,
  angles: readonly number[],
  out?: ChainPose,
): ChainPose {
  const pose: ChainPose =
    out ??
    {
      jointOrigins: chain.links.map(() => [0, 0, 0] as Vec3),
      jointAxes: chain.links.map(() => [0, 0, 1] as Vec3),
      endEffector: [0, 0, 0],
    };

  let position: Vec3 = [0, 0, 0];
  let orientation: Quat = IDENTITY_QUAT;

  for (let i = 0; i < chain.links.length; i += 1) {
    const link = chain.links[i]!;
    const offset = link.pos as unknown as Vec3;
    position = add(position, quatRotate(orientation, offset));
    orientation = quatMultiply(orientation, link.quat as unknown as Quat);

    const axis = quatRotate(orientation, link.axis as unknown as Vec3);
    pose.jointOrigins[i] = position;
    pose.jointAxes[i] = axis;

    // Rotate about the joint's own axis, which is expressed in the link's
    // own frame, so this multiplies on the right.
    const angle = angles[chain.jointIndices[i]!] ?? 0;
    orientation = quatMultiply(
      orientation,
      quatFromAxisAngle(link.axis as unknown as Vec3, angle),
    );
  }

  pose.endEffector = add(position, quatRotate(orientation, chain.endEffectorOffset));
  return pose;
}

/**
 * Geometric Jacobian: column i is how the end-effector moves per radian of
 * joint i, which for a revolute joint is axis × (endEffector − jointOrigin).
 *
 * Written into `out` as 3 rows of `links.length` columns, row-major.
 */
export function chainJacobian(chain: Chain, pose: ChainPose, out: Float64Array): Float64Array {
  const n = chain.links.length;
  for (let i = 0; i < n; i += 1) {
    const lever: Vec3 = [
      pose.endEffector[0] - pose.jointOrigins[i]![0],
      pose.endEffector[1] - pose.jointOrigins[i]![1],
      pose.endEffector[2] - pose.jointOrigins[i]![2],
    ];
    const column = cross(pose.jointAxes[i]!, lever);
    out[i] = column[0];
    out[n + i] = column[1];
    out[2 * n + i] = column[2];
  }
  return out;
}
