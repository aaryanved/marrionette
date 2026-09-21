import { CHAIN_NAMES, getChain, type Chain, type ChainName } from '../ik/chain.js';
import { chainEndEffector } from '../ik/dls.js';
import { add, length, scale, sub, toLocal, type Vec3 } from './math.js';
import { humanFrames, toRobotAxes } from './human.js';
import { LANDMARK, type Landmark } from './skeleton.js';
import { zeroAngles } from './robot.js';

/**
 * End-effector targets for the IK stage.
 *
 * The analytical pass transfers joint angles, which preserves the shape of a
 * pose but not where the hands and feet end up: the robot's arm is a
 * different length from the person's, so the same shoulder angles put its
 * hand somewhere else entirely. This produces the positions the IK pass aims
 * at — the person's hand and foot positions, rescaled by the ratio of robot
 * limb to human limb, measured from the joint the chain hangs off.
 *
 * Scaling by limb length rather than copying positions is what makes a short
 * person and a tall person drive the robot the same way: what transfers is
 * the fraction of reach used, not the metres.
 */

export interface ChainTargets {
  leftLeg: Vec3;
  rightLeg: Vec3;
  leftArm: Vec3;
  rightArm: Vec3;
}

/** Distance from a chain's first joint to its end-effector at rest. */
export function chainRestLength(chain: Chain): number {
  const zero = zeroAngles();
  const end = chainEndEffector(chain, zero);
  const root = chain.links[0]!.pos as unknown as Vec3;
  return length(sub(end, root));
}

const REST_LENGTH: Record<ChainName, number> = Object.fromEntries(
  CHAIN_NAMES.map((name) => [name, chainRestLength(getChain(name))]),
) as Record<ChainName, number>;

interface LimbSpec {
  /** Landmarks from the chain's root joint outwards. */
  path: number[];
  /** Landmarks averaged to locate the human's end-effector. */
  endEffector: number[];
  frame: 'pelvis' | 'torso';
}

const LIMBS: Record<ChainName, LimbSpec> = {
  // The leg's end-effector is the ankle on both sides of the comparison.
  // Aiming at the sole while measuring the robot to its ankle joint makes
  // the target too close and the robot stands in a permanent crouch.
  leftLeg: {
    path: [LANDMARK.leftHip, LANDMARK.leftKnee],
    endEffector: [LANDMARK.leftAnkle],
    frame: 'pelvis',
  },
  rightLeg: {
    path: [LANDMARK.rightHip, LANDMARK.rightKnee],
    endEffector: [LANDMARK.rightAnkle],
    frame: 'pelvis',
  },
  leftArm: {
    path: [LANDMARK.leftShoulder, LANDMARK.leftElbow, LANDMARK.leftWrist],
    endEffector: [LANDMARK.leftWrist],
    frame: 'torso',
  },
  rightArm: {
    path: [LANDMARK.rightShoulder, LANDMARK.rightElbow, LANDMARK.rightWrist],
    endEffector: [LANDMARK.rightWrist],
    frame: 'torso',
  },
};

function average(pose: readonly Landmark[], indices: readonly number[]): Vec3 {
  let point: Vec3 = [0, 0, 0];
  for (const index of indices) {
    const landmark = pose[index];
    if (landmark) point = add(point, toRobotAxes(landmark));
  }
  return scale(point, 1 / Math.max(1, indices.length));
}

/**
 * Chained length of a limb, summed segment by segment. Summing segments
 * rather than measuring root to tip gives a length that does not change as
 * the limb bends.
 */
function limbLength(pose: readonly Landmark[], spec: LimbSpec): number {
  let total = 0;
  for (let i = 1; i < spec.path.length; i += 1) {
    const a = pose[spec.path[i - 1]!];
    const b = pose[spec.path[i]!];
    if (a && b) total += length(sub(toRobotAxes(b), toRobotAxes(a)));
  }
  // Plus the run from the last tracked joint out to the end-effector.
  const last = pose[spec.path[spec.path.length - 1]!];
  if (last) total += length(sub(average(pose, spec.endEffector), toRobotAxes(last)));
  return total;
}

export function endEffectorTargets(pose: readonly Landmark[]): ChainTargets {
  const frames = humanFrames(pose);

  const targetFor = (name: ChainName): Vec3 => {
    const spec = LIMBS[name];
    const chain = getChain(name);
    const basis = spec.frame === 'pelvis' ? frames.pelvis : frames.torso;

    const rootLandmark = pose[spec.path[0]!];
    if (!rootLandmark) return chainEndEffector(chain, zeroAngles());

    const humanRoot = toRobotAxes(rootLandmark);
    const humanEnd = average(pose, spec.endEffector);
    const reach = toLocal(basis, sub(humanEnd, humanRoot));

    const humanLength = limbLength(pose, spec);
    const ratio = humanLength > 1e-3 ? REST_LENGTH[name] / humanLength : 1;

    // Anchor on the robot's own joint, then walk out the rescaled reach.
    const anchor = chain.links[0]!.pos as unknown as Vec3;
    return add(anchor, scale(reach, ratio));
  };

  return {
    leftLeg: targetFor('leftLeg'),
    rightLeg: targetFor('rightLeg'),
    leftArm: targetFor('leftArm'),
    rightArm: targetFor('rightArm'),
  };
}

/** Exposed for tests and benchmarks: robot limb reach at rest, in metres. */
export const CHAIN_REST_LENGTHS: Readonly<Record<ChainName, number>> = REST_LENGTH;

