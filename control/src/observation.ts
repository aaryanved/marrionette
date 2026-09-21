import { ROBOT } from '@marionette/retarget';

/**
 * The residual policy's observation vector.
 *
 * This layout is the contract between the training environment
 * (`training/envs/h1_balance.py`) and the browser. If the two disagree, the
 * policy still runs and still returns confident numbers — they are just
 * about a different robot. Fixtures generated from the Python side pin them
 * together; see `control/tests/observation.test.ts`.
 *
 * Nothing here is normalized: normalization is baked into the exported ONNX
 * graph, so there is only one copy of those constants and it travels with
 * the model.
 */

const JOINT_COUNT = ROBOT.joints.length;

export const OBSERVATION_LAYOUT = [
  { name: 'projectedGravity', size: 3 },
  { name: 'rootAngularVelocity', size: 3 },
  { name: 'rootLinearVelocity', size: 3 },
  { name: 'jointPosition', size: JOINT_COUNT },
  { name: 'jointVelocity', size: JOINT_COUNT },
  { name: 'reference', size: JOINT_COUNT },
  { name: 'referenceVelocity', size: JOINT_COUNT },
  { name: 'supportOffset', size: 2 },
  { name: 'comVelocity', size: 2 },
  { name: 'footContact', size: 2 },
  { name: 'previousAction', size: JOINT_COUNT },
] as const;

export const OBSERVATION_SIZE = OBSERVATION_LAYOUT.reduce((total, part) => total + part.size, 0);

/** Joint velocities and reference velocities are scaled to a similar range. */
const VELOCITY_SCALE = 0.1;

/** Reference motion and the control loop both run at this rate. */
export const REFERENCE_FPS = 30;

/** A foot site below this height counts as planted. */
const CONTACT_HEIGHT = 0.06;

export interface ObservationInputs {
  /** Whole-model centre of mass one control step ago, in world coordinates. */
  previousCentreOfMass: ArrayLike<number>;
  /** Seconds between control steps, for differencing the centre of mass. */
  controlDt: number;
  /** Rotation matrix of the pelvis, world from body, row-major 3x3. */
  pelvisRotation: ArrayLike<number>;
  /** Full generalized velocity vector. */
  qvel: ArrayLike<number>;
  /** Full generalized position vector. */
  qpos: ArrayLike<number>;
  /** Whole-model centre of mass in world coordinates. */
  centreOfMass: ArrayLike<number>;
  /** World positions of the two foot sites, 3 floats each. */
  footPositions: ArrayLike<number>;
  /** Current reference joint angles, in actuator order. */
  reference: ArrayLike<number>;
  /** Next frame's reference joint angles. */
  nextReference: ArrayLike<number>;
  /** The residual the policy produced last step, in [-1, 1]. */
  previousAction: ArrayLike<number>;
  qposAdr: ArrayLike<number>;
  dofAdr: ArrayLike<number>;
}

export class ObservationBuilder {
  readonly values = new Float32Array(OBSERVATION_SIZE);

  build(inputs: ObservationInputs): Float32Array {
    const out = this.values;
    const r = inputs.pelvisRotation;
    let k = 0;

    // Gravity in the pelvis frame: the policy's sense of which way is down,
    // and the only orientation signal it gets. The rotation is world from
    // body, so expressing a world vector in the body frame means Rᵀ v, and
    // Rᵀ · (0, 0, -1) is the negated third *row* of R.
    out[k++] = -(r[6] ?? 0);
    out[k++] = -(r[7] ?? 0);
    out[k++] = -(r[8] ?? 0);

    // MuJoCo's free joint puts linear velocity first, then angular.
    out[k++] = inputs.qvel[3] ?? 0;
    out[k++] = inputs.qvel[4] ?? 0;
    out[k++] = inputs.qvel[5] ?? 0;
    out[k++] = inputs.qvel[0] ?? 0;
    out[k++] = inputs.qvel[1] ?? 0;
    out[k++] = inputs.qvel[2] ?? 0;

    for (let i = 0; i < JOINT_COUNT; i += 1) out[k++] = inputs.qpos[inputs.qposAdr[i]!] ?? 0;
    for (let i = 0; i < JOINT_COUNT; i += 1) {
      out[k++] = (inputs.qvel[inputs.dofAdr[i]!] ?? 0) * VELOCITY_SCALE;
    }
    for (let i = 0; i < JOINT_COUNT; i += 1) out[k++] = inputs.reference[i] ?? 0;
    for (let i = 0; i < JOINT_COUNT; i += 1) {
      const current = inputs.reference[i] ?? 0;
      const next = inputs.nextReference[i] ?? current;
      out[k++] = (next - current) * REFERENCE_FPS * VELOCITY_SCALE;
    }

    // Centre of mass relative to the midpoint of the feet, in the pelvis
    // frame: the policy's sense of how close it is to falling over.
    const footMidX = ((inputs.footPositions[0] ?? 0) + (inputs.footPositions[3] ?? 0)) / 2;
    const footMidY = ((inputs.footPositions[1] ?? 0) + (inputs.footPositions[4] ?? 0)) / 2;
    const footMidZ = ((inputs.footPositions[2] ?? 0) + (inputs.footPositions[5] ?? 0)) / 2;
    const dx = (inputs.centreOfMass[0] ?? 0) - footMidX;
    const dy = (inputs.centreOfMass[1] ?? 0) - footMidY;
    const dz = (inputs.centreOfMass[2] ?? 0) - footMidZ;
    out[k++] = (r[0] ?? 0) * dx + (r[3] ?? 0) * dy + (r[6] ?? 0) * dz;
    out[k++] = (r[1] ?? 0) * dx + (r[4] ?? 0) * dy + (r[7] ?? 0) * dz;

    // Where the centre of mass is going. An inverted pendulum with a 0.31 s
    // time constant is already lost by the time position alone says so.
    const vx = ((inputs.centreOfMass[0] ?? 0) - (inputs.previousCentreOfMass[0] ?? 0)) / inputs.controlDt;
    const vy = ((inputs.centreOfMass[1] ?? 0) - (inputs.previousCentreOfMass[1] ?? 0)) / inputs.controlDt;
    const vz = ((inputs.centreOfMass[2] ?? 0) - (inputs.previousCentreOfMass[2] ?? 0)) / inputs.controlDt;
    out[k++] = (r[0] ?? 0) * vx + (r[3] ?? 0) * vy + (r[6] ?? 0) * vz;
    out[k++] = (r[1] ?? 0) * vx + (r[4] ?? 0) * vy + (r[7] ?? 0) * vz;

    out[k++] = (inputs.footPositions[2] ?? 0) < CONTACT_HEIGHT ? 1 : 0;
    out[k++] = (inputs.footPositions[5] ?? 0) < CONTACT_HEIGHT ? 1 : 0;

    for (let i = 0; i < JOINT_COUNT; i += 1) out[k++] = inputs.previousAction[i] ?? 0;

    return out;
  }
}
