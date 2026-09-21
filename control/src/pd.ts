import { clamp, ROBOT } from '@marionette/retarget';
import gains from '../gains.json' with { type: 'json' };

/**
 * PD tracking control with gravity compensation.
 *
 * The baseline controller: drive each joint towards the retargeted reference
 * with a proportional-derivative law, and feed forward the bias forces so the
 * robot is not spending its whole error budget fighting its own weight.
 *
 *   tau = kp (q_ref - q) - kd q_dot + (bias - filtered constraint)
 *
 * The feed-forward term deserves a note. `qfrc_bias` is gravity plus
 * Coriolis and centrifugal forces, which is the whole story for a fixed-base
 * arm. A humanoid standing on the floor is not that: the ground is holding
 * most of its weight up, and those contact forces appear in
 * `qfrc_constraint`. Feeding forward the bias alone overstates what the legs
 * have to carry and leaves the knees sagging about 0.04 rad under 51 kg.
 * Static equilibrium says what the right term is — M q̈ + bias = actuator +
 * constraint, so at rest actuator = bias - constraint.
 *
 * But `qfrc_constraint` is not a feed-forward quantity: it is a *result* of
 * the torques being applied. Feeding it straight back closes an undamped
 * algebraic loop — the legs push, the ground pushes back harder, the term
 * grows, and the robot bounces itself off the floor. Measured, it cuts time
 * to fall from 1.9 s to 1.4 s while the feet repeatedly leave the ground.
 * Low-pass filtering it breaks the loop and keeps the benefit: 3.1 s to
 * fall, knee error 0.012 rad. See
 * docs/decisions/0009-contact-aware-gravity-compensation.md.
 *
 * This is deliberately not a balance controller. It tracks a reference and
 * nothing else; keeping the robot upright when the reference is dynamically
 * unrealizable is the residual policy's job.
 */

export interface JointGain {
  kp: number;
  kd: number;
}

const GAIN_TABLE = (gains as { joints: Record<string, JointGain> }).joints;

export interface PDOptions {
  /** Scale on all proportional gains, for ablations and device tuning. */
  stiffnessScale: number;
  /** Scale on all derivative gains. */
  dampingScale: number;
  /** Feed forward the gravity and contact terms described above. */
  gravityCompensation: boolean;
  /**
   * Low-pass coefficient for the constraint term, per control step. At the
   * 500 Hz physics rate, 0.02 is roughly a 16 Hz cutoff — fast enough to
   * track a change of stance, slow enough not to close the loop.
   */
  constraintSmoothing: number;
}

export const DEFAULT_PD_OPTIONS: PDOptions = {
  stiffnessScale: 1,
  dampingScale: 1,
  gravityCompensation: true,
  constraintSmoothing: 0.02,
};

export class PDController {
  private readonly kp: Float64Array;
  private readonly kd: Float64Array;
  private readonly torqueLimit: Float64Array;
  /** qpos index per actuated joint. */
  readonly qposAdr: Int32Array;
  /** qvel index per actuated joint. */
  readonly dofAdr: Int32Array;
  readonly torques: Float64Array;
  /** Low-passed constraint forces, per actuated joint. */
  private readonly smoothedConstraint: Float64Array;

  constructor(private options: PDOptions = DEFAULT_PD_OPTIONS) {
    const joints = ROBOT.joints;
    this.kp = new Float64Array(joints.length);
    this.kd = new Float64Array(joints.length);
    this.torqueLimit = new Float64Array(joints.length);
    this.qposAdr = new Int32Array(joints.length);
    this.dofAdr = new Int32Array(joints.length);
    this.torques = new Float64Array(joints.length);
    this.smoothedConstraint = new Float64Array(joints.length);

    joints.forEach((joint, i) => {
      const gain = GAIN_TABLE[joint.name];
      if (!gain) throw new Error(`no PD gains for joint ${joint.name}`);
      this.kp[i] = gain.kp;
      this.kd[i] = gain.kd;
      this.torqueLimit[i] = joint.torqueLimit;
      this.qposAdr[i] = joint.qposAdr;
      this.dofAdr[i] = joint.dofAdr;
    });
  }

  setOptions(options: Partial<PDOptions>): void {
    this.options = { ...this.options, ...options };
  }

  /** Clear the constraint filter, after a reset or a teleport. */
  reset(): void {
    this.smoothedConstraint.fill(0);
  }

  get current(): Readonly<PDOptions> {
    return this.options;
  }

  /**
   * Compute joint torques.
   *
   * @param reference target joint angles, in actuator order
   * @param qpos full generalized position vector from the simulation
   * @param qvel full generalized velocity vector
   * @param bias MuJoCo's `qfrc_bias`, or null to skip the feed-forward term
   * @param constraint MuJoCo's `qfrc_constraint`; omit for a robot that is
   *   not in contact with anything
   * @returns the torque vector, clamped to each actuator's limit
   */
  compute(
    reference: ArrayLike<number>,
    qpos: ArrayLike<number>,
    qvel: ArrayLike<number>,
    bias: ArrayLike<number> | null,
    constraint: ArrayLike<number> | null = null,
  ): Float64Array {
    const { stiffnessScale, dampingScale, gravityCompensation, constraintSmoothing } =
      this.options;

    for (let i = 0; i < this.torques.length; i += 1) {
      const target = reference[i];
      const position = qpos[this.qposAdr[i]!] ?? 0;
      const velocity = qvel[this.dofAdr[i]!] ?? 0;

      // A missing or non-finite reference means hold position, not snap to
      // zero: the reference stream can drop out when tracking is lost.
      const desired = typeof target === 'number' && Number.isFinite(target) ? target : position;

      let torque =
        this.kp[i]! * stiffnessScale * (desired - position) -
        this.kd[i]! * dampingScale * velocity;

      if (gravityCompensation && bias) {
        const dof = this.dofAdr[i]!;
        const measured = constraint?.[dof] ?? 0;
        const smoothed =
          this.smoothedConstraint[i]! + constraintSmoothing * (measured - this.smoothedConstraint[i]!);
        this.smoothedConstraint[i] = smoothed;
        torque += (bias[dof] ?? 0) - smoothed;
      }

      const limit = this.torqueLimit[i]!;
      this.torques[i] = clamp(torque, -limit, limit);
    }

    return this.torques;
  }
}
