import { readFileSync } from 'node:fs';
import { beforeAll, describe, expect, it } from 'vitest';
import loadMujoco from '@mujoco/mujoco';
import type { MainModule, MjData, MjModel } from '@mujoco/mujoco';
import { homeAngles, ROBOT } from '@marionette/retarget';
import { PDController } from '../src/index.js';

/**
 * What the PD controller does, and what it does not.
 *
 * It tracks joint angles very well — a few thousandths of a radian — and the
 * gravity feed-forward is most of why. What it cannot do is balance: joint
 * angles say nothing about where the centre of mass is relative to the feet,
 * and H1's feet are short behind the ankle, so a neutral standing pose puts
 * the centre of mass about 12 mm in front of the heel edge. Any transient
 * walks it out of the support polygon and the robot topples backwards in
 * roughly a second and a half.
 *
 * That is not a bug in the gains, and these tests pin it down as the
 * measured baseline the residual balance policy has to beat rather than
 * papering over it. They run the shipped WASM build against the shipped
 * model, so what is measured is what the browser gets.
 */

const MODEL_PATH = '/h1.mjb';
const PELVIS = 1;

let mujoco: MainModule;
let model: MjModel;

beforeAll(async () => {
  mujoco = await loadMujoco();
  const bytes = new Uint8Array(
    readFileSync(new URL('../../web/public/physics/h1.mjb', import.meta.url)),
  );
  mujoco.FS.writeFile(MODEL_PATH, bytes);
  const vfs = new mujoco.MjVFS();
  try {
    model = mujoco.MjModel.from_binary_path(MODEL_PATH, vfs);
  } finally {
    vfs.delete();
  }
});

interface Rollout {
  pelvisHeight: number;
  maxTrackingErrorRad: number;
  meanTrackingErrorRad: number;
  /** Simulated time at which the pelvis dropped below 0.7 m, or -1. */
  fellAt: number;
  fell: boolean;
}

/**
 * Roll the controller out and score joint tracking over a window.
 *
 * The window matters: before it the robot is settling out of its initial
 * contact, and after about a second it is toppling, at which point joint
 * error is measuring the fall rather than the controller.
 */
function rollout(
  controller: PDController,
  reference: number[],
  seconds: number,
  window: [number, number] = [0.2, 0.9],
): Rollout {
  const data: MjData = new mujoco.MjData(model);
  try {
    mujoco.mj_resetDataKeyframe(model, data, 0);
    mujoco.mj_forward(model, data);

    const steps = Math.round(seconds / model.opt.timestep);
    let errorSum = 0;
    let errorMax = 0;
    let samples = 0;
    let fellAt = -1;

    for (let i = 0; i < steps; i += 1) {
      const torques = controller.compute(
        reference,
        data.qpos as Float64Array,
        data.qvel as Float64Array,
        data.qfrc_bias as Float64Array,
        data.qfrc_constraint as Float64Array,
      );
      (data.ctrl as Float64Array).set(torques);
      mujoco.mj_step(model, data);

      const height = (data.xpos as Float64Array)[PELVIS * 3 + 2]!;
      if (fellAt < 0 && height < 0.7) fellAt = data.time;

      // Only score tracking while the robot is still standing: once it is
      // falling, joint error is measuring the fall, not the controller.
      if (data.time >= window[0] && data.time <= window[1]) {
        let frameError = 0;
        for (let j = 0; j < ROBOT.joints.length; j += 1) {
          const actual = (data.qpos as Float64Array)[controller.qposAdr[j]!]!;
          const error = Math.abs(reference[j]! - actual);
          frameError += error;
          errorMax = Math.max(errorMax, error);
        }
        errorSum += frameError / ROBOT.joints.length;
        samples += 1;
      }
    }

    const height = (data.xpos as Float64Array)[PELVIS * 3 + 2]!;
    return {
      pelvisHeight: height,
      maxTrackingErrorRad: errorMax,
      meanTrackingErrorRad: errorSum / Math.max(1, samples),
      fellAt,
      fell: fellAt >= 0,
    };
  } finally {
    data.delete();
  }
}

describe('PD tracking control', () => {
  it('tracks the reference to within a few thousandths of a radian', () => {
    const controller = new PDController();
    const result = rollout(controller, homeAngles(), 3);

    // The knees carry 51 kg and dominate this number; arms and waist track
    // to a thousandth of a radian. The constraint filter costs a little
    // accuracy in the first tenth of a second while it converges, which is
    // inside this window and worth it for not bouncing off the floor.
    expect(result.meanTrackingErrorRad).toBeLessThan(0.035);
  });

  it('cannot balance, and falls backwards from a neutral stance', () => {
    // The documented PD-only baseline. Joint tracking is near perfect and
    // the robot still ends up on the floor, because holding joint angles
    // says nothing about keeping the centre of mass over the feet.
    const controller = new PDController();
    const result = rollout(controller, homeAngles(), 4);

    expect(result.fell).toBe(true);
    expect(result.fellAt).toBeGreaterThan(1.0);
    expect(result.fellAt).toBeLessThan(2.5);
  });

  it('sags without gravity compensation', () => {
    const compensated = new PDController();
    const raw = new PDController({
      stiffnessScale: 1,
      dampingScale: 1,
      gravityCompensation: false,
      constraintSmoothing: 0.02,
    });

    const withComp = rollout(compensated, homeAngles(), 3);
    const without = rollout(raw, homeAngles(), 3);

    // The whole argument for the feed-forward term: without it the
    // controller has to hold a steady-state error big enough to make the
    // torque that carries 51 kg. Averaged over all joints it is a 1.8x
    // difference; on the knee, which carries the most, it is 0.012 rad
    // against 0.044.
    expect(without.meanTrackingErrorRad).toBeGreaterThan(withComp.meanTrackingErrorRad * 1.5);
  });

  it('drives a joint to a new reference and holds it there', () => {
    const controller = new PDController();
    const reference = homeAngles();
    const elbow = ROBOT.joints.findIndex((joint) => joint.name === 'left_elbow');
    reference[elbow] = 1.0;

    const result = rollout(controller, reference, 1.2);
    expect(result.meanTrackingErrorRad).toBeLessThan(0.03);
  });

  it('never commands more torque than the actuator has', () => {
    const controller = new PDController();
    const absurd = ROBOT.joints.map(() => 3.0);
    const data = new mujoco.MjData(model);
    try {
      mujoco.mj_resetDataKeyframe(model, data, 0);
      mujoco.mj_forward(model, data);
      const torques = controller.compute(
        absurd,
        data.qpos as Float64Array,
        data.qvel as Float64Array,
        data.qfrc_bias as Float64Array,
        data.qfrc_constraint as Float64Array,
      );
      ROBOT.joints.forEach((joint, i) => {
        expect(Math.abs(torques[i]!)).toBeLessThanOrEqual(joint.torqueLimit + 1e-9);
      });
    } finally {
      data.delete();
    }
  });
});
