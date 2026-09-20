import { readFileSync } from 'node:fs';
import { beforeAll, describe, expect, it } from 'vitest';
import loadMujoco from '@mujoco/mujoco';
import type { MainModule, MjData, MjModel } from '@mujoco/mujoco';

/**
 * Physics checks against the exact binary the browser downloads.
 *
 * These run the real MuJoCo WASM build in Node, so they test the shipped
 * artifact rather than a native build that happens to be lying around.
 */

const MODEL_PATH = '/h1.mjb';
const PELVIS_BODY = 1;

let mujoco: MainModule;
let model: MjModel;

beforeAll(async () => {
  mujoco = await loadMujoco();
  const bytes = new Uint8Array(
    readFileSync(new URL('../public/physics/h1.mjb', import.meta.url)),
  );
  mujoco.FS.writeFile(MODEL_PATH, bytes);
  const vfs = new mujoco.MjVFS();
  try {
    model = mujoco.MjModel.from_binary_path(MODEL_PATH, vfs);
  } finally {
    vfs.delete();
  }
});

function freshData(): MjData {
  const data = new mujoco.MjData(model);
  mujoco.mj_resetDataKeyframe(model, data, 0);
  mujoco.mj_forward(model, data);
  return data;
}

function pelvisHeight(data: MjData): number {
  return (data.xpos as Float64Array)[PELVIS_BODY * 3 + 2]!;
}

describe('H1 web model', () => {
  it('has the degrees of freedom the source description declares', () => {
    expect(model.nq).toBe(26); // 19 joints + a 7-dof free root
    expect(model.nv).toBe(25);
    expect(model.nu).toBe(19);
    expect(model.nbody).toBe(21);
    expect(model.opt.timestep).toBeCloseTo(0.002, 6);
  });

  it('starts standing at the home keyframe', () => {
    const data = freshData();
    try {
      expect(pelvisHeight(data)).toBeCloseTo(0.98, 3);
    } finally {
      data.delete();
    }
  });

  it('falls under gravity and settles on the floor', () => {
    const data = freshData();
    try {
      const start = pelvisHeight(data);

      // Two seconds of no actuation at all.
      for (let i = 0; i < 1000; i += 1) mujoco.mj_step(model, data);
      const fallen = pelvisHeight(data);
      expect(fallen).toBeLessThan(start - 0.4);

      // Another three seconds: it must come to rest, not sink or explode.
      for (let i = 0; i < 1500; i += 1) mujoco.mj_step(model, data);
      const settled = pelvisHeight(data);
      expect(settled).toBeGreaterThan(0.0);
      expect(Math.abs(settled - fallen)).toBeLessThan(0.25);

      const qvel = data.qvel as Float64Array;
      const speed = Math.max(...Array.from(qvel, Math.abs));
      expect(speed).toBeLessThan(1.0);
    } finally {
      data.delete();
    }
  });

  it('stays finite through a rollout of random torques', () => {
    const data = freshData();
    try {
      const ctrl = data.ctrl as Float64Array;
      let seed = 12345;
      const random = () => {
        seed = (seed * 1103515245 + 12345) & 0x7fffffff;
        return seed / 0x7fffffff - 0.5;
      };

      for (let i = 0; i < 2500; i += 1) {
        for (let j = 0; j < model.nu; j += 1) ctrl[j] = random() * 60;
        mujoco.mj_step(model, data);
      }

      const qpos = data.qpos as Float64Array;
      const qvel = data.qvel as Float64Array;
      expect(Array.from(qpos).every(Number.isFinite)).toBe(true);
      expect(Array.from(qvel).every(Number.isFinite)).toBe(true);
    } finally {
      data.delete();
    }
  });

  it('steps fast enough to sustain 100 Hz with room to spare', () => {
    const data = freshData();
    try {
      const steps = 2000;
      const started = performance.now();
      for (let i = 0; i < steps; i += 1) mujoco.mj_step(model, data);
      const elapsedMs = performance.now() - started;
      const perStepMs = elapsedMs / steps;

      // 500 Hz of simulation inside a 16.7 ms frame needs ~10 steps at well
      // under 1.6 ms each. This is a floor, not a benchmark: the measured
      // numbers live in bench/RESULTS.md.
      expect(perStepMs).toBeLessThan(1.0);
    } finally {
      data.delete();
    }
  });
});
