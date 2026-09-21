import { ROBOT } from '@marionette/retarget';
import type { MainModule, MjData, MjModel } from '@mujoco/mujoco';

/**
 * MuJoCo running in the browser.
 *
 * The runtime is served from this origin (see scripts/vendor-wasm.mjs) and
 * the model is a precompiled .mjb with the visual meshes stripped out, so the
 * physics download is 51 KB rather than the 14 MB of STL the Menagerie
 * description carries. Meshes are the renderer's business, not the solver's.
 */

const RUNTIME_PATH = '/mujoco/mujoco.js';
const MODEL_URL = '/physics/h1.mjb';
const MODEL_PATH = '/h1.mjb';

/** Velocity magnitude past which we call the solver diverged, in rad/s or m/s. */
const VELOCITY_LIMIT = 500;

/**
 * Is this state something the solver can have produced, or has it diverged?
 *
 * A diverging solver shows up as NaN or as velocities no physical humanoid
 * could reach. Either way the state is garbage and must not be rendered, so
 * the caller rolls back rather than drawing it or freezing.
 *
 * Exported as a pure function so the fault path can be tested without a
 * simulation to break.
 */
export function isStableState(
  qpos: ArrayLike<number>,
  qvel: ArrayLike<number>,
  velocityLimit = VELOCITY_LIMIT,
): boolean {
  for (let i = 0; i < qvel.length; i += 1) {
    const value = qvel[i]!;
    if (!Number.isFinite(value) || Math.abs(value) > velocityLimit) return false;
  }
  for (let i = 0; i < qpos.length; i += 1) {
    if (!Number.isFinite(qpos[i]!)) return false;
  }
  return true;
}

/**
 * Free-root pose held in kinematic mode: standing at the origin, upright.
 * Taken from the model's home keyframe so the robot sits at the same height
 * the controller will later hold it at.
 */
const HOME_ROOT = ROBOT.homeQpos.slice(0, 7);

/**
 * The stance the robot stands up in before a reference arrives. Mirrors
 * NEUTRAL_LEG_POSE in the training environment and `composeReference` in
 * @marionette/control; the arms start at zero, which is a valid pose to
 * hold.
 */
const NEUTRAL_STANCE: readonly number[] = ROBOT.joints.map((joint) => {
  if (joint.name.endsWith('knee')) return 0.1;
  if (joint.name.endsWith('ankle')) return -0.1;
  return 0;
});

/** A disturbance applied to the robot's torso. */
export interface Push {
  /** Force in newtons, in world coordinates. */
  force: readonly [number, number, number];
  /** How long to apply it, in seconds. */
  durationSeconds: number;
}

export interface SimulationFaults {
  /** Times the solver produced NaN or an exploding velocity and was reset. */
  instability: number;
}

export interface BodyPose {
  name: string;
  /** Index into the flat xpos/xquat arrays. */
  index: number;
}

/**
 * How the robot is driven.
 *
 * `kinematic` writes joint angles straight into the state and holds the root
 * in place, so retargeting quality can be judged with control quality out of
 * the picture. `dynamic` runs the solver and lets torques do the work.
 */
export type DriveMode = 'kinematic' | 'dynamic';

/**
 * Called before every physics step so the controller runs at the solver's
 * rate rather than the render rate. A controller that only updated once per
 * drawn frame would be a 60 Hz loop pretending to be a 500 Hz one.
 */
export type StepController = (simulation: RobotSimulation) => void;

type MujocoModule = MainModule;

let runtimePromise: Promise<MujocoModule> | null = null;

async function loadRuntime(): Promise<MujocoModule> {
  if (!runtimePromise) {
    runtimePromise = (async () => {
      // Loaded from public/ at run time rather than through the bundler: the
      // Emscripten glue resolves mujoco.wasm relative to its own module URL,
      // so the two files have to stay next to each other. The URL is built at
      // run time so the bundler does not try to resolve it during transform.
      const url = new URL(RUNTIME_PATH, window.location.href).href;
      const module = (await import(/* @vite-ignore */ url)) as {
        default: (options?: unknown) => Promise<MujocoModule>;
      };
      return module.default();
    })().catch((error) => {
      runtimePromise = null;
      throw error;
    });
  }
  return runtimePromise;
}

export class RobotSimulation {
  private readonly faults: SimulationFaults = { instability: 0 };

  /** Last state known to be finite and bounded, for recovery after a blowup. */
  private readonly snapshotQpos: Float64Array;
  private readonly snapshotQvel: Float64Array;
  private snapshotValid = false;
  private accumulator = 0;
  private mode: DriveMode = 'dynamic';
  private controller: StepController | null = null;

  /** qpos indices of the actuated joints, in the retargeter's joint order. */
  private readonly jointQposAdr = ROBOT.joints.map((joint) => joint.qposAdr);
  private readonly jointDofAdr = ROBOT.joints.map((joint) => joint.dofAdr);

  private torsoBodyId = 0;
  private pelvisBodyId = 0;
  private footSiteIds: number[] = [];
  private pushStepsLeft = 0;
  private readonly pushForce = new Float64Array(3);
  /** Support rig wrench for the pelvis: force then torque. */
  private readonly supportWrench = new Float64Array(6);

  private constructor(
    private readonly mujoco: MujocoModule,
    private readonly model: MjModel,
    private readonly data: MjData,
    readonly bodies: readonly BodyPose[],
  ) {
    this.snapshotQpos = new Float64Array(model.nq);
    this.snapshotQvel = new Float64Array(model.nv);
  }

  static async load(): Promise<RobotSimulation> {
    const mujoco = await loadRuntime();

    const response = await fetch(MODEL_URL);
    if (!response.ok) throw new Error(`robot model unavailable (${response.status})`);
    const bytes = new Uint8Array(await response.arrayBuffer());
    mujoco.FS.writeFile(MODEL_PATH, bytes);

    const vfs = new mujoco.MjVFS();
    let model: MjModel;
    try {
      model = mujoco.MjModel.from_binary_path(MODEL_PATH, vfs);
    } finally {
      vfs.delete();
    }

    const data = new mujoco.MjData(model);
    const bodies: BodyPose[] = [];
    for (let i = 0; i < model.nbody; i += 1) {
      bodies.push({
        name: mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY.value, i),
        index: i,
      });
    }

    const simulation = new RobotSimulation(mujoco, model, data, bodies);
    simulation.resolveIds();
    simulation.reset();
    return simulation;
  }

  /** Look up the bodies and sites the controller and the policy need. */
  private resolveIds(): void {
    const body = (name: string) =>
      this.mujoco.mj_name2id(this.model, this.mujoco.mjtObj.mjOBJ_BODY.value, name);
    const site = (name: string) =>
      this.mujoco.mj_name2id(this.model, this.mujoco.mjtObj.mjOBJ_SITE.value, name);

    this.torsoBodyId = body('torso_link');
    this.pelvisBodyId = body('pelvis');
    this.footSiteIds = [site('left_foot'), site('right_foot')];
  }

  get timestep(): number {
    return this.model.opt.timestep;
  }

  /** qpos index per actuated joint, in the retargeter's joint order. */
  get qposAdr(): readonly number[] {
    return this.jointQposAdr;
  }

  /** qvel index per actuated joint. */
  get dofAdr(): readonly number[] {
    return this.jointDofAdr;
  }

  /** Pelvis rotation, world from body, row-major 3x3. */
  get pelvisRotation(): Float64Array {
    const xmat = this.data.xmat as Float64Array;
    return xmat.subarray(this.pelvisBodyId * 9, this.pelvisBodyId * 9 + 9);
  }

  /** Height of the pelvis above the floor, in metres. */
  get pelvisHeight(): number {
    return this.xpos[this.pelvisBodyId * 3 + 2] ?? 0;
  }

  /** How upright the robot is: 1 standing, 0 lying down. */
  get uprightness(): number {
    // Third row of the pelvis rotation dotted with world up.
    return this.pelvisRotation[8] ?? 0;
  }

  /** Whole-model centre of mass, in world coordinates. */
  get centreOfMass(): Float64Array {
    return (this.data.subtree_com as Float64Array).subarray(0, 3);
  }

  /**
   * Horizontal distance from the centre of mass to the midpoint of the
   * feet, in metres. This is the number that decides whether the robot is
   * about to fall over: H1's support polygon runs from 35 mm behind the
   * ankle to 180 mm in front of it.
   */
  get centreOfMassOffset(): number {
    const com = this.centreOfMass;
    const feet = this.footPositions;
    const midX = ((feet[0] ?? 0) + (feet[3] ?? 0)) / 2;
    const midY = ((feet[1] ?? 0) + (feet[4] ?? 0)) / 2;
    return Math.hypot((com[0] ?? 0) - midX, (com[1] ?? 0) - midY);
  }

  /** World positions of the two foot sites, 3 floats each. */
  get footPositions(): Float64Array {
    const sites = this.data.site_xpos as Float64Array;
    const out = new Float64Array(6);
    this.footSiteIds.forEach((id, i) => {
      out[i * 3] = sites[id * 3] ?? 0;
      out[i * 3 + 1] = sites[id * 3 + 1] ?? 0;
      out[i * 3 + 2] = sites[id * 3 + 2] ?? 0;
    });
    return out;
  }

  /**
   * Shove the robot's torso. The force is applied for `durationSeconds` of
   * simulated time, which is what makes a push an impulse rather than a
   * permanent wind.
   */
  applyPush(push: Push): void {
    this.pushForce.set(push.force);
    this.pushStepsLeft = Math.max(1, Math.round(push.durationSeconds / this.timestep));
  }

  get pushActive(): boolean {
    return this.pushStepsLeft > 0;
  }

  /** Total mass of the robot, in kilograms. */
  get massKg(): number {
    const masses = this.model.body_mass as Float64Array;
    let total = 0;
    for (let i = 0; i < masses.length; i += 1) total += masses[i] ?? 0;
    return total;
  }

  /** Pelvis position in world coordinates. */
  get pelvisPosition(): readonly number[] {
    const base = this.pelvisBodyId * 3;
    const xpos = this.xpos;
    return [xpos[base] ?? 0, xpos[base + 1] ?? 0, xpos[base + 2] ?? 0];
  }

  /** Pelvis angular velocity, world coordinates. */
  get pelvisAngularVelocity(): readonly [number, number, number] {
    const qvel = this.qvel;
    return [qvel[3] ?? 0, qvel[4] ?? 0, qvel[5] ?? 0];
  }

  /**
   * Set the support rig's wrench on the pelvis. Applied every physics step
   * until changed; zero it to take the robot off the rig.
   */
  setSupportWrench(force: readonly number[], torque: readonly number[]): void {
    this.supportWrench[0] = force[0] ?? 0;
    this.supportWrench[1] = force[1] ?? 0;
    this.supportWrench[2] = force[2] ?? 0;
    this.supportWrench[3] = torque[0] ?? 0;
    this.supportWrench[4] = torque[1] ?? 0;
    this.supportWrench[5] = torque[2] ?? 0;
  }

  get driveMode(): DriveMode {
    return this.mode;
  }

  setDriveMode(mode: DriveMode): void {
    if (mode === this.mode) return;
    this.mode = mode;
    this.reset();
  }

  /**
   * Write joint angles directly into the state, in the retargeter's joint
   * order. Only meaningful in kinematic mode; in dynamic mode the controller
   * drives the joints through torques instead.
   */
  setJointAngles(angles: ArrayLike<number>): void {
    const qpos = this.qpos;
    for (let i = 0; i < this.jointQposAdr.length; i += 1) {
      const value = angles[i];
      if (typeof value === 'number' && Number.isFinite(value)) {
        qpos[this.jointQposAdr[i]!] = value;
      }
    }
  }

  /** Recompute derived quantities without advancing time. */
  forward(): void {
    this.mujoco.mj_forward(this.model, this.data);
  }

  get time(): number {
    return this.data.time;
  }

  get faultCounts(): Readonly<SimulationFaults> {
    return this.faults;
  }

  /** Live view into body world positions, 3 floats per body. */
  get xpos(): Float64Array {
    return this.data.xpos as Float64Array;
  }

  /** Live view into body world orientations as w,x,y,z quaternions. */
  get xquat(): Float64Array {
    return this.data.xquat as Float64Array;
  }

  get qpos(): Float64Array {
    return this.data.qpos as Float64Array;
  }

  get qvel(): Float64Array {
    return this.data.qvel as Float64Array;
  }

  get ctrl(): Float64Array {
    return this.data.ctrl as Float64Array;
  }

  /** Bias forces: gravity plus Coriolis and centrifugal, per degree of freedom. */
  get biasForces(): Float64Array {
    return this.data.qfrc_bias as Float64Array;
  }

  /** Constraint forces, which for a standing robot is the ground holding it up. */
  get constraintForces(): Float64Array {
    return this.data.qfrc_constraint as Float64Array;
  }

  /** Install the per-step controller. Pass null to let the robot go slack. */
  setController(controller: StepController | null): void {
    this.controller = controller;
  }

  /**
   * Stand the robot up at the pose the controller is about to ask for.
   *
   * Not the model's home keyframe. That is a deep squat — knees at 0.8 rad —
   * and the controller's reference is a near-straight stance, so starting
   * there hands the PD controller a 0.7 rad error on each knee at t=0. It
   * does exactly what it is told: 174 Nm of knee extension, the robot
   * launches itself at 1 m/s, spends a third of a second airborne, and
   * comes down badly. It falls at 1.4 s, every time, before anyone has
   * touched anything.
   *
   * The balance policy cannot save that. Every training episode begins at
   * the reference pose with the feet settled on the floor, so a robot
   * jumping out of a squat is a state it has never seen.
   *
   * @param reference joint angles to stand up in, or neutral if omitted
   */
  reset(reference?: ArrayLike<number>): void {
    this.mujoco.mj_resetData(this.model, this.data);

    const qpos = this.qpos;
    // Upright, at a height that leaves the feet clear of the floor; the
    // settle step below puts them down.
    qpos[0] = 0;
    qpos[1] = 0;
    qpos[2] = 1.1;
    qpos[3] = 1;
    qpos[4] = 0;
    qpos[5] = 0;
    qpos[6] = 0;

    for (let i = 0; i < this.jointQposAdr.length; i += 1) {
      const target = reference?.[i];
      const fallback = NEUTRAL_STANCE[i] ?? 0;
      qpos[this.jointQposAdr[i]!] =
        typeof target === 'number' && Number.isFinite(target) ? target : fallback;
    }

    this.qvel.fill(0);
    this.mujoco.mj_forward(this.model, this.data);
    this.settleOnGround();

    this.pushStepsLeft = 0;
    this.pushForce.fill(0);
    this.supportWrench.fill(0);
    this.accumulator = 0;
    this.takeSnapshot();
  }

  /**
   * Drop the root until the lower foot rests on the floor.
   *
   * Two millimetres of clearance rather than zero: the foot collision
   * capsules sit slightly below the site, and starting them interpenetrating
   * produces a contact impulse of its own.
   */
  private settleOnGround(): void {
    const feet = this.footPositions;
    const lowest = Math.min(feet[2] ?? 0, feet[5] ?? 0);
    const qpos = this.qpos;
    qpos[2] = (qpos[2] ?? 0) - (lowest - 0.02);
    this.mujoco.mj_forward(this.model, this.data);
  }

  /**
   * Advance the simulation by wall-clock seconds at the model's fixed
   * timestep. Physics runs at its own rate; a slow render frame changes how
   * often the robot is drawn, never how it behaves.
   *
   * @returns the number of physics steps taken.
   */
  advance(elapsedSeconds: number, maxSteps = 24): number {
    if (this.mode === 'kinematic') {
      // Hold the root still and simply evaluate the pose that was written in.
      const qpos = this.qpos;
      const home = this.homeRoot;
      for (let i = 0; i < 7; i += 1) qpos[i] = home[i]!;
      this.qvel.fill(0);
      this.forward();
      return 0;
    }

    // A long stall (backgrounded tab, blocking load) must not be repaid as a
    // burst of hundreds of steps: drop the backlog instead.
    this.accumulator = Math.min(this.accumulator + elapsedSeconds, maxSteps * this.timestep);

    let steps = 0;
    while (this.accumulator >= this.timestep && steps < maxSteps) {
      this.controller?.(this);
      this.writeExternalForces();
      this.mujoco.mj_step(this.model, this.data);
      this.accumulator -= this.timestep;
      steps += 1;

      if (!this.isStable()) {
        this.recover();
        break;
      }
    }

    if (steps > 0) this.takeSnapshot();
    return steps;
  }

  /**
   * Write the external wrenches for this step: the support rig on the
   * pelvis, a visitor's shove on the torso.
   */
  private writeExternalForces(): void {
    const applied = this.data.xfrc_applied as Float64Array;
    applied.fill(0);

    const pelvis = this.pelvisBodyId * 6;
    for (let i = 0; i < 6; i += 1) applied[pelvis + i] = this.supportWrench[i]!;

    if (this.pushStepsLeft > 0) {
      const torso = this.torsoBodyId * 6;
      applied[torso] = (applied[torso] ?? 0) + this.pushForce[0]!;
      applied[torso + 1] = (applied[torso + 1] ?? 0) + this.pushForce[1]!;
      applied[torso + 2] = (applied[torso + 2] ?? 0) + this.pushForce[2]!;
      this.pushStepsLeft -= 1;
    }
  }

  /** The free root's home pose, used to pin the robot in kinematic mode. */
  private get homeRoot(): number[] {
    return HOME_ROOT;
  }

  /** Step exactly once, for deterministic tests and benchmarks. */
  step(): void {
    this.controller?.(this);
    this.writeExternalForces();
    this.mujoco.mj_step(this.model, this.data);
    if (!this.isStable()) this.recover();
    else this.takeSnapshot();
  }

  dispose(): void {
    this.data.delete();
    this.model.delete();
  }

  /**
   * A diverging solver shows up as NaN or as velocities no physical humanoid
   * could reach. Either way the state is garbage and must not be rendered.
   */
  private isStable(): boolean {
    return isStableState(this.qpos, this.qvel);
  }

  private takeSnapshot(): void {
    this.snapshotQpos.set(this.qpos);
    this.snapshotQvel.set(this.qvel);
    this.snapshotValid = true;
  }

  private recover(): void {
    this.faults.instability += 1;
    if (this.snapshotValid) {
      this.qpos.set(this.snapshotQpos);
      this.qvel.set(this.snapshotQvel);
      this.mujoco.mj_forward(this.model, this.data);
    } else {
      this.reset();
    }
    this.accumulator = 0;
  }
}
