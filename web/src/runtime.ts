import { PDController } from '@marionette/control';
import { ROBOT } from '@marionette/retarget';
import { RobotSimulation, type DriveMode } from './physics/simulation.js';
import { DARK_THEME, LIGHT_THEME, RobotScene } from './render/robotScene.js';
import { RetargetClient } from './retarget/client.js';
import type { PoseStream } from './pose/poseStream.js';

/**
 * Owns the simulation, the renderer, and the loop that couples them.
 *
 * Physics advances by wall-clock time at its own fixed timestep; rendering
 * happens once per animation frame. The two rates are independent by
 * construction, which is what makes the frame-budget behaviour honest: a slow
 * frame means fewer draws, never a slower robot.
 */

export interface RuntimeStats {
  /** Rendered frames per second. */
  renderFps: number;
  /** Physics steps per second of wall clock. */
  physicsHz: number;
  /** Milliseconds of physics work per rendered frame. */
  physicsMs: number;
  /** Milliseconds of draw work per rendered frame. */
  renderMs: number;
  /** Times the solver diverged and the state was rolled back. */
  stabilityFaults: number;
  /** Simulated seconds elapsed. */
  simTime: number;
  /** How the robot is being driven. */
  drive: DriveMode;
}

export type StatsListener = (stats: RuntimeStats) => void;

const STATS_INTERVAL_MS = 400;

export class SimulationRuntime {
  private simulation: RobotSimulation | null = null;
  /**
   * Created with the runtime rather than inside start(): the worker takes a
   * moment to boot and the UI subscribes to its status immediately, so a
   * client that only appears once loading finishes would drop the first
   * status message and leave the panel reading dashes forever.
   */
  private readonly retarget = new RetargetClient(ROBOT.joints.length);
  private readonly pd = new PDController();
  private scene: RobotScene | null = null;
  private rafHandle: number | null = null;
  private lastFrameAt = 0;
  private running = false;

  private readonly listeners = new Set<StatsListener>();
  private accumulated = {
    frames: 0,
    steps: 0,
    physicsMs: 0,
    renderMs: 0,
    since: 0,
  };

  private stats: RuntimeStats = {
    renderFps: 0,
    physicsHz: 0,
    physicsMs: 0,
    renderMs: 0,
    stabilityFaults: 0,
    simTime: 0,
    drive: 'kinematic',
  };

  async start(
    canvas: HTMLCanvasElement,
    prefersDark: boolean,
    poseStream?: PoseStream,
  ): Promise<void> {
    const simulation = await RobotSimulation.load();
    if (this.running) {
      simulation.dispose();
      return;
    }

    const scene = new RobotScene(canvas, prefersDark ? DARK_THEME : LIGHT_THEME);
    await scene.loadRobot(simulation.bodies.map((body) => body.name));

    // The robot is driven through physics: the PD controller tracks the
    // retargeted reference with torques, at the solver's rate. Kinematic
    // drive stays available for judging retargeting with control out of the
    // picture; see setDriveMode.
    simulation.setDriveMode('dynamic');
    simulation.setController((sim) => {
      const torques = this.pd.compute(
        this.retarget.jointAngles,
        sim.qpos,
        sim.qvel,
        sim.biasForces,
        sim.constraintForces,
      );
      sim.ctrl.set(torques);
    });

    if (poseStream) this.retarget.attach(poseStream);

    this.simulation = simulation;
    this.scene = scene;
    this.running = true;
    this.lastFrameAt = performance.now();
    this.accumulated.since = this.lastFrameAt;

    scene.syncBodies(simulation.xpos, simulation.xquat, simulation.bodies);
    scene.render();
    this.loop();
  }

  onStats(listener: StatsListener): () => void {
    this.listeners.add(listener);
    listener(this.stats);
    return () => this.listeners.delete(listener);
  }

  setTheme(prefersDark: boolean): void {
    this.scene?.applyTheme(prefersDark ? DARK_THEME : LIGHT_THEME);
  }

  /** Return the robot to its home keyframe. */
  reset(): void {
    this.simulation?.reset();
  }

  /** Subscribe to the retargeting worker's status. */
  onRetargetStatus(listener: Parameters<RetargetClient['onStatus']>[0]): () => void {
    return this.retarget.onStatus(listener);
  }

  setDriveMode(mode: DriveMode): void {
    this.simulation?.setDriveMode(mode);
  }

  /** The PD controller, for ablations and gain tuning. */
  get controller(): PDController {
    return this.pd;
  }

  stop(): void {
    this.running = false;
    if (this.rafHandle !== null) cancelAnimationFrame(this.rafHandle);
    this.rafHandle = null;
    this.retarget.dispose();
    this.scene?.dispose();
    this.simulation?.dispose();
    this.scene = null;
    this.simulation = null;
    this.listeners.clear();
  }

  private loop = (): void => {
    if (!this.running) return;
    const simulation = this.simulation;
    const scene = this.scene;
    if (!simulation || !scene) return;

    const now = performance.now();
    const elapsed = Math.min((now - this.lastFrameAt) / 1000, 0.25);
    this.lastFrameAt = now;

    const physicsStart = performance.now();
    if (simulation.driveMode === 'kinematic') {
      simulation.setJointAngles(this.retarget.jointAngles);
    }
    const steps = simulation.advance(elapsed);
    const physicsEnd = performance.now();

    scene.syncBodies(simulation.xpos, simulation.xquat, simulation.bodies);
    scene.render();
    const renderEnd = performance.now();

    this.accumulated.frames += 1;
    this.accumulated.steps += steps;
    this.accumulated.physicsMs += physicsEnd - physicsStart;
    this.accumulated.renderMs += renderEnd - physicsEnd;

    const window_ = now - this.accumulated.since;
    if (window_ >= STATS_INTERVAL_MS) {
      this.publish(window_, simulation);
    }

    this.rafHandle = requestAnimationFrame(this.loop);
  };

  private publish(windowMs: number, simulation: RobotSimulation): void {
    const { frames, steps, physicsMs, renderMs } = this.accumulated;
    this.stats = {
      renderFps: (frames * 1000) / windowMs,
      physicsHz: (steps * 1000) / windowMs,
      physicsMs: physicsMs / Math.max(1, frames),
      renderMs: renderMs / Math.max(1, frames),
      stabilityFaults: simulation.faultCounts.instability,
      simTime: simulation.time,
      drive: simulation.driveMode,
    };
    for (const listener of this.listeners) listener(this.stats);

    this.accumulated.frames = 0;
    this.accumulated.steps = 0;
    this.accumulated.physicsMs = 0;
    this.accumulated.renderMs = 0;
    this.accumulated.since = performance.now();
  }
}
