import {
  applyResidual,
  composeReference,
  ObservationBuilder,
  PDController,
} from '@marionette/control';
import { ROBOT } from '@marionette/retarget';
import { BalancePolicy } from './control/balancePolicy.js';
import { DisturbanceLog, type DisturbanceStats, type PushRequest } from './control/disturbance.js';
import { PerformanceMonitor, type PerformanceState } from './performance.js';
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
  /** Whether the learned balance policy is running. */
  policy: 'residual' | 'pd-only';
  /** Milliseconds per policy inference. */
  policyMs: number;
  disturbance: DisturbanceStats;
  performance: PerformanceState;
  /** Camera-to-render latency in milliseconds, over a rolling window. */
  latency: { p50: number; p95: number; samples: number };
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
  private readonly observation = new ObservationBuilder();
  private readonly disturbance = new DisturbanceLog();
  private readonly performance = new PerformanceMonitor();
  /** Rolling window of camera-to-render latencies, in milliseconds. */
  private readonly latencies: number[] = [];
  private lastMeasuredFrame = 0;
  private policy: BalancePolicy | null = null;

  /** Reference the controller tracks: arms from the person, legs neutral. */
  private readonly reference = new Float64Array(ROBOT.joints.length);
  private readonly target = new Float64Array(ROBOT.joints.length);
  private readonly previousCom = new Float64Array(3);
  private policyEnabled = true;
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
    policy: 'pd-only',
    policyMs: 0,
    disturbance: { total: 0, recovered: 0, rate: null, last: null, pending: false },
    performance: { mode: 'local', overBudgetShare: 0, droppedFrames: 0, reason: null },
    latency: { p50: 0, p95: 0, samples: 0 },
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
      // Reference first: the person above the waist, a fixed stance below.
      composeReference(this.retarget.jointAngles, this.reference);
      // Then the policy's correction, or nothing if it is not running.
      applyResidual(
        this.reference,
        this.policy && this.policyEnabled ? this.policy.residual : null,
        this.target,
      );

      const torques = this.pd.compute(
        this.target,
        sim.qpos,
        sim.qvel,
        sim.biasForces,
        sim.constraintForces,
      );
      sim.ctrl.set(torques);
    });

    // The policy is an improvement, not a prerequisite. If it fails to load,
    // the PD controller keeps tracking and the telemetry panel says so.
    BalancePolicy.load()
      .then((policy) => {
        if (this.running) this.policy = policy;
        else void policy.dispose();
      })
      .catch(() => {
        this.policy = null;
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
    this.pd.reset();
    this.policy?.clear();
    this.disturbance.cancel();
    this.previousCom.fill(0);
  }

  /** Shove the robot. Returns false when there is nothing to shove yet. */
  push(request: PushRequest): boolean {
    const simulation = this.simulation;
    if (!simulation || simulation.driveMode !== 'dynamic') return false;
    this.disturbance.push(simulation, request);
    return true;
  }

  /** The device performance monitor, for fault injection and benchmarks. */
  get performanceMonitor(): PerformanceMonitor {
    return this.performance;
  }

  /** Turn the learned residual off, for the PD-only ablation. */
  setPolicyEnabled(enabled: boolean): void {
    this.policyEnabled = enabled;
    if (!enabled) this.policy?.clear();
  }

  get disturbanceHistory() {
    return this.disturbance.history;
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
    void this.policy?.dispose();
    this.policy = null;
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
    this.disturbance.observe(simulation);
    this.updatePolicy(simulation, elapsed);
    const physicsEnd = performance.now();

    scene.syncBodies(simulation.xpos, simulation.xquat, simulation.bodies);
    scene.render();
    const renderEnd = performance.now();

    // Latency is measured once per *pose* frame, not once per rendered
    // frame: rendering the same pose twice does not make it fresher.
    const frameTimestamp = this.retarget.frameTimestamp;
    if (frameTimestamp > 0 && frameTimestamp !== this.lastMeasuredFrame) {
      this.lastMeasuredFrame = frameTimestamp;
      this.latencies.push(renderEnd - frameTimestamp);
      if (this.latencies.length > 240) this.latencies.shift();
    }

    // Judge the device on the whole frame, not just our share of it: what
    // matters to a visitor is whether the page holds 60 fps.
    this.performance.record(Math.min(elapsed * 1000, 1000), now);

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

  /**
   * Run the policy once per rendered frame against the latest state.
   *
   * Inference is asynchronous and the physics loop is not, so the controller
   * uses the most recent residual rather than waiting for a fresh one. The
   * lag is at most a frame, against a robot whose falling time constant is
   * 0.31 s.
   */
  private updatePolicy(simulation: RobotSimulation, elapsed: number): void {
    const policy = this.policy;
    if (!policy || !this.policyEnabled || simulation.driveMode !== 'dynamic') return;

    const values = this.observation.build({
      pelvisRotation: simulation.pelvisRotation,
      qpos: simulation.qpos,
      qvel: simulation.qvel,
      centreOfMass: simulation.centreOfMass,
      previousCentreOfMass: this.previousCom,
      controlDt: Math.max(elapsed, 1e-3),
      footPositions: simulation.footPositions,
      reference: this.reference,
      nextReference: this.reference,
      previousAction: policy.residual,
      qposAdr: simulation.qposAdr,
      dofAdr: simulation.dofAdr,
    });

    policy.update(values);
    this.previousCom.set(simulation.centreOfMass);
  }

  private latencyStats(): { p50: number; p95: number; samples: number } {
    if (this.latencies.length === 0) return { p50: 0, p95: 0, samples: 0 };
    const sorted = [...this.latencies].sort((a, b) => a - b);
    const at = (q: number) => sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * q))]!;
    return { p50: at(0.5), p95: at(0.95), samples: sorted.length };
  }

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
      policy: this.policy && this.policyEnabled ? 'residual' : 'pd-only',
      policyMs: this.policy?.averageMs ?? 0,
      disturbance: this.disturbance.stats,
      performance: this.performance.state(),
      latency: this.latencyStats(),
    };
    for (const listener of this.listeners) listener(this.stats);

    this.accumulated.frames = 0;
    this.accumulated.steps = 0;
    this.accumulated.physicsMs = 0;
    this.accumulated.renderMs = 0;
    this.accumulated.since = performance.now();
  }
}
