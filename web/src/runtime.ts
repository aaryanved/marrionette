import {
  applyBalance,
  applyResidual,
  composeReference,
  computeSupport,
  ObservationBuilder,
  PDController,
  pelvisTiltDegrees,
} from '@marionette/control';
import { ROBOT } from '@marionette/retarget';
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
  /** Pelvis height in metres. Below ~0.5 the robot is on the floor. */
  pelvisHeight: number;
  /** 1 standing, 0 lying down. */
  uprightness: number;
  /** How far the centre of mass has drifted from the feet, in metres. */
  comOffset: number;
  /** How far the robot has walked from where it started, in metres. */
  drift: number;
  /** How the robot is being driven. */
  drive: DriveMode;
  /** Whether the learned balance policy is running. */
  policy: 'residual' | 'pd-only';
  /** Support rig: how hard it is having to help, and whether it is on. */
  support: {
    enabled: boolean;
    /** Horizontal catch force in newtons. Zero while the robot copes alone. */
    forceN: number;
    /** Upright torque in newton-metres. */
    torqueNm: number;
    /** Pelvis tilt from vertical, in degrees. */
    tiltDeg: number;
  };
  /** Milliseconds per policy inference. */
  policyMs: number;
  disturbance: DisturbanceStats;
  performance: PerformanceState;
  /** Camera-to-render latency in milliseconds, over a rolling window. */
  latency: { p50: number; p95: number; samples: number };
}

export type StatsListener = (stats: RuntimeStats) => void;

const STATS_INTERVAL_MS = 400;

/**
 * Seconds between policy decisions. The training environment took ten 2 ms
 * physics steps per action, and a policy run at a different rate is a
 * different controller.
 */
const CONTROL_PERIOD_S = 0.02;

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
  /** Latest worker status, mirrored so the stats publisher can read it. */
  private retargetStatus = { policyAvailable: false, policyMs: 0 };
  private readonly disturbance = new DisturbanceLog();
  private readonly performance = new PerformanceMonitor();
  /** Rolling window of camera-to-render latencies, in milliseconds. */
  private readonly latencies: number[] = [];
  private lastMeasuredFrame = 0;

  /** Reference the controller tracks: arms from the person, legs neutral. */
  private readonly reference = new Float64Array(ROBOT.joints.length);
  private readonly target = new Float64Array(ROBOT.joints.length);
  private readonly previousCom = new Float64Array(3);
  /** Reference one control step ago, for the reference-velocity term. */
  private readonly previousReference = new Float64Array(ROBOT.joints.length);
  private readonly nextReference = new Float64Array(ROBOT.joints.length);
  /** Seconds since the policy last ran, so it keeps to its training rate. */
  private policyClock = 0;
  /** False until previousCom holds a real sample rather than zeros. */
  private policyPrimed = false;
  /**
   * The learned residual is off until a checkpoint beats the classical
   * baseline on the same measurement. The first one did not: with the
   * centre-of-mass feedback term in place the robot stands for 35 s and the
   * rig's catch force is never used, and the policy trained against the
   * older, falling baseline drags that down to 27 s. Shipping it on by
   * default would make the demo worse to make the RL work look better.
   */
  private policyEnabled = false;
  private supportEnabled = true;
  /** Latest rig effort, sampled for telemetry. */
  private supportEffort = { forceN: 0, torqueNm: 0, tiltDeg: 0 };
  /** Centre of mass one physics step ago, for the balance term's velocity. */
  private readonly balanceCom = new Float64Array(3);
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
    pelvisHeight: 0,
    uprightness: 1,
    comOffset: 0,
    drift: 0,
    drive: 'kinematic',
    policy: 'pd-only',
    policyMs: 0,
    support: { enabled: true, forceN: 0, torqueNm: 0, tiltDeg: 0 },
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
        this.policyEnabled ? this.retarget.residual : null,
        this.target,
      );

      // Classical balance on top, at the physics rate. The same gains at
      // the policy's 50 Hz are unstable: 20 ms of delay is a large fraction
      // of the 0.31 s time constant of a falling humanoid.
      const com = sim.centreOfMass;
      const feet = sim.footPositions;
      const offset: [number, number] = [
        (com[0] ?? 0) - (((feet[0] ?? 0) + (feet[3] ?? 0)) / 2),
        (com[1] ?? 0) - (((feet[1] ?? 0) + (feet[4] ?? 0)) / 2),
      ];
      const dt = sim.timestep;
      const velocity: [number, number] = [
        ((com[0] ?? 0) - (this.balanceCom[0] ?? 0)) / dt,
        ((com[1] ?? 0) - (this.balanceCom[1] ?? 0)) / dt,
      ];
      this.balanceCom.set(com);
      applyBalance(this.target, { offset, velocity });

      const torques = this.pd.compute(
        this.target,
        sim.qpos,
        sim.qvel,
        sim.biasForces,
        sim.constraintForces,
      );
      sim.ctrl.set(torques);

      // The support rig, recomputed each step from the same state.
      if (this.supportEnabled) {
        const wrench = computeSupport({
          pelvisRotation: sim.pelvisRotation,
          angularVelocity: sim.pelvisAngularVelocity,
          offset,
          velocity,
          massKg: sim.massKg,
        });
        sim.setSupportWrench(wrench.force, wrench.torque);
        this.supportEffort = {
          forceN: wrench.forceMagnitude,
          torqueNm: wrench.torqueMagnitude,
          tiltDeg: pelvisTiltDegrees(sim.pelvisRotation),
        };
      } else {
        sim.setSupportWrench([0, 0, 0], [0, 0, 0]);
        this.supportEffort = {
          forceN: 0,
          torqueNm: 0,
          tiltDeg: pelvisTiltDegrees(sim.pelvisRotation),
        };
      }
    });

    if (poseStream) this.retarget.attach(poseStream);
    this.retarget.onStatus((status) => {
      this.retargetStatus = {
        policyAvailable: status.policyAvailable,
        policyMs: status.policyMs,
      };
    });

    this.simulation = simulation;
    this.scene = scene;
    this.running = true;
    this.lastFrameAt = performance.now();
    this.accumulated.since = this.lastFrameAt;

    scene.syncBodies(simulation.xpos, simulation.xquat, simulation.bodies);
    scene.render();
    this.loop();

    // Stand it up in the pose the controller is about to track, rather than
    // in the model's squatting keyframe.
    composeReference(this.retarget.jointAngles, this.reference);
    simulation.reset(this.reference);
    this.balanceCom.set(simulation.centreOfMass);
    this.previousCom.set(simulation.centreOfMass);

    // The robot is on screen and stepping; now fetch the models that make it
    // follow a person.
    this.retarget.loadModels();
  }

  onStats(listener: StatsListener): () => void {
    this.listeners.add(listener);
    listener(this.stats);
    return () => this.listeners.delete(listener);
  }

  setTheme(prefersDark: boolean): void {
    this.scene?.applyTheme(prefersDark ? DARK_THEME : LIGHT_THEME);
  }

  /** Stand the robot back up, in the pose the controller is tracking. */
  reset(): void {
    composeReference(this.retarget.jointAngles, this.reference);
    this.simulation?.reset(this.reference);
    this.pd.reset();
    this.retarget.clearResidual();
    this.disturbance.cancel();

    // Seed the centre-of-mass history from the actual state. Left at zeros,
    // the first observation reports the robot's centre of mass travelling at
    // about a metre a second when it is standing perfectly still, and the
    // policy reacts to a fall that is not happening.
    const simulation = this.simulation;
    if (simulation) {
      this.previousCom.set(simulation.centreOfMass);
      this.balanceCom.set(simulation.centreOfMass);
    }
    this.previousReference.set(this.reference);
    this.policyClock = 0;
    this.policyPrimed = simulation !== null;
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

  /** Take the robot off the support rig, or put it back on. */
  setSupportEnabled(enabled: boolean): void {
    this.supportEnabled = enabled;
  }

  get supportIsEnabled(): boolean {
    return this.supportEnabled;
  }

  /** Turn the learned residual off, for the PD-only ablation. */
  setPolicyEnabled(enabled: boolean): void {
    this.policyEnabled = enabled;
    if (!enabled) this.retarget.clearResidual();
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

    // Show the rig's effort on the robot itself, not only in the panel.
    // Full brightness at the catch force's cap.
    const capN = 0.25 * simulation.massKg * 9.81;
    scene.setSupportLoad(
      this.supportEnabled ? this.supportEffort.forceN / capN : 0,
      simulation.pelvisPosition,
    );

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
    if (!this.policyEnabled || simulation.driveMode !== 'dynamic') return;

    // The policy was trained on 50 Hz decisions. Running it once per
    // rendered frame would be a different controller on a 60 Hz display and
    // a different one again on a 120 Hz one.
    this.policyClock += elapsed;
    if (this.policyClock < CONTROL_PERIOD_S) return;
    const controlDt = this.policyClock;
    this.policyClock = 0;

    // The first call after a reset has no previous sample to difference
    // against, so it would invent a velocity out of nothing.
    if (!this.policyPrimed) {
      this.previousCom.set(simulation.centreOfMass);
      this.previousReference.set(this.reference);
      this.policyPrimed = true;
      return;
    }

    // Training fed the policy the *next* reference frame. Here the future is
    // not known, so it is extrapolated from the last step: the term the
    // policy actually uses is the reference's rate of change, and a
    // constant reference must read as standing still rather than as a
    // reference that has stopped moving.
    for (let i = 0; i < this.nextReference.length; i += 1) {
      const current = this.reference[i] ?? 0;
      this.nextReference[i] = current + (current - (this.previousReference[i] ?? current));
    }

    const values = this.observation.build({
      pelvisRotation: simulation.pelvisRotation,
      qpos: simulation.qpos,
      qvel: simulation.qvel,
      centreOfMass: simulation.centreOfMass,
      previousCentreOfMass: this.previousCom,
      controlDt,
      footPositions: simulation.footPositions,
      reference: this.reference,
      nextReference: this.nextReference,
      previousAction: this.retarget.residual,
      qposAdr: simulation.qposAdr,
      dofAdr: simulation.dofAdr,
    });

    this.retarget.observe(values);
    this.previousCom.set(simulation.centreOfMass);
    this.previousReference.set(this.reference);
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
      pelvisHeight: simulation.pelvisHeight,
      uprightness: simulation.uprightness,
      comOffset: simulation.centreOfMassOffset,
      drift: Math.hypot(simulation.qpos[0] ?? 0, simulation.qpos[1] ?? 0),
      drive: simulation.driveMode,
      support: { enabled: this.supportEnabled, ...this.supportEffort },
      policy: this.retargetStatus.policyAvailable && this.policyEnabled ? 'residual' : 'pd-only',
      policyMs: this.retargetStatus.policyMs,
      disturbance: this.disturbance.stats,
      performance: this.performance.state(),
      latency: this.latencyStats(),
    };
    for (const listener of this.listeners) listener(this.stats);

    // A small surface for the benchmark scripts and the end-to-end tests.
    // Measuring the robot from a screenshot was guesswork; this is the same
    // numbers the telemetry panel is built from, plus the one control the
    // ablation benchmarks need.
    const diagnostics = globalThis as {
      __marionette?: RuntimeStats & {
        setPolicyEnabled(enabled: boolean): void;
        setSupportEnabled(enabled: boolean): void;
        reset(): void;
      };
    };
    diagnostics.__marionette = Object.assign({}, this.stats, {
      setPolicyEnabled: (enabled: boolean) => this.setPolicyEnabled(enabled),
      setSupportEnabled: (enabled: boolean) => this.setSupportEnabled(enabled),
      reset: () => this.reset(),
    });

    this.accumulated.frames = 0;
    this.accumulated.steps = 0;
    this.accumulated.physicsMs = 0;
    this.accumulated.renderMs = 0;
    this.accumulated.since = performance.now();
  }
}
