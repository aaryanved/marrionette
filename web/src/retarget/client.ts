import { LANDMARK_COUNT } from '@marionette/retarget';
import type { PoseStream } from '../pose/poseStream.js';
import {
  LANDMARK_BUFFER_LENGTH,
  packLandmarks,
  type PoseModelSource,
  type RetargetResponse,
} from './protocol.js';

/**
 * Main-thread side of the retargeting worker.
 *
 * Holds the most recent joint angles for the render loop to read. Nothing
 * here is per-frame React state: at camera frame rate that would re-render
 * the whole tree thirty times a second for numbers only the simulation
 * needs.
 */

export interface RetargetStatus {
  /** Whether the lifting model loaded, or MediaPipe world landmarks are in use. */
  source: PoseModelSource;
  liftingAvailable: boolean;
  policyAvailable: boolean;
  /** Milliseconds per policy inference. */
  policyMs: number;
  liftMs: number;
  solveMs: number;
  /** Frames where the last good pose was held because tracking was lost. */
  heldFrames: number;
  /** Limb solves that hit the iteration cap and fell back to analytical. */
  ikFallbacks: number;
  /** Retargeted frames per second. */
  fps: number;
  error: string | null;
}

export type StatusListener = (status: RetargetStatus) => void;

const STATUS_INTERVAL_MS = 400;

export class RetargetClient {
  private readonly worker: Worker;
  private readonly angles: Float32Array;
  private unsubscribe: (() => void) | null = null;
  private readonly listeners = new Set<StatusListener>();

  /** Reused scratch buffers, copied into per-message transferables. */
  private readonly landmarkScratch = new Float32Array(LANDMARK_BUFFER_LENGTH);
  private readonly worldScratch = new Float32Array(LANDMARK_BUFFER_LENGTH);

  private lastFrameTimestamp = 0;
  private accumulated = { frames: 0, lift: 0, solve: 0, since: performance.now() };
  private status: RetargetStatus = {
    source: 'lifting',
    liftingAvailable: false,
    policyAvailable: false,
    policyMs: 0,
    liftMs: 0,
    solveMs: 0,
    heldFrames: 0,
    ikFallbacks: 0,
    fps: 0,
    error: null,
  };

  /** Latest policy residual, in [-1, 1] per joint. Zero until it loads. */
  readonly residual: Float32Array;

  private policyInFlight = false;

  constructor(jointCount: number) {
    this.angles = new Float32Array(jointCount);
    this.residual = new Float32Array(jointCount);
    this.worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
    this.worker.onmessage = (event: MessageEvent<RetargetResponse>) => this.receive(event.data);
    this.worker.onerror = (event) => {
      this.status = { ...this.status, error: event.message };
      this.publish();
    };
  }

  /** Latest joint angles, in the robot's actuator order. */
  get jointAngles(): Float32Array {
    return this.angles;
  }

  /**
   * performance.now() of the video frame behind the current joint angles.
   *
   * The runtime subtracts this from the time it draws, which is the honest
   * definition of camera-to-render latency for everything this code can
   * see. What it cannot see is the camera's own pipeline — exposure,
   * encode, the browser's buffering — so the real figure for a person
   * watching themselves is larger by whatever that costs.
   */
  get frameTimestamp(): number {
    return this.lastFrameTimestamp;
  }

  onStatus(listener: StatusListener): () => void {
    this.listeners.add(listener);
    listener(this.status);
    return () => this.listeners.delete(listener);
  }

  /**
   * Start downloading the worker's models.
   *
   * Called once the robot is on screen, so the 19 MB of lifting model and
   * inference runtime do not compete with the physics engine for a
   * visitor's bandwidth while they are waiting for something to appear.
   */
  loadModels(): void {
    this.worker.postMessage({ type: 'load' });
  }

  /** Feed the worker from a pose stream. */
  attach(stream: PoseStream): void {
    this.unsubscribe?.();
    this.unsubscribe = stream.onFrame((frame) => {
      if (frame.landmarks.length < LANDMARK_COUNT) return;

      const landmarks = new Float32Array(LANDMARK_BUFFER_LENGTH);
      landmarks.set(packLandmarks(frame.landmarks, this.landmarkScratch));

      let world: Float32Array | null = null;
      if (frame.worldLandmarks && frame.worldLandmarks.length >= LANDMARK_COUNT) {
        world = new Float32Array(LANDMARK_BUFFER_LENGTH);
        world.set(packLandmarks(frame.worldLandmarks, this.worldScratch));
      }

      const transfer: Transferable[] = [landmarks.buffer];
      if (world) transfer.push(world.buffer);

      this.worker.postMessage(
        {
          type: 'frame',
          landmarks,
          world,
          aspect: frame.aspect,
          timestampMs: frame.timestampMs,
        },
        transfer,
      );
    });
  }

  /**
   * Ask the policy for a residual, if the last request has finished.
   * Dropping a request is right: a queue of stale observations would make
   * the lag worse, not better.
   */
  observe(observation: Float32Array): void {
    if (this.policyInFlight || !this.status.policyAvailable) return;
    this.policyInFlight = true;
    const payload = new Float32Array(observation);
    this.worker.postMessage({ type: 'observe', observation: payload }, [payload.buffer]);
  }

  /** Forget the last residual, after a reset. */
  clearResidual(): void {
    this.residual.fill(0);
  }

  /** Reconfigure the worker. Used by the benchmark ablations. */
  configure(options: { source?: PoseModelSource; useIk?: boolean }): void {
    this.worker.postMessage({
      type: 'config',
      source: options.source ?? this.status.source,
      holdOnLowConfidence: true,
      useIk: options.useIk ?? true,
    });
  }

  dispose(): void {
    this.unsubscribe?.();
    this.unsubscribe = null;
    this.worker.terminate();
    this.listeners.clear();
  }

  private receive(message: RetargetResponse): void {
    if (message.type === 'ready') {
      this.status = {
        ...this.status,
        liftingAvailable: message.lifting,
        policyAvailable: message.policy,
        source: message.lifting ? 'lifting' : 'mediapipe-world',
        error: message.detail ?? null,
      };
      this.publish();
      return;
    }

    if (message.type === 'residual') {
      this.residual.set(message.residual);
      this.status = { ...this.status, policyMs: message.policyMs };
      this.policyInFlight = false;
      return;
    }

    if (message.type === 'error') {
      this.status = { ...this.status, error: message.message };
      this.publish();
      return;
    }

    this.angles.set(message.angles);
    this.lastFrameTimestamp = message.timestampMs;
    this.accumulated.frames += 1;
    this.accumulated.lift += message.liftMs;
    this.accumulated.solve += message.solveMs;
    if (message.held) this.status.heldFrames += 1;
    this.status.ikFallbacks = message.ikFallbacks;
    this.status.source = message.source;

    const elapsed = performance.now() - this.accumulated.since;
    if (elapsed >= STATUS_INTERVAL_MS) {
      const frames = Math.max(1, this.accumulated.frames);
      this.status = {
        ...this.status,
        fps: (this.accumulated.frames * 1000) / elapsed,
        liftMs: this.accumulated.lift / frames,
        solveMs: this.accumulated.solve / frames,
      };
      this.accumulated = { frames: 0, lift: 0, solve: 0, since: performance.now() };
      this.publish();
    }
  }

  private publish(): void {
    for (const listener of this.listeners) listener(this.status);
  }
}
