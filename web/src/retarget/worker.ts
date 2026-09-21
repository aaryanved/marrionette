/// <reference lib="webworker" />

import {
  assessTracking,
  CHAIN_NAMES,
  DEFAULT_IK_OPTIONS,
  endEffectorTargets,
  getChain,
  limbDirectionsFromPose,
  OneEuroVectorFilter,
  ROBOT,
  solveAnalytical,
  solveChainIK,
  type ChainName,
  type Landmark,
} from '@marionette/retarget';
import { LiftingModel } from '../pose/lifting.js';
import { shouldFallBackToAnalytical, shouldHoldPose } from './degradation.js';
import {
  unpackLandmarks,
  type PoseModelSource,
  type RetargetRequest,
  type RetargetResponse,
} from './protocol.js';

/**
 * Retargeting worker.
 *
 * Lifting, retargeting and smoothing all run here so that none of it can
 * stall the render thread. The worker is stateful on purpose: the one-euro
 * filter and the last good pose are per-session, and shipping them back and
 * forth every frame would defeat the point.
 */

const scope = self as unknown as DedicatedWorkerGlobalScope;

const JOINT_COUNT = ROBOT.joints.length;

let lifting: LiftingModel | null = null;
let source: PoseModelSource = 'lifting';
let holdOnLowConfidence = true;
let useIk = true;

const chains = Object.fromEntries(CHAIN_NAMES.map((name) => [name, getChain(name)])) as Record<
  ChainName,
  ReturnType<typeof getChain>
>;

const filter = new OneEuroVectorFilter(JOINT_COUNT);
let ikFallbacks = 0;
const smoothed = new Array<number>(JOINT_COUNT).fill(0);
let lastGood: number[] | null = null;
let busy = false;

function post(message: RetargetResponse, transfer: Transferable[] = []): void {
  scope.postMessage(message, transfer);
}

async function init(): Promise<void> {
  try {
    lifting = await LiftingModel.load();
    post({ type: 'ready', lifting: true });
  } catch (error) {
    // Lifting is an improvement, not a prerequisite: MediaPipe's own world
    // landmarks can drive the robot, just less steadily. Say so rather than
    // failing the whole pipeline.
    lifting = null;
    source = 'mediapipe-world';
    post({
      type: 'ready',
      lifting: false,
      detail: error instanceof Error ? error.message : 'lifting model unavailable',
    });
  }
}

async function handleFrame(
  landmarksBuffer: Float32Array,
  worldBuffer: Float32Array | null,
  aspect: number,
  timestampMs: number,
): Promise<void> {
  const landmarks = unpackLandmarks(landmarksBuffer);
  const quality = assessTracking(landmarks);

  const liftStart = performance.now();
  let pose3d: Landmark[] | null = null;
  let used: PoseModelSource = source;

  if (source === 'lifting' && lifting) {
    pose3d = await lifting.lift(landmarks, aspect);
  }
  if (!pose3d && worldBuffer) {
    pose3d = unpackLandmarks(worldBuffer);
    used = 'mediapipe-world';
  }
  const liftMs = performance.now() - liftStart;

  const solveStart = performance.now();
  let held = false;

  // Tracking lost means the landmarks are noise, not a pose. Holding the
  // last good angles is the only honest thing to do: snapping to a garbage
  // retarget would look like the robot convulsing.
  if (pose3d === null || shouldHoldPose(quality, true, holdOnLowConfidence)) {
    held = true;
  } else {
    const analytical = solveAnalytical(limbDirectionsFromPose(pose3d));
    const angles = analytical.slice();

    if (useIk) {
      // IK correction, one limb at a time, seeded with the analytical pose.
      // A limb whose solver runs out of iterations keeps the analytical
      // angles for this frame rather than a half-converged pose; that is a
      // documented degraded path, not a silent one.
      const targets = endEffectorTargets(pose3d);
      for (const name of CHAIN_NAMES) {
        const chain = chains[name];
        const before = chain.jointIndices.map((index) => angles[index]!);
        const result = solveChainIK(chain, targets[name], angles, analytical);
        if (
          shouldFallBackToAnalytical(
            result.converged,
            result.iterations,
            DEFAULT_IK_OPTIONS.maxIterations,
          )
        ) {
          chain.jointIndices.forEach((index, i) => {
            angles[index] = before[i]!;
          });
          ikFallbacks += 1;
        }
      }
    }

    filter.filter(angles, timestampMs, smoothed);
    lastGood = smoothed.slice();
  }

  const result = lastGood ?? new Array<number>(JOINT_COUNT).fill(0);
  const solveMs = performance.now() - solveStart;

  const payload = new Float32Array(JOINT_COUNT);
  payload.set(result);
  post(
    {
      type: 'angles',
      angles: payload,
      timestampMs,
      liftMs,
      solveMs,
      held,
      source: used,
      ikFallbacks,
    },
    [payload.buffer],
  );
}

scope.onmessage = (event: MessageEvent<RetargetRequest>) => {
  const message = event.data;

  if (message.type === 'config') {
    source = message.source;
    holdOnLowConfidence = message.holdOnLowConfidence;
    useIk = message.useIk;
    return;
  }

  // Drop frames that arrive while the previous one is still in flight. The
  // robot should show the newest pose it can, not a queue of stale ones.
  if (busy) return;
  busy = true;
  handleFrame(message.landmarks, message.world, message.aspect, message.timestampMs)
    .catch((error: unknown) => {
      post({ type: 'error', message: error instanceof Error ? error.message : String(error) });
    })
    .finally(() => {
      busy = false;
    });
};

void init();
