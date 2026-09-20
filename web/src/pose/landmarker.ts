import { FilesetResolver, PoseLandmarker } from '@mediapipe/tasks-vision';
import type { Landmark } from '@marionette/retarget';

/**
 * MediaPipe Pose Landmarker, served entirely from this origin.
 *
 * Both the WASM runtime (vendored at build time from node_modules) and the
 * model file live under /mediapipe and /models. Nothing is fetched from a
 * third-party CDN, and no frame ever leaves the page: inference runs against
 * the <video> element in this tab.
 */

const WASM_ROOT = '/mediapipe';
const MODEL_PATH = '/models/pose_landmarker_lite.task';

let pending: Promise<PoseLandmarker> | null = null;

export function createPoseLandmarker(): Promise<PoseLandmarker> {
  if (!pending) {
    pending = (async () => {
      const fileset = await FilesetResolver.forVisionTasks(WASM_ROOT);
      return PoseLandmarker.createFromOptions(fileset, {
        baseOptions: {
          modelAssetPath: MODEL_PATH,
          delegate: 'GPU',
        },
        runningMode: 'VIDEO',
        numPoses: 1,
        minPoseDetectionConfidence: 0.5,
        minPosePresenceConfidence: 0.5,
        minTrackingConfidence: 0.5,
        outputSegmentationMasks: false,
      });
    })().catch((error) => {
      // Let the next caller retry rather than caching a rejected promise.
      pending = null;
      throw error;
    });
  }
  return pending;
}

/** MediaPipe omits `visibility` on some builds; normalize to our shape. */
export function normalizeLandmarks(
  raw: ReadonlyArray<{ x: number; y: number; z: number; visibility?: number }>,
): Landmark[] {
  return raw.map((p) => ({
    x: p.x,
    y: p.y,
    z: p.z,
    visibility: typeof p.visibility === 'number' ? p.visibility : 1,
  }));
}
