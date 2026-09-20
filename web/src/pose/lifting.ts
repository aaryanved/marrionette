// The `/wasm` entry drops the WebGL and WebGPU backends, and the
// `onnxruntime-web-use-extern-wasm` resolve condition in vite.config.ts picks
// the build that loads its .wasm as a separate file instead of embedding it
// as base64. Together they take this dependency from 28 MB to 14 MB.
import * as ort from 'onnxruntime-web/wasm';
// The runtime's own loader is handed explicit asset URLs, so the bundler
// emits both files and they are served from this origin in dev and in
// production alike.
import ortWasmUrl from '../vendor/onnx/ort-wasm-simd-threaded.wasm?url';
import ortLoaderUrl from '../vendor/onnx/ort-wasm-simd-threaded.mjs?url';
import { LANDMARK, type Landmark } from '@marionette/retarget';

/**
 * 2D-to-3D pose lifting, in the browser.
 *
 * MediaPipe gives normalized image-space landmarks and its own world
 * landmarks; the world ones are noisy enough that retargeting from them
 * produces a visibly unsteady robot. This model takes the 2D landmarks and
 * predicts a metric 3D pose for the seventeen joints the retargeting engine
 * actually reads.
 *
 * Input normalization has to match `pose/lifting_data.py` exactly: centre on
 * the hip midpoint, divide by the projected torso length. Output is in
 * metres, root-relative, in a camera frame with x right, y down and z away
 * from the camera — the same convention as MediaPipe's world landmarks, so
 * both can feed the retargeter through the same path.
 */

const MODEL_URL = '/models/lifting.onnx';

/** Joint order the model was trained with; mirrors `pose/joints.py`. */
export const LIFTED_JOINTS = [
  'nose',
  'leftShoulder',
  'rightShoulder',
  'leftElbow',
  'rightElbow',
  'leftWrist',
  'rightWrist',
  'leftHip',
  'rightHip',
  'leftKnee',
  'rightKnee',
  'leftAnkle',
  'rightAnkle',
  'leftHeel',
  'rightHeel',
  'leftFootIndex',
  'rightFootIndex',
] as const;

export type LiftedJoint = (typeof LIFTED_JOINTS)[number];

/** Index of each lifted joint in MediaPipe's 33-landmark output. */
const MEDIAPIPE_INDEX: Record<LiftedJoint, number> = {
  nose: LANDMARK.nose,
  leftShoulder: LANDMARK.leftShoulder,
  rightShoulder: LANDMARK.rightShoulder,
  leftElbow: LANDMARK.leftElbow,
  rightElbow: LANDMARK.rightElbow,
  leftWrist: LANDMARK.leftWrist,
  rightWrist: LANDMARK.rightWrist,
  leftHip: LANDMARK.leftHip,
  rightHip: LANDMARK.rightHip,
  leftKnee: LANDMARK.leftKnee,
  rightKnee: LANDMARK.rightKnee,
  leftAnkle: LANDMARK.leftAnkle,
  rightAnkle: LANDMARK.rightAnkle,
  leftHeel: LANDMARK.leftHeel,
  rightHeel: LANDMARK.rightHeel,
  leftFootIndex: LANDMARK.leftFootIndex,
  rightFootIndex: LANDMARK.rightFootIndex,
};

const JOINT_COUNT = LIFTED_JOINTS.length;
const LEFT_HIP = LIFTED_JOINTS.indexOf('leftHip');
const RIGHT_HIP = LIFTED_JOINTS.indexOf('rightHip');
const LEFT_SHOULDER = LIFTED_JOINTS.indexOf('leftShoulder');
const RIGHT_SHOULDER = LIFTED_JOINTS.indexOf('rightShoulder');

/**
 * Landmark x and y are normalized against frame width and height
 * separately, so the aspect ratio has to be undone before anything measures
 * a distance in the image — otherwise the torso scale, and with it the whole
 * input, changes with the camera's aspect ratio.
 */
export function normalizeForLifting(
  landmarks: readonly Landmark[],
  aspect: number,
  out: Float32Array,
): boolean {
  if (landmarks.length < 33) return false;

  for (let i = 0; i < JOINT_COUNT; i += 1) {
    const landmark = landmarks[MEDIAPIPE_INDEX[LIFTED_JOINTS[i]!]!];
    if (!landmark) return false;
    out[i * 2] = landmark.x * aspect;
    out[i * 2 + 1] = landmark.y;
  }

  const hipX = (out[LEFT_HIP * 2]! + out[RIGHT_HIP * 2]!) / 2;
  const hipY = (out[LEFT_HIP * 2 + 1]! + out[RIGHT_HIP * 2 + 1]!) / 2;
  const shoulderX = (out[LEFT_SHOULDER * 2]! + out[RIGHT_SHOULDER * 2]!) / 2;
  const shoulderY = (out[LEFT_SHOULDER * 2 + 1]! + out[RIGHT_SHOULDER * 2 + 1]!) / 2;

  const torso = Math.hypot(shoulderX - hipX, shoulderY - hipY);
  if (!(torso > 1e-6)) return false;

  for (let i = 0; i < JOINT_COUNT; i += 1) {
    out[i * 2] = (out[i * 2]! - hipX) / torso;
    out[i * 2 + 1] = (out[i * 2 + 1]! - hipY) / torso;
  }
  return true;
}

export class LiftingModel {
  private constructor(
    private readonly session: ort.InferenceSession,
    private readonly input: Float32Array,
    private readonly tensor: ort.Tensor,
  ) {}

  static async load(): Promise<LiftingModel> {
    // Single-threaded: the threaded build needs cross-origin isolation
    // headers we deliberately do not set.
    ort.env.wasm.wasmPaths = { wasm: ortWasmUrl, mjs: ortLoaderUrl };
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.proxy = false;

    const session = await ort.InferenceSession.create(MODEL_URL, {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
    });

    const input = new Float32Array(JOINT_COUNT * 2);
    return new LiftingModel(session, input, new ort.Tensor('float32', input, [1, JOINT_COUNT * 2]));
  }

  /**
   * Lift 2D landmarks into a 3D pose.
   *
   * @returns a 33-length landmark array with the lifted joints filled in at
   * their MediaPipe indices, so it drops into the retargeting engine
   * unchanged, or null if the input was unusable.
   */
  async lift(
    landmarks: readonly Landmark[],
    aspect: number,
  ): Promise<Landmark[] | null> {
    if (!normalizeForLifting(landmarks, aspect, this.input)) return null;

    const outputs = await this.session.run({ keypoints2d: this.tensor });
    const pose = outputs.pose3d?.data as Float32Array | undefined;
    if (!pose) return null;

    const result: Landmark[] = Array.from({ length: 33 }, () => ({
      x: 0,
      y: 0,
      z: 0,
      visibility: 0,
    }));

    for (let i = 0; i < JOINT_COUNT; i += 1) {
      const name = LIFTED_JOINTS[i]!;
      const source = landmarks[MEDIAPIPE_INDEX[name]!];
      result[MEDIAPIPE_INDEX[name]!] = {
        x: pose[i * 3]!,
        y: pose[i * 3 + 1]!,
        z: pose[i * 3 + 2]!,
        // Carry the detector's own confidence through: the lifting model has
        // no opinion about whether a joint was actually seen.
        visibility: source?.visibility ?? 0,
      };
    }

    return result;
  }

  async dispose(): Promise<void> {
    await this.session.release();
  }
}
