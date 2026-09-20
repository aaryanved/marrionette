/**
 * Messages between the main thread and the retargeting worker.
 *
 * Landmark data crosses as a transferable Float32Array rather than an object
 * array: at 30 frames a second, structured-cloning 33 objects per frame is
 * avoidable garbage, and the worker needs the numbers, not the shapes.
 */

import { LANDMARK_COUNT } from '@marionette/retarget';

/** x, y, z, visibility per landmark. */
export const LANDMARK_STRIDE = 4;
export const LANDMARK_BUFFER_LENGTH = LANDMARK_COUNT * LANDMARK_STRIDE;

export type PoseModelSource = 'lifting' | 'mediapipe-world';

export interface RetargetFrameMessage {
  type: 'frame';
  landmarks: Float32Array;
  /** MediaPipe world landmarks, when the detector produced them. */
  world: Float32Array | null;
  aspect: number;
  timestampMs: number;
}

export interface RetargetConfigMessage {
  type: 'config';
  /** Which 3D pose the retargeter should solve from. */
  source: PoseModelSource;
  /** Hold the last good pose instead of following a low-confidence frame. */
  holdOnLowConfidence: boolean;
  /** Run the IK correction pass. Off is the analytical-only ablation. */
  useIk: boolean;
}

export type RetargetRequest = RetargetFrameMessage | RetargetConfigMessage;

export interface RetargetReadyMessage {
  type: 'ready';
  /** False when the lifting model could not be loaded; see `detail`. */
  lifting: boolean;
  detail?: string;
}

export interface RetargetResultMessage {
  type: 'angles';
  /** Joint angles in the robot's actuator order. */
  angles: Float32Array;
  timestampMs: number;
  /** Milliseconds spent in the lifting model. */
  liftMs: number;
  /** Milliseconds spent in retargeting and smoothing. */
  solveMs: number;
  /** True when this frame reused the last good pose. */
  held: boolean;
  source: PoseModelSource;
  /** Cumulative count of limbs that fell back to the analytical pose. */
  ikFallbacks: number;
}

export interface RetargetErrorMessage {
  type: 'error';
  message: string;
}

export type RetargetResponse =
  | RetargetReadyMessage
  | RetargetResultMessage
  | RetargetErrorMessage;

export function packLandmarks(
  landmarks: readonly { x: number; y: number; z: number; visibility: number }[],
  out: Float32Array,
): Float32Array {
  for (let i = 0; i < LANDMARK_COUNT; i += 1) {
    const landmark = landmarks[i];
    const base = i * LANDMARK_STRIDE;
    out[base] = landmark?.x ?? 0;
    out[base + 1] = landmark?.y ?? 0;
    out[base + 2] = landmark?.z ?? 0;
    out[base + 3] = landmark?.visibility ?? 0;
  }
  return out;
}

export function unpackLandmarks(
  buffer: Float32Array,
): { x: number; y: number; z: number; visibility: number }[] {
  const landmarks = new Array(LANDMARK_COUNT);
  for (let i = 0; i < LANDMARK_COUNT; i += 1) {
    const base = i * LANDMARK_STRIDE;
    landmarks[i] = {
      x: buffer[base] ?? 0,
      y: buffer[base + 1] ?? 0,
      z: buffer[base + 2] ?? 0,
      visibility: buffer[base + 3] ?? 0,
    };
  }
  return landmarks;
}
