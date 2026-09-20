import { DRIVING_LANDMARKS, LANDMARK_COUNT, type Pose } from './skeleton.js';

/**
 * Tracking confidence gate.
 *
 * MediaPipe keeps emitting landmarks when a person is occluded, walks out of
 * frame or the room goes dark; the coordinates just become garbage with low
 * visibility scores. Feeding those into the retargeter produces a violent
 * snap, so the pipeline classifies every frame and the control layer holds
 * the last stable pose whenever tracking is not `tracking`.
 */
export type TrackingState = 'tracking' | 'degraded' | 'lost';

export interface TrackingQuality {
  state: TrackingState;
  /** Mean visibility over the landmarks that actually drive the robot. */
  confidence: number;
  /** Count of driving landmarks below the per-landmark visibility floor. */
  weakLandmarks: number;
}

export interface TrackingThresholds {
  /** Per-landmark visibility below this counts the landmark as weak. */
  landmarkFloor: number;
  /** Mean confidence at or above this is full tracking. */
  trackingFloor: number;
  /** Mean confidence below this is treated as lost. */
  lostCeiling: number;
  /** Weak driving landmarks at or above this force at least `degraded`. */
  maxWeakLandmarks: number;
}

export const DEFAULT_TRACKING_THRESHOLDS: TrackingThresholds = {
  landmarkFloor: 0.5,
  trackingFloor: 0.7,
  lostCeiling: 0.4,
  maxWeakLandmarks: 4,
};

export function assessTracking(
  pose: Pose | null | undefined,
  thresholds: TrackingThresholds = DEFAULT_TRACKING_THRESHOLDS,
): TrackingQuality {
  if (!pose || pose.length < LANDMARK_COUNT) {
    return { state: 'lost', confidence: 0, weakLandmarks: DRIVING_LANDMARKS.length };
  }

  let sum = 0;
  let weak = 0;
  for (const index of DRIVING_LANDMARKS) {
    const visibility = pose[index]?.visibility ?? 0;
    sum += visibility;
    if (visibility < thresholds.landmarkFloor) weak += 1;
  }
  const confidence = sum / DRIVING_LANDMARKS.length;

  let state: TrackingState;
  if (confidence < thresholds.lostCeiling) {
    state = 'lost';
  } else if (confidence < thresholds.trackingFloor || weak >= thresholds.maxWeakLandmarks) {
    state = 'degraded';
  } else {
    state = 'tracking';
  }

  return { state, confidence, weakLandmarks: weak };
}
