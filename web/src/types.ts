import type { Landmark, TrackingQuality } from '@marionette/retarget';

/** Where the current pose stream is coming from. */
export type PoseSourceKind = 'camera' | 'clip';

export interface PoseFrame {
  /** Normalized image-space landmarks, as MediaPipe emits them. */
  landmarks: readonly Landmark[];
  /** World-space landmarks in metres, origin at the hips, when available. */
  worldLandmarks: readonly Landmark[] | null;
  /** performance.now() timestamp of the video frame this pose came from. */
  timestampMs: number;
  quality: TrackingQuality;
  source: PoseSourceKind;
  /** Wall-clock milliseconds spent inside pose inference for this frame. */
  inferenceMs: number;
  /**
   * Width / height of the frame these landmarks were normalized against.
   * Landmark x and y are both in [0, 1], so anything that draws them in a
   * geometrically honest way has to undo that anisotropy.
   */
  aspect: number;
}

export type PoseListener = (frame: PoseFrame) => void;

export interface PoseSource {
  readonly kind: PoseSourceKind;
  start(onFrame: PoseListener): Promise<void>;
  stop(): void;
}

export type CameraStatus =
  | { state: 'idle' }
  | { state: 'requesting' }
  | { state: 'live' }
  | { state: 'denied'; reason: string }
  | { state: 'unavailable'; reason: string };
