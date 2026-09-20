import { assessTracking } from '@marionette/retarget';
import type { PoseListener, PoseSource } from '../types.js';
import { createPoseLandmarker, normalizeLandmarks } from './landmarker.js';

export interface CameraSourceOptions {
  video: HTMLVideoElement;
  stream: MediaStream;
}

/**
 * Pose stream from the live webcam.
 *
 * Runs one inference per presented video frame via requestVideoFrameCallback
 * where available, falling back to requestAnimationFrame. The MediaStream is
 * owned by the caller; stop() detaches from it but does not close it, since
 * the same stream backs the on-screen preview.
 */
export class CameraPoseSource implements PoseSource {
  readonly kind = 'camera' as const;

  private running = false;
  private frameHandle: number | null = null;
  private lastTimestamp = -1;

  constructor(private readonly options: CameraSourceOptions) {}

  async start(onFrame: PoseListener): Promise<void> {
    const landmarker = await createPoseLandmarker();
    const { video } = this.options;
    this.running = true;

    const step = () => {
      if (!this.running) return;

      if (video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA) {
        // MediaPipe requires strictly increasing timestamps in VIDEO mode.
        const timestamp = Math.max(performance.now(), this.lastTimestamp + 1);
        this.lastTimestamp = timestamp;

        const started = performance.now();
        const result = landmarker.detectForVideo(video, timestamp);
        const inferenceMs = performance.now() - started;

        const landmarks = result.landmarks[0] ? normalizeLandmarks(result.landmarks[0]) : [];
        const world = result.worldLandmarks[0]
          ? normalizeLandmarks(result.worldLandmarks[0])
          : null;

        onFrame({
          landmarks,
          worldLandmarks: world,
          timestampMs: timestamp,
          quality: assessTracking(landmarks),
          source: this.kind,
          inferenceMs,
          aspect: video.videoHeight > 0 ? video.videoWidth / video.videoHeight : 4 / 3,
        });
      }

      this.schedule(step);
    };

    this.schedule(step);
  }

  stop(): void {
    this.running = false;
    if (this.frameHandle !== null) {
      const { video } = this.options;
      if (typeof video.cancelVideoFrameCallback === 'function') {
        video.cancelVideoFrameCallback(this.frameHandle);
      } else {
        cancelAnimationFrame(this.frameHandle);
      }
      this.frameHandle = null;
    }
  }

  private schedule(step: () => void): void {
    const { video } = this.options;
    if (typeof video.requestVideoFrameCallback === 'function') {
      this.frameHandle = video.requestVideoFrameCallback(() => step());
    } else {
      this.frameHandle = requestAnimationFrame(() => step());
    }
  }
}
