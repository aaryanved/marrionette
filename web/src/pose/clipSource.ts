import { assessTracking, type Landmark } from '@marionette/retarget';
import type { PoseListener, PoseSource } from '../types.js';

export interface MotionClip {
  name: string;
  fps: number;
  frameCount: number;
  landmarkCount: number;
  /** Width / height of the virtual camera the clip was projected through. */
  aspect: number;
  synthetic: boolean;
  frames: Landmark[][];
}

const CLIP_URL = '/fallback/sample-motion.json';

let clipPromise: Promise<MotionClip> | null = null;

export function loadFallbackClip(): Promise<MotionClip> {
  if (!clipPromise) {
    clipPromise = fetch(CLIP_URL)
      .then((response) => {
        if (!response.ok) throw new Error(`fallback clip unavailable (${response.status})`);
        return response.json() as Promise<MotionClip>;
      })
      .catch((error) => {
        clipPromise = null;
        throw error;
      });
  }
  return clipPromise;
}

/**
 * Pose stream replayed from the bundled motion clip.
 *
 * This is the path taken when the camera is denied, missing, or still being
 * decided on. It emits exactly the same frame shape as the camera source, so
 * everything downstream is unaware of which one is running.
 */
export class ClipPoseSource implements PoseSource {
  readonly kind = 'clip' as const;

  private running = false;
  private rafHandle: number | null = null;
  private startedAt = 0;

  async start(onFrame: PoseListener): Promise<void> {
    const clip = await loadFallbackClip();
    this.running = true;
    this.startedAt = performance.now();

    const step = () => {
      if (!this.running) return;
      const now = performance.now();
      const elapsed = (now - this.startedAt) / 1000;
      const index = Math.floor(elapsed * clip.fps) % clip.frameCount;
      const landmarks = clip.frames[index] ?? [];

      onFrame({
        landmarks,
        worldLandmarks: null,
        timestampMs: now,
        quality: assessTracking(landmarks),
        source: this.kind,
        inferenceMs: 0,
        aspect: clip.aspect,
      });

      this.rafHandle = requestAnimationFrame(step);
    };

    this.rafHandle = requestAnimationFrame(step);
  }

  stop(): void {
    this.running = false;
    if (this.rafHandle !== null) {
      cancelAnimationFrame(this.rafHandle);
      this.rafHandle = null;
    }
  }
}
