import type { CameraStatus, PoseFrame, PoseListener, PoseSource, PoseSourceKind } from '../types.js';
import { CameraPoseSource } from './cameraSource.js';
import { ClipPoseSource } from './clipSource.js';

export type StatusListener = (status: CameraStatus) => void;
export type SourceListener = (kind: PoseSourceKind) => void;

const CAMERA_CONSTRAINTS: MediaStreamConstraints = {
  video: { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30 } },
  audio: false,
};

/**
 * Owns the active pose source and the camera permission lifecycle.
 *
 * The clip source starts immediately so the page is never dead: the demo is
 * already running by the time a visitor decides about the camera, and a
 * denied or unavailable camera simply leaves it running.
 */
export class PoseStream {
  private source: PoseSource | null = null;
  private video: HTMLVideoElement | null = null;
  private stream: MediaStream | null = null;
  private status: CameraStatus = { state: 'idle' };
  private lastFrame: PoseFrame | null = null;

  private readonly frameListeners = new Set<PoseListener>();
  private readonly statusListeners = new Set<StatusListener>();
  private readonly sourceListeners = new Set<SourceListener>();

  attachVideo(video: HTMLVideoElement): void {
    this.video = video;
  }

  onFrame(listener: PoseListener): () => void {
    this.frameListeners.add(listener);
    if (this.lastFrame) listener(this.lastFrame);
    return () => this.frameListeners.delete(listener);
  }

  onStatus(listener: StatusListener): () => void {
    this.statusListeners.add(listener);
    listener(this.status);
    return () => this.statusListeners.delete(listener);
  }

  onSourceChange(listener: SourceListener): () => void {
    this.sourceListeners.add(listener);
    if (this.source) listener(this.source.kind);
    return () => this.sourceListeners.delete(listener);
  }

  get sourceKind(): PoseSourceKind | null {
    return this.source?.kind ?? null;
  }

  /** Start the bundled clip. Safe to call repeatedly. */
  async startFallback(): Promise<void> {
    if (this.source?.kind === 'clip') return;
    await this.swap(new ClipPoseSource());
  }

  /**
   * Ask for the camera. On denial or failure the clip keeps playing and the
   * status carries the reason, so the UI can explain without dead-ending.
   */
  async requestCamera(): Promise<void> {
    if (!navigator.mediaDevices?.getUserMedia) {
      this.setStatus({ state: 'unavailable', reason: 'This browser does not expose a camera API.' });
      await this.startFallback();
      return;
    }

    this.setStatus({ state: 'requesting' });
    let stream: MediaStream;
    try {
      stream = await navigator.mediaDevices.getUserMedia(CAMERA_CONSTRAINTS);
    } catch (error) {
      const name = error instanceof DOMException ? error.name : '';
      if (name === 'NotAllowedError' || name === 'SecurityError') {
        this.setStatus({ state: 'denied', reason: 'Camera access was declined.' });
      } else if (name === 'NotFoundError' || name === 'OverconstrainedError') {
        this.setStatus({ state: 'unavailable', reason: 'No camera was found on this device.' });
      } else {
        const message = error instanceof Error ? error.message : 'Camera could not be opened.';
        this.setStatus({ state: 'unavailable', reason: message });
      }
      await this.startFallback();
      return;
    }

    const video = this.video;
    if (!video) {
      stream.getTracks().forEach((track) => track.stop());
      this.setStatus({ state: 'unavailable', reason: 'Preview surface is not ready yet.' });
      return;
    }

    this.stream = stream;
    video.srcObject = stream;
    await video.play().catch(() => undefined);
    await this.swap(new CameraPoseSource({ video, stream }));
    this.setStatus({ state: 'live' });
  }

  /** Release the camera and fall back to the clip. */
  async releaseCamera(): Promise<void> {
    this.closeStream();
    this.setStatus({ state: 'idle' });
    await this.swap(new ClipPoseSource());
  }

  dispose(): void {
    this.source?.stop();
    this.source = null;
    this.closeStream();
    this.frameListeners.clear();
    this.statusListeners.clear();
    this.sourceListeners.clear();
  }

  private closeStream(): void {
    if (this.stream) {
      this.stream.getTracks().forEach((track) => track.stop());
      this.stream = null;
    }
    if (this.video) this.video.srcObject = null;
  }

  private async swap(next: PoseSource): Promise<void> {
    this.source?.stop();
    this.source = next;
    await next.start((frame) => {
      this.lastFrame = frame;
      for (const listener of this.frameListeners) listener(frame);
    });
    for (const listener of this.sourceListeners) listener(next.kind);
  }

  private setStatus(status: CameraStatus): void {
    this.status = status;
    for (const listener of this.statusListeners) listener(status);
  }
}
