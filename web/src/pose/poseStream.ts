import type { CameraStatus, PoseFrame, PoseListener, PoseSource, PoseSourceKind } from '../types.js';
import { CameraPoseSource } from './cameraSource.js';
import {
  constraintsFor,
  listCameras,
  preferredCamera,
  rememberCamera,
  rememberedCamera,
  type CameraDevice,
} from './cameras.js';
import { ClipPoseSource } from './clipSource.js';

export type StatusListener = (status: CameraStatus) => void;
export type SourceListener = (kind: PoseSourceKind) => void;

export type CameraListListener = (cameras: readonly CameraDevice[], activeId: string | null) => void;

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
  private readonly cameraListeners = new Set<CameraListListener>();

  private cameras: CameraDevice[] = [];
  private activeCameraId: string | null = null;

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

  /** Subscribe to the camera list. Fires immediately with what is known. */
  onCameras(listener: CameraListListener): () => void {
    this.cameraListeners.add(listener);
    listener(this.cameras, this.activeCameraId);
    return () => this.cameraListeners.delete(listener);
  }

  /**
   * Refresh the camera list.
   *
   * Device labels are empty until camera permission has been granted once,
   * so this is worth calling again after the first successful start.
   */
  async refreshCameras(): Promise<void> {
    this.cameras = await listCameras();
    this.publishCameras();
  }

  /** Switch to a specific camera, remembering it for next time. */
  async useCamera(deviceId: string): Promise<void> {
    rememberCamera(deviceId);
    await this.requestCamera(deviceId);
  }

  private publishCameras(): void {
    for (const listener of this.cameraListeners) listener(this.cameras, this.activeCameraId);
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
  async requestCamera(deviceId?: string): Promise<void> {
    if (!navigator.mediaDevices?.getUserMedia) {
      this.setStatus({ state: 'unavailable', reason: 'This browser does not expose a camera API.' });
      await this.startFallback();
      return;
    }

    this.setStatus({ state: 'requesting' });

    // Pick before asking: the remembered camera, else a built-in one, else
    // anything that is not a phone on the far side of the room.
    if (!deviceId && this.cameras.length === 0) {
      this.cameras = await listCameras();
    }
    const chosen =
      deviceId ??
      rememberedCamera(this.cameras)?.deviceId ??
      preferredCamera(this.cameras)?.deviceId ??
      null;

    let stream: MediaStream;
    try {
      stream = await navigator.mediaDevices.getUserMedia(constraintsFor(chosen));
    } catch (error) {
      // A remembered camera can be unplugged between sessions. Fall back to
      // whatever the system will give us rather than dead-ending.
      if (chosen && error instanceof DOMException && error.name === 'OverconstrainedError') {
        try {
          stream = await navigator.mediaDevices.getUserMedia(constraintsFor(null));
          await this.attach(stream, null);
          return;
        } catch {
          // Fall through to the shared error handling below.
        }
      }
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

    await this.attach(stream, chosen);
  }

  /** Bind a live stream to the preview and start reading poses from it. */
  private async attach(stream: MediaStream, requestedId: string | null): Promise<void> {
    const video = this.video;
    if (!video) {
      stream.getTracks().forEach((track) => track.stop());
      this.setStatus({ state: 'unavailable', reason: 'Preview surface is not ready yet.' });
      return;
    }

    // Release the previous camera before taking a new one, or macOS leaves
    // the old device's light on.
    this.closeStream();

    this.stream = stream;
    video.srcObject = stream;
    await video.play().catch(() => undefined);
    await this.swap(new CameraPoseSource({ video, stream }));

    // Now that permission has been granted, the labels are real.
    this.activeCameraId = stream.getVideoTracks()[0]?.getSettings().deviceId ?? requestedId;
    if (this.activeCameraId) rememberCamera(this.activeCameraId);
    await this.refreshCameras();

    this.setStatus({ state: 'live' });
  }

  /** Release the camera and fall back to the clip. */
  async releaseCamera(): Promise<void> {
    this.closeStream();
    this.activeCameraId = null;
    this.publishCameras();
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
    this.cameraListeners.clear();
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
