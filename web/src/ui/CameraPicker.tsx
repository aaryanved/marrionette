import { useEffect, useState } from 'react';
import type { CameraDevice } from '../pose/cameras.js';
import type { PoseStream } from '../pose/poseStream.js';
import type { CameraStatus } from '../types.js';

interface Props {
  stream: PoseStream;
  status: CameraStatus;
}

/**
 * The camera control: start, stop, and which lens.
 *
 * The picker exists because `getUserMedia` takes whatever the system calls
 * the default, and on a Mac that is very often an iPhone over Continuity
 * Camera rather than the lens above the screen.
 */
export function CameraPicker({ stream, status }: Props) {
  const [cameras, setCameras] = useState<readonly CameraDevice[]>([]);
  const [activeId, setActiveId] = useState<string | null>(null);

  useEffect(() => {
    const off = stream.onCameras((list, active) => {
      setCameras(list);
      setActiveId(active);
    });
    void stream.refreshCameras();

    // A camera can arrive or leave mid-session — a phone unlocking, a webcam
    // unplugged — and the list should follow.
    const onChange = () => void stream.refreshCameras();
    navigator.mediaDevices?.addEventListener?.('devicechange', onChange);
    return () => {
      off();
      navigator.mediaDevices?.removeEventListener?.('devicechange', onChange);
    };
  }, [stream]);

  const live = status.state === 'live';
  const busy = status.state === 'requesting';
  const problem = status.state === 'denied' || status.state === 'unavailable' ? status.reason : null;

  return (
    <div className="camera-picker">
      <div className="camera-picker__actions">
        {live ? (
          <button type="button" className="button button--quiet" onClick={() => void stream.releaseCamera()}>
            Stop camera
          </button>
        ) : (
          <button
            type="button"
            className="button"
            onClick={() => void stream.requestCamera()}
            disabled={busy}
          >
            {busy ? 'Waiting…' : problem ? 'Try again' : 'Use my camera'}
          </button>
        )}

        {cameras.length > 1 ? (
          <select
            className="camera-picker__select"
            value={activeId ?? ''}
            onChange={(event) => void stream.useCamera(event.target.value)}
            aria-label="Which camera to use"
          >
            {activeId === null ? <option value="">Choose a camera</option> : null}
            {cameras.map((camera) => (
              <option key={camera.deviceId} value={camera.deviceId}>
                {camera.label}
                {camera.continuity ? ' · phone' : camera.builtIn ? ' · built-in' : ''}
              </option>
            ))}
          </select>
        ) : null}
      </div>

      <p className="camera-picker__note">
        {problem ?? 'Video and pose stay in this tab. Nothing is uploaded.'}
      </p>
    </div>
  );
}
