import type { CameraStatus } from '../types.js';

interface Props {
  status: CameraStatus;
  onRequest: () => void;
  onRelease: () => void;
}

/**
 * The single camera control. The privacy design is stated here, once.
 */
export function CameraGate({ status, onRequest, onRelease }: Props) {
  if (status.state === 'live') {
    return (
      <div className="gate">
        <button type="button" className="button button--quiet" onClick={onRelease}>
          Stop camera
        </button>
      </div>
    );
  }

  const busy = status.state === 'requesting';
  const problem =
    status.state === 'denied' || status.state === 'unavailable' ? status.reason : null;

  return (
    <div className="gate">
      <button type="button" className="button" onClick={onRequest} disabled={busy}>
        {busy ? 'Waiting for camera…' : problem ? 'Try camera again' : 'Use my camera'}
      </button>
      <p className="gate__note">
        {problem ?? 'Video and pose data stay in this tab. Nothing is uploaded.'}
      </p>
    </div>
  );
}
