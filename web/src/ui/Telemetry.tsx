import { usePoseStats } from '../hooks/usePoseStream.js';
import type { PoseStream } from '../pose/poseStream.js';
import type { PoseSourceKind } from '../types.js';

interface Props {
  stream: PoseStream;
  source: PoseSourceKind | null;
}

/** Live per-stage numbers, visible to everyone, not behind a dev flag. */
export function Telemetry({ stream, source }: Props) {
  const stats = usePoseStats(stream);

  return (
    <dl className="telemetry">
      <Row label="source" value={source === 'camera' ? 'camera' : 'clip'} />
      <Row label="pose" value={`${stats.fps.toFixed(0)} fps`} />
      <Row label="inference" value={`${stats.inferenceMs.toFixed(1)} ms`} />
      <Row
        label="tracking"
        value={stats.state}
        tone={stats.state === 'tracking' ? 'good' : stats.state === 'degraded' ? 'warn' : 'bad'}
      />
      <Row label="confidence" value={stats.confidence.toFixed(2)} />
    </dl>
  );
}

function Row({ label, value, tone }: { label: string; value: string; tone?: string }) {
  return (
    <div className="telemetry__row">
      <dt>{label}</dt>
      <dd data-tone={tone}>{value}</dd>
    </div>
  );
}
