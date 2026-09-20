import { usePoseStats } from '../hooks/usePoseStream.js';
import type { PoseStream } from '../pose/poseStream.js';
import type { RuntimeStats } from '../runtime.js';
import type { PoseSourceKind } from '../types.js';

interface Props {
  stream: PoseStream;
  source: PoseSourceKind | null;
  sim: RuntimeStats | null;
}

/** Live per-stage numbers, visible to everyone, not behind a dev flag. */
export function Telemetry({ stream, source, sim }: Props) {
  const pose = usePoseStats(stream);

  return (
    <dl className="telemetry">
      <Row label="source" value={source === 'camera' ? 'camera' : 'clip'} />
      <Row label="pose" value={`${pose.fps.toFixed(0)} fps`} />
      <Row label="inference" value={`${pose.inferenceMs.toFixed(1)} ms`} />
      <Row
        label="tracking"
        value={pose.state}
        tone={pose.state === 'tracking' ? 'good' : pose.state === 'degraded' ? 'warn' : 'bad'}
      />
      <Row label="render" value={sim ? `${sim.renderFps.toFixed(0)} fps` : '—'} />
      <Row label="physics" value={sim ? `${sim.physicsHz.toFixed(0)} Hz` : '—'} />
      <Row
        label="step cost"
        value={sim ? `${sim.physicsMs.toFixed(2)} ms` : '—'}
      />
      <Row
        label="faults"
        value={sim ? String(sim.stabilityFaults) : '—'}
        tone={sim && sim.stabilityFaults > 0 ? 'warn' : undefined}
      />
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
