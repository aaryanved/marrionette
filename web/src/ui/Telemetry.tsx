import { usePoseStats } from '../hooks/usePoseStream.js';
import type { PoseStream } from '../pose/poseStream.js';
import type { RetargetStatus } from '../retarget/client.js';
import type { RuntimeStats } from '../runtime.js';
import type { PoseSourceKind } from '../types.js';

interface Props {
  stream: PoseStream;
  source: PoseSourceKind | null;
  sim: RuntimeStats | null;
  retarget: RetargetStatus | null;
}

const MODE_LABEL: Record<string, string> = {
  local: 'on device',
  degraded: 'on device, slow',
  fallback: 'server physics',
};

/** Live per-stage numbers, visible to everyone, not behind a dev flag. */
export function Telemetry({ stream, source, sim, retarget }: Props) {
  const pose = usePoseStats(stream);

  return (
    <dl className="telemetry">
      <Row
        label="mode"
        value={sim ? (MODE_LABEL[sim.performance.mode] ?? sim.performance.mode) : 'on device'}
        tone={sim && sim.performance.mode !== 'local' ? 'warn' : undefined}
      />
      <Row label="source" value={source === 'camera' ? 'camera' : 'clip'} />
      <Row label="pose" value={`${pose.fps.toFixed(0)} fps`} />
      <Row label="inference" value={`${pose.inferenceMs.toFixed(1)} ms`} />
      <Row
        label="tracking"
        value={pose.state}
        tone={pose.state === 'tracking' ? 'good' : pose.state === 'degraded' ? 'warn' : 'bad'}
      />
      <Row label="lift" value={retarget ? `${retarget.liftMs.toFixed(1)} ms` : '—'} />
      <Row label="retarget" value={retarget ? `${retarget.solveMs.toFixed(2)} ms` : '—'} />
      <Row
        label="3d pose"
        value={retarget ? (retarget.source === 'lifting' ? 'lifted' : 'mediapipe') : '—'}
        tone={retarget && retarget.source !== 'lifting' ? 'warn' : undefined}
      />
      <Row
        label="balance"
        value={sim ? (sim.policy === 'residual' ? 'residual' : 'pd only') : '—'}
        tone={sim && sim.policy === 'pd-only' ? 'warn' : undefined}
      />
      <Row label="policy" value={sim && sim.policyMs ? `${sim.policyMs.toFixed(2)} ms` : '—'} />
      <Row
        label="recovered"
        value={
          sim && sim.disturbance.total
            ? `${sim.disturbance.recovered}/${sim.disturbance.total}`
            : '—'
        }
        tone={
          sim && sim.disturbance.last
            ? sim.disturbance.last.recovered
              ? 'good'
              : 'bad'
            : undefined
        }
      />
      <Row
        label="latency"
        value={sim && sim.latency.samples ? `${sim.latency.p95.toFixed(0)} ms p95` : '—'}
        tone={sim && sim.latency.samples && sim.latency.p95 > 80 ? 'warn' : undefined}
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
      <Row
        label="dropped"
        value={sim ? String(sim.performance.droppedFrames) : '—'}
        tone={sim && sim.performance.droppedFrames > 30 ? 'warn' : undefined}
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
