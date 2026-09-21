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

type Tone = 'good' | 'warn' | 'bad' | undefined;

/**
 * The instrument panel.
 *
 * Grouped by pipeline stage rather than listed flat: sixteen numbers in one
 * column is a wall, the same sixteen under three headings is a readout. Every
 * value here is live and none of it is behind a developer flag — a demo that
 * hides its own numbers is asking to be taken on trust.
 */
export function Telemetry({ stream, source, sim, retarget }: Props) {
  const pose = usePoseStats(stream);

  return (
    <div className="telemetry">
      <Section title="Perception">
        <Row label="input" value={source === 'camera' ? 'camera' : 'sample clip'} />
        <Row
          label="tracking"
          value={pose.state}
          tone={pose.state === 'tracking' ? 'good' : pose.state === 'degraded' ? 'warn' : 'bad'}
        />
        <Row label="rate" value={`${pose.fps.toFixed(0)} fps`} />
        <Row
          label="3d pose"
          value={retarget ? (retarget.source === 'lifting' ? 'lifted' : 'mediapipe') : '—'}
          tone={retarget && retarget.source !== 'lifting' ? 'warn' : undefined}
        />
      </Section>

      <Section title="Control">
        <Row
          label="balance"
          value={sim ? (sim.policy === 'residual' ? 'PD + policy' : 'PD only') : '—'}
          tone={sim && sim.policy === 'pd-only' ? 'warn' : 'good'}
        />
        <Row
          label="rig assist"
          value={
            sim
              ? sim.support.enabled
                ? `${sim.support.forceN.toFixed(0)} N · ${sim.support.torqueNm.toFixed(0)} Nm`
                : 'off'
              : '—'
          }
          tone={sim && !sim.support.enabled ? 'warn' : sim && sim.support.forceN > 40 ? 'warn' : undefined}
        />
        <Row label="lean" value={sim ? `${sim.support.tiltDeg.toFixed(1)}°` : '—'} />
        <Row
          label="pushes"
          value={
            sim && sim.disturbance.total
              ? `${sim.disturbance.recovered}/${sim.disturbance.total} recovered`
              : 'none yet'
          }
          tone={
            sim?.disturbance.last ? (sim.disturbance.last.recovered ? 'good' : 'bad') : undefined
          }
        />
      </Section>

      <Section title="Simulation">
        <Row label="physics" value={sim ? `${sim.physicsHz.toFixed(0)} Hz` : '—'} />
        <Row label="render" value={sim ? `${sim.renderFps.toFixed(0)} fps` : '—'} />
        <Row
          label="latency"
          value={sim && sim.latency.samples ? `${sim.latency.p95.toFixed(0)} ms p95` : '—'}
          tone={sim && sim.latency.samples && sim.latency.p95 > 80 ? 'warn' : undefined}
        />
        <Row
          label="faults"
          value={sim ? String(sim.stabilityFaults) : '—'}
          tone={sim && sim.stabilityFaults > 0 ? 'bad' : undefined}
        />
      </Section>

      <Section title="Budget">
        <Row label="pose" value={`${pose.inferenceMs.toFixed(1)} ms`} />
        <Row label="lift" value={retarget ? `${retarget.liftMs.toFixed(1)} ms` : '—'} />
        <Row label="retarget" value={retarget ? `${retarget.solveMs.toFixed(2)} ms` : '—'} />
        <Row
          label="policy"
          value={
            sim?.policy === 'residual'
              ? `${(retarget?.policyMs ?? 0).toFixed(2)} ms`
              : 'not running'
          }
        />
        <Row label="step" value={sim ? `${sim.physicsMs.toFixed(2)} ms` : '—'} />
      </Section>
    </div>
  );
}

function Section({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <section className="telemetry__section">
      <h2 className="telemetry__heading">{title}</h2>
      <dl className="telemetry__rows">{children}</dl>
    </section>
  );
}

function Row({ label, value, tone }: { label: string; value: string; tone?: Tone }) {
  return (
    <div className="telemetry__row">
      <dt>{label}</dt>
      <dd data-tone={tone}>{value}</dd>
    </div>
  );
}
