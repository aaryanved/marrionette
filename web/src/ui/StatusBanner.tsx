import type { RuntimeStats } from '../runtime.js';

interface Props {
  sim: RuntimeStats | null;
}

/**
 * Says out loud when the robot is being helped, or has stopped coping.
 *
 * The support rig is the one thing on this page that could be mistaken for
 * the robot being better than it is, so it gets a line of its own whenever
 * it is doing real work — and so does its absence.
 */
export function StatusBanner({ sim }: Props) {
  if (!sim) return null;

  if (!sim.support.enabled) {
    return (
      <p className="banner banner--warn">
        Support rig off — this is what unassisted balance looks like.
      </p>
    );
  }

  if (sim.pelvisHeight < 0.6) {
    return <p className="banner banner--warn">Down. Reset to stand it back up.</p>;
  }

  if (sim.support.forceN > 20) {
    return (
      <p className="banner">
        Rig catching — {sim.support.forceN.toFixed(0)} N, {(
          (sim.support.forceN / (51.4 * 9.81)) * 100
        ).toFixed(0)}% of body weight.
      </p>
    );
  }

  return null;
}
