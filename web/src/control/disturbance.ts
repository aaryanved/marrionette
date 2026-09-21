import type { RobotSimulation } from '../physics/simulation.js';

/**
 * The Push control, and the bookkeeping that turns it into a measurement.
 *
 * Every push is recorded with what was applied and what happened, so the
 * live recovery rate on the page is counted from the same trials a visitor
 * can see rather than quoted from the offline sweep. The two should agree;
 * where they do not, that is worth knowing.
 */

/** How long a push is applied, matching the training environment. */
export const PUSH_DURATION_S = 0.15;

/** A push is judged recovered if the robot is still standing this long after. */
export const RECOVERY_WINDOW_S = 3.0;

const RECOVERED_HEIGHT = 0.6;
const RECOVERED_UPRIGHT = 0.7;

export interface PushRequest {
  /** Direction in the world's horizontal plane, degrees; 0 pushes forward. */
  directionDeg: number;
  magnitudeN: number;
}

export interface PushOutcome extends PushRequest {
  recovered: boolean;
  /** Lowest the pelvis got during the recovery window, in metres. */
  minHeight: number;
  at: number;
}

export interface DisturbanceStats {
  total: number;
  recovered: number;
  /** Recovery rate, or null before the first push has been judged. */
  rate: number | null;
  last: PushOutcome | null;
  pending: boolean;
}

export class DisturbanceLog {
  private readonly outcomes: PushOutcome[] = [];
  private pending: (PushRequest & { until: number; minHeight: number }) | null = null;

  /** Apply a push and start watching for the outcome. */
  push(simulation: RobotSimulation, request: PushRequest): void {
    const radians = (request.directionDeg * Math.PI) / 180;
    simulation.applyPush({
      force: [
        Math.cos(radians) * request.magnitudeN,
        Math.sin(radians) * request.magnitudeN,
        0,
      ],
      durationSeconds: PUSH_DURATION_S,
    });
    this.pending = {
      ...request,
      until: simulation.time + PUSH_DURATION_S + RECOVERY_WINDOW_S,
      minHeight: simulation.pelvisHeight,
    };
  }

  /** Call once per frame; resolves a pending push when its window closes. */
  observe(simulation: RobotSimulation): void {
    const pending = this.pending;
    if (!pending) return;

    pending.minHeight = Math.min(pending.minHeight, simulation.pelvisHeight);

    const standing =
      simulation.pelvisHeight >= RECOVERED_HEIGHT &&
      simulation.uprightness >= RECOVERED_UPRIGHT;

    // A robot on the floor is not going to get back up on its own, so the
    // outcome is settled early rather than waiting out the window.
    const fellOver = simulation.pelvisHeight < 0.4;

    if (simulation.time >= pending.until || fellOver) {
      this.outcomes.push({
        directionDeg: pending.directionDeg,
        magnitudeN: pending.magnitudeN,
        recovered: standing && !fellOver,
        minHeight: pending.minHeight,
        at: Date.now(),
      });
      this.pending = null;
    }
  }

  /** Discard a push in flight, after a reset. */
  cancel(): void {
    this.pending = null;
  }

  get stats(): DisturbanceStats {
    const recovered = this.outcomes.filter((outcome) => outcome.recovered).length;
    return {
      total: this.outcomes.length,
      recovered,
      rate: this.outcomes.length ? recovered / this.outcomes.length : null,
      last: this.outcomes[this.outcomes.length - 1] ?? null,
      pending: this.pending !== null,
    };
  }

  /** Every outcome so far, oldest first. */
  get history(): readonly PushOutcome[] {
    return this.outcomes;
  }
}
