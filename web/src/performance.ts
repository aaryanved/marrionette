/**
 * Device performance monitoring and the fallback decision.
 *
 * The client-side pipeline is the default because it is the one that keeps
 * camera data on the device. It is not the one every device can run. This
 * watches the frame budget and decides, out loud, when a visitor should be
 * moved to the server-side physics worker.
 *
 * Two properties matter more than the exact threshold. It must not flap: a
 * single slow frame during a garbage collection is not a slow device. And it
 * must never happen silently — the fallback sends pose-derived data over the
 * network, which is the one thing the rest of this project is built to
 * avoid, so a visitor is told.
 */

export type PerformanceMode = 'local' | 'degraded' | 'fallback';

export interface PerformanceOptions {
  /**
   * Frame budget in milliseconds.
   *
   * Not 16.7. A page holding a steady 60 fps produces deltas that sit right
   * on 16.7 with jitter either side, so a budget set at the nominal frame
   * time marks about half of a perfectly healthy device's frames as missed.
   * 20 ms is "worse than 50 fps", which is the point at which a visitor can
   * actually see the difference.
   */
  budgetMs: number;
  /**
   * Fraction of frames over budget that counts as a struggling device.
   * A third is a lot: at that point the visitor is seeing 40 fps or worse.
   */
  overBudgetShare: number;
  /** Seconds of sustained trouble before switching. */
  sustainedSeconds: number;
  /** Seconds of comfortable frames before switching back. */
  recoverySeconds: number;
  /** Frames to ignore at startup, while shaders and WASM warm up. */
  warmupFrames: number;
}

export const DEFAULT_PERFORMANCE_OPTIONS: PerformanceOptions = {
  budgetMs: 20,
  overBudgetShare: 0.34,
  sustainedSeconds: 3,
  recoverySeconds: 10,
  warmupFrames: 120,
};

export interface PerformanceState {
  mode: PerformanceMode;
  /** Share of recent frames that missed the budget. */
  overBudgetShare: number;
  /** Frames dropped relative to the budget, cumulative. */
  droppedFrames: number;
  /** Why the mode last changed, for the telemetry panel. */
  reason: string | null;
}

const WINDOW_FRAMES = 120;

export class PerformanceMonitor {
  private readonly frameTimes: number[] = [];
  private frames = 0;
  private dropped = 0;
  private troubleSince: number | null = null;
  private comfortSince: number | null = null;
  private mode: PerformanceMode = 'local';
  private reason: string | null = null;

  constructor(private readonly options: PerformanceOptions = DEFAULT_PERFORMANCE_OPTIONS) {}

  /** Record one rendered frame and return the current state. */
  record(frameMs: number, now = performance.now()): PerformanceState {
    this.frames += 1;
    this.frameTimes.push(frameMs);
    if (this.frameTimes.length > WINDOW_FRAMES) this.frameTimes.shift();

    if (frameMs > this.options.budgetMs) {
      this.dropped += Math.floor(frameMs / this.options.budgetMs) - 1;
    }

    // Startup is always slow: shaders compile, WASM instantiates, the model
    // downloads. Judging a device on that would move everyone to fallback.
    if (this.frames <= this.options.warmupFrames) {
      return this.state();
    }

    const share = this.overBudgetShare();
    const struggling = share >= this.options.overBudgetShare;

    if (struggling) {
      this.comfortSince = null;
      this.troubleSince ??= now;
      const seconds = (now - this.troubleSince) / 1000;
      if (this.mode === 'local' && seconds >= 1) {
        this.setMode('degraded', `${Math.round(share * 100)}% of frames over budget`);
      }
      if (this.mode !== 'fallback' && seconds >= this.options.sustainedSeconds) {
        this.setMode(
          'fallback',
          `${Math.round(share * 100)}% of frames over budget for ${Math.round(seconds)}s`,
        );
      }
    } else {
      this.troubleSince = null;
      this.comfortSince ??= now;
      const seconds = (now - this.comfortSince) / 1000;
      if (this.mode !== 'local' && seconds >= this.options.recoverySeconds) {
        this.setMode('local', 'frame times recovered');
      }
    }

    return this.state();
  }

  /** Force a mode, for the fault-injection tests and for a manual override. */
  setMode(mode: PerformanceMode, reason: string): void {
    if (mode === this.mode) return;
    this.mode = mode;
    this.reason = reason;
  }

  reset(): void {
    this.frameTimes.length = 0;
    this.frames = 0;
    this.dropped = 0;
    this.troubleSince = null;
    this.comfortSince = null;
  }

  state(): PerformanceState {
    return {
      mode: this.mode,
      overBudgetShare: this.overBudgetShare(),
      droppedFrames: this.dropped,
      reason: this.reason,
    };
  }

  private overBudgetShare(): number {
    if (this.frameTimes.length === 0) return 0;
    let over = 0;
    for (const time of this.frameTimes) {
      if (time > this.options.budgetMs) over += 1;
    }
    return over / this.frameTimes.length;
  }
}
