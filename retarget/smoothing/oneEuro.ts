/**
 * One-euro filter.
 *
 * Pose estimates jitter at rest and lag when smoothed with a fixed low-pass.
 * The one-euro filter adapts its cutoff to the observed speed of the signal:
 * heavy smoothing when the value is nearly still, almost none when it is
 * moving fast. That is exactly the trade-off retargeted joint angles need —
 * a still person should produce a still robot, and a fast gesture should not
 * arrive late.
 *
 * Casiez, Roussel and Vogel, "1€ Filter: A Simple Speed-based Low-pass Filter
 * for Noisy Input in Interactive Systems", CHI 2012.
 */

export interface OneEuroConfig {
  /** Minimum cutoff frequency in Hz. Lower means steadier when still. */
  minCutoff: number;
  /** Speed coefficient. Higher means less lag when moving fast. */
  beta: number;
  /** Cutoff for the derivative estimate, in Hz. */
  derivativeCutoff: number;
}

/**
 * Defaults tuned for joint angles in radians.
 *
 * `minCutoff` at 1 Hz is what a still person gets: roughly 160 ms of
 * averaging, enough to kill landmark jitter. `beta` at 1.0 lifts the cutoff
 * to about 3 Hz at 2 rad/s, which is ~50 ms of lag on a brisk gesture — under
 * the frame budget and well under what a viewer notices.
 */
export const DEFAULT_ONE_EURO: OneEuroConfig = {
  minCutoff: 1.0,
  beta: 1.0,
  derivativeCutoff: 1.0,
};

function alpha(cutoff: number, dt: number): number {
  const tau = 1 / (2 * Math.PI * cutoff);
  return 1 / (1 + tau / dt);
}

class LowPass {
  private value = 0;
  private initialized = false;

  filter(x: number, a: number): number {
    if (!this.initialized) {
      this.value = x;
      this.initialized = true;
      return x;
    }
    this.value = a * x + (1 - a) * this.value;
    return this.value;
  }

  get current(): number {
    return this.value;
  }

  get ready(): boolean {
    return this.initialized;
  }

  reset(): void {
    this.initialized = false;
    this.value = 0;
  }
}

/** One-euro filter over a single scalar. */
export class OneEuroFilter {
  private readonly value = new LowPass();
  private readonly derivative = new LowPass();
  private lastTimestamp: number | null = null;

  constructor(private config: OneEuroConfig = DEFAULT_ONE_EURO) {}

  /**
   * @param x sample value
   * @param timestampMs sample time in milliseconds
   */
  filter(x: number, timestampMs: number): number {
    if (!Number.isFinite(x)) return this.value.ready ? this.value.current : 0;

    let dt = 1 / 60;
    if (this.lastTimestamp !== null) {
      const delta = (timestampMs - this.lastTimestamp) / 1000;
      // Guard against duplicate timestamps and long stalls; either would
      // otherwise make the adaptive cutoff meaningless.
      if (delta > 1e-4 && delta < 1) dt = delta;
    }
    this.lastTimestamp = timestampMs;

    const previous = this.value.ready ? this.value.current : x;
    const rawDerivative = (x - previous) / dt;
    const speed = Math.abs(
      this.derivative.filter(rawDerivative, alpha(this.config.derivativeCutoff, dt)),
    );

    const cutoff = this.config.minCutoff + this.config.beta * speed;
    return this.value.filter(x, alpha(cutoff, dt));
  }

  reset(): void {
    this.value.reset();
    this.derivative.reset();
    this.lastTimestamp = null;
  }
}

/** One-euro filter over a fixed-length vector, one filter per component. */
export class OneEuroVectorFilter {
  private readonly filters: OneEuroFilter[];

  constructor(size: number, config: OneEuroConfig = DEFAULT_ONE_EURO) {
    this.filters = Array.from({ length: size }, () => new OneEuroFilter(config));
  }

  filter(values: readonly number[], timestampMs: number, out?: number[]): number[] {
    const result = out ?? new Array<number>(this.filters.length);
    for (let i = 0; i < this.filters.length; i += 1) {
      result[i] = this.filters[i]!.filter(values[i] ?? 0, timestampMs);
    }
    return result;
  }

  reset(): void {
    for (const filter of this.filters) filter.reset();
  }
}
