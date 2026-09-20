import { describe, expect, it } from 'vitest';
import { OneEuroFilter, OneEuroVectorFilter } from '../src/index.js';

/** Deterministic noise, so a flaky test cannot hide behind a random seed. */
function noise(i: number): number {
  const x = Math.sin(i * 12.9898) * 43758.5453;
  return (x - Math.floor(x)) * 2 - 1;
}

describe('OneEuroFilter', () => {
  it('passes the first sample through untouched', () => {
    const filter = new OneEuroFilter();
    expect(filter.filter(0.42, 0)).toBe(0.42);
  });

  it('suppresses jitter on a stationary signal', () => {
    const filter = new OneEuroFilter();
    const amplitude = 0.05;
    let inputEnergy = 0;
    let outputEnergy = 0;

    for (let i = 0; i < 400; i += 1) {
      const sample = 1 + noise(i) * amplitude;
      const filtered = filter.filter(sample, i * (1000 / 60));
      if (i > 100) {
        inputEnergy += (sample - 1) ** 2;
        outputEnergy += (filtered - 1) ** 2;
      }
    }

    // A still hand should give a still robot: at least a tenfold reduction.
    expect(outputEnergy).toBeLessThan(inputEnergy / 10);
  });

  it('keeps up with a fast ramp', () => {
    const filter = new OneEuroFilter();
    let filtered = 0;
    let value = 0;

    // 2 rad/s for one second at 60 Hz.
    for (let i = 0; i < 60; i += 1) {
      value = (i / 60) * 2;
      filtered = filter.filter(value, i * (1000 / 60));
    }

    // Lag is what the beta term buys down; a tenth of a radian at 2 rad/s is
    // 50 ms of delay, which is inside the frame budget.
    expect(Math.abs(filtered - value)).toBeLessThan(0.1);
  });

  it('smooths more when still than when moving', () => {
    const still = new OneEuroFilter();
    const moving = new OneEuroFilter();
    let stillDeviation = 0;
    let movingDeviation = 0;

    for (let i = 0; i < 300; i += 1) {
      const t = i * (1000 / 60);
      const jitter = noise(i) * 0.05;
      const stillOut = still.filter(1 + jitter, t);
      const ramp = (i / 60) * 3;
      const movingOut = moving.filter(ramp + jitter, t);
      if (i > 120) {
        stillDeviation += Math.abs(stillOut - 1);
        movingDeviation += Math.abs(movingOut - ((i / 60) * 3));
      }
    }

    expect(stillDeviation).toBeLessThan(movingDeviation);
  });

  it('survives duplicate and stalled timestamps', () => {
    const filter = new OneEuroFilter();
    filter.filter(1, 1000);
    expect(Number.isFinite(filter.filter(1.1, 1000))).toBe(true);
    expect(Number.isFinite(filter.filter(1.2, 60_000))).toBe(true);
  });

  it('ignores a non-finite sample rather than poisoning its state', () => {
    const filter = new OneEuroFilter();
    filter.filter(1, 0);
    expect(filter.filter(Number.NaN, 16)).toBe(1);
    expect(filter.filter(1, 32)).toBeCloseTo(1, 6);
  });

  it('starts clean after reset', () => {
    const filter = new OneEuroFilter();
    for (let i = 0; i < 50; i += 1) filter.filter(5, i * 16);
    filter.reset();
    expect(filter.filter(-3, 1000)).toBe(-3);
  });
});

describe('OneEuroVectorFilter', () => {
  it('filters each component independently', () => {
    const filter = new OneEuroVectorFilter(3);
    expect(filter.filter([1, 2, 3], 0)).toEqual([1, 2, 3]);

    let out = [0, 0, 0];
    for (let i = 1; i < 60; i += 1) out = filter.filter([1, 2, 3], i * 16);
    expect(out[0]).toBeCloseTo(1, 4);
    expect(out[1]).toBeCloseTo(2, 4);
    expect(out[2]).toBeCloseTo(3, 4);
  });

  it('writes into a provided buffer to avoid per-frame allocation', () => {
    const filter = new OneEuroVectorFilter(2);
    const buffer = [0, 0];
    const result = filter.filter([4, 5], 0, buffer);
    expect(result).toBe(buffer);
    expect(buffer).toEqual([4, 5]);
  });
});
