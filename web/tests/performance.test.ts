import { describe, expect, it } from 'vitest';
import {
  DEFAULT_PERFORMANCE_OPTIONS,
  PerformanceMonitor,
} from '../src/performance.js';

/**
 * The fallback decision has to survive two opposite mistakes: moving a
 * capable device to the server because of one slow frame, and leaving a
 * struggling visitor on a pipeline their device cannot run.
 */

function run(
  monitor: PerformanceMonitor,
  frameMs: number | ((i: number) => number),
  frames: number,
  startAt = 0,
) {
  let now = startAt;
  let state = monitor.state();
  for (let i = 0; i < frames; i += 1) {
    const ms = typeof frameMs === 'function' ? frameMs(i) : frameMs;
    now += ms;
    state = monitor.record(ms, now);
  }
  return { state, now };
}

describe('PerformanceMonitor', () => {
  it('stays local on a device that holds its budget', () => {
    const monitor = new PerformanceMonitor();
    const { state } = run(monitor, 14, 2000);
    expect(state.mode).toBe('local');
    expect(state.droppedFrames).toBe(0);
  });

  it('ignores the warm-up, where every device is slow', () => {
    const monitor = new PerformanceMonitor();
    const { state } = run(monitor, 120, DEFAULT_PERFORMANCE_OPTIONS.warmupFrames);
    expect(state.mode).toBe('local');
  });

  it('does not switch on a single stalled frame', () => {
    const monitor = new PerformanceMonitor();
    run(monitor, 14, 400);
    const { state } = run(monitor, (i) => (i === 0 ? 900 : 14), 200, 10_000);
    expect(state.mode).toBe('local');
  });

  it('moves to fallback when a device is sustainedly over budget', () => {
    const monitor = new PerformanceMonitor();
    run(monitor, 14, 200);
    const { state } = run(monitor, 40, 400, 10_000);

    expect(state.mode).toBe('fallback');
    expect(state.reason).toMatch(/over budget/);
    expect(state.droppedFrames).toBeGreaterThan(0);
  });

  it('passes through degraded before giving up on the local pipeline', () => {
    const monitor = new PerformanceMonitor();
    run(monitor, 14, 200);

    // Enough bad frames for the window to notice, but under the three
    // seconds of sustained trouble that giving up on the local pipeline
    // requires.
    const { state } = run(monitor, 40, 90, 10_000);
    expect(state.mode).toBe('degraded');
  });

  it('comes back to local once the device catches up, but not instantly', () => {
    const monitor = new PerformanceMonitor();
    run(monitor, 14, 200);
    run(monitor, 40, 400, 10_000);

    const brief = run(monitor, 12, 100, 100_000);
    expect(brief.state.mode, 'switched back after barely a second').toBe('fallback');

    const sustained = run(monitor, 12, 1200, 200_000);
    expect(sustained.state.mode).toBe('local');
    expect(sustained.state.reason).toBe('frame times recovered');
  });

  it('can be forced, which is how the fault-injection tests reach it', () => {
    const monitor = new PerformanceMonitor();
    monitor.setMode('fallback', 'forced by test');
    expect(monitor.state().mode).toBe('fallback');
    expect(monitor.state().reason).toBe('forced by test');
  });
});
