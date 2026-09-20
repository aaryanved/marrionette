import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { normalizeForLifting, LIFTED_JOINTS } from '../src/pose/lifting.js';
import type { Landmark } from '@marionette/retarget';

/**
 * Cross-language consistency check.
 *
 * The lifting model is trained on 2D inputs normalized in Python and fed 2D
 * inputs normalized in TypeScript. If the two drift apart the model keeps
 * running and produces plausible nonsense, so the fixtures pin them
 * together: `pose/export_lifting_fixtures.py` records what Python produces
 * for a projection, and this test feeds the browser's normalizer the same
 * landmarks in MediaPipe's own format.
 */

interface Fixture {
  aspect: number;
  fixtures: Array<{
    landmarks: Record<string, [number, number]>;
    expected: number[];
  }>;
}

const fixture = JSON.parse(
  readFileSync(new URL('./fixtures/lifting-normalization.json', import.meta.url), 'utf8'),
) as Fixture;

function toLandmarks(sparse: Record<string, [number, number]>): Landmark[] {
  const landmarks: Landmark[] = Array.from({ length: 33 }, () => ({
    x: 0,
    y: 0,
    z: 0,
    visibility: 1,
  }));
  for (const [index, [x, y]] of Object.entries(sparse)) {
    landmarks[Number(index)] = { x, y, z: 0, visibility: 1 };
  }
  return landmarks;
}

describe('normalizeForLifting', () => {
  it('matches the Python normalization the model was trained with', () => {
    const out = new Float32Array(LIFTED_JOINTS.length * 2);
    let worst = 0;

    for (const sample of fixture.fixtures) {
      expect(normalizeForLifting(toLandmarks(sample.landmarks), fixture.aspect, out)).toBe(true);
      for (let i = 0; i < out.length; i += 1) {
        worst = Math.max(worst, Math.abs(out[i]! - sample.expected[i]!));
      }
    }

    // Float32 output against float64 fixtures rounded to seven decimals.
    expect(worst, `worst component error ${worst.toExponential(2)}`).toBeLessThan(1e-5);
  });

  it('is invariant to where the person stands in frame', () => {
    const sample = fixture.fixtures[0]!;
    const base = toLandmarks(sample.landmarks);
    const shifted = base.map((l) => ({ ...l, x: l.x + 0.1, y: l.y - 0.05 }));

    const a = new Float32Array(LIFTED_JOINTS.length * 2);
    const b = new Float32Array(LIFTED_JOINTS.length * 2);
    normalizeForLifting(base, fixture.aspect, a);
    normalizeForLifting(shifted, fixture.aspect, b);

    for (let i = 0; i < a.length; i += 1) expect(b[i]!).toBeCloseTo(a[i]!, 4);
  });

  it('undoes the frame aspect ratio rather than inheriting it', () => {
    // The same person, same pixels, in a 16:9 frame and a 4:3 one. MediaPipe
    // normalizes x by width and y by height, so the raw landmarks differ;
    // the normalized input must not.
    const wide = 16 / 9;
    const narrow = 4 / 3;
    const sample = fixture.fixtures[0]!;
    const base = toLandmarks(sample.landmarks);
    const rescaled = base.map((l) => ({ ...l, x: (l.x - 0.5) * (wide / narrow) + 0.5 }));

    const a = new Float32Array(LIFTED_JOINTS.length * 2);
    const b = new Float32Array(LIFTED_JOINTS.length * 2);
    normalizeForLifting(base, wide, a);
    normalizeForLifting(rescaled, narrow, b);

    for (let i = 0; i < a.length; i += 1) expect(b[i]!).toBeCloseTo(a[i]!, 4);
  });

  it('refuses a pose with no measurable torso', () => {
    const flat = Array.from({ length: 33 }, () => ({ x: 0.5, y: 0.5, z: 0, visibility: 1 }));
    const out = new Float32Array(LIFTED_JOINTS.length * 2);
    expect(normalizeForLifting(flat, 1.5, out)).toBe(false);
  });

  it('refuses a truncated landmark array', () => {
    const out = new Float32Array(LIFTED_JOINTS.length * 2);
    expect(normalizeForLifting([], 1.5, out)).toBe(false);
  });
});
