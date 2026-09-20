import { describe, expect, it } from 'vitest';
import { fitLetterbox } from '../src/pose/overlay.js';

describe('fitLetterbox', () => {
  it('fills a canvas that matches the source aspect exactly', () => {
    const box = fitLetterbox(640, 480, 4 / 3);
    expect(box).toEqual({ offsetX: 0, offsetY: 0, width: 640, height: 480 });
  });

  it('pillarboxes a wide canvas', () => {
    const box = fitLetterbox(1000, 500, 1);
    expect(box.width).toBe(500);
    expect(box.height).toBe(500);
    expect(box.offsetX).toBe(250);
    expect(box.offsetY).toBe(0);
  });

  it('letterboxes a tall canvas', () => {
    const box = fitLetterbox(400, 800, 16 / 9);
    expect(box.width).toBe(400);
    expect(box.height).toBeCloseTo(225, 5);
    expect(box.offsetY).toBeCloseTo(287.5, 5);
  });

  it('never distorts the source', () => {
    for (const [w, h, aspect] of [
      [1280, 720, 4 / 3],
      [300, 900, 16 / 9],
      [512, 512, 1.9],
    ] as const) {
      const box = fitLetterbox(w, h, aspect);
      expect(box.width / box.height).toBeCloseTo(aspect, 6);
      expect(box.width).toBeLessThanOrEqual(w + 1e-9);
      expect(box.height).toBeLessThanOrEqual(h + 1e-9);
    }
  });
});
