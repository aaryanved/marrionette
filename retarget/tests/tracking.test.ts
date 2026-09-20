import { describe, expect, it } from 'vitest';
import {
  assessTracking,
  DRIVING_LANDMARKS,
  LANDMARK,
  LANDMARK_COUNT,
  type Landmark,
} from '../src/index.js';

function pose(visibility: number, overrides: Record<number, number> = {}): Landmark[] {
  return Array.from({ length: LANDMARK_COUNT }, (_, i) => ({
    x: 0,
    y: 0,
    z: 0,
    visibility: overrides[i] ?? visibility,
  }));
}

describe('assessTracking', () => {
  it('reports lost when there is no pose at all', () => {
    const quality = assessTracking(null);
    expect(quality.state).toBe('lost');
    expect(quality.confidence).toBe(0);
  });

  it('reports lost for a truncated landmark array', () => {
    expect(assessTracking(pose(0.9).slice(0, 10)).state).toBe('lost');
  });

  it('reports tracking for a fully visible person', () => {
    const quality = assessTracking(pose(0.95));
    expect(quality.state).toBe('tracking');
    expect(quality.confidence).toBeCloseTo(0.95, 5);
    expect(quality.weakLandmarks).toBe(0);
  });

  it('ignores face landmarks when scoring confidence', () => {
    const quality = assessTracking(pose(0.95, { [LANDMARK.nose]: 0, [LANDMARK.leftEye]: 0 }));
    expect(quality.state).toBe('tracking');
    expect(quality.confidence).toBeCloseTo(0.95, 5);
  });

  it('degrades when a limb is occluded but the body is still visible', () => {
    const occluded: Record<number, number> = {
      [LANDMARK.leftWrist]: 0.1,
      [LANDMARK.leftElbow]: 0.15,
      [LANDMARK.rightWrist]: 0.2,
      [LANDMARK.rightElbow]: 0.2,
    };
    const quality = assessTracking(pose(0.95, occluded));
    expect(quality.state).toBe('degraded');
    expect(quality.weakLandmarks).toBe(4);
  });

  it('reports lost when the person leaves the frame', () => {
    expect(assessTracking(pose(0.2)).state).toBe('lost');
  });

  it('counts every driving landmark and nothing else', () => {
    const quality = assessTracking(pose(0.0, Object.fromEntries(DRIVING_LANDMARKS.map((i) => [i, 1]))));
    expect(quality.confidence).toBe(1);
    expect(quality.state).toBe('tracking');
  });
});
