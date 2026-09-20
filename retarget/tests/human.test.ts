import { describe, expect, it } from 'vitest';
import {
  LANDMARK,
  LANDMARK_COUNT,
  forwardLimbDirections,
  humanFrames,
  jointIndex,
  limbDirectionsFromPose,
  measureHuman,
  solveAnalytical,
  type Landmark,
} from '../src/index.js';

/**
 * These tests build people out of known 3D points, in MediaPipe's world
 * convention (x right, y down, z towards the camera), and check that the
 * retargeted robot pose is the one a person standing like that should give.
 */

function makePose(points: Record<number, [number, number, number]>): Landmark[] {
  return Array.from({ length: LANDMARK_COUNT }, (_, i) => {
    const p = points[i] ?? [0, 0, 0];
    return { x: p[0], y: p[1], z: p[2], visibility: 1 };
  });
}

/** A person standing upright facing the camera, arms down, feet forward. */
function standing(): Record<number, [number, number, number]> {
  return {
    [LANDMARK.leftHip]: [0.09, 0, 0],
    [LANDMARK.rightHip]: [-0.09, 0, 0],
    [LANDMARK.leftShoulder]: [0.19, -0.52, 0],
    [LANDMARK.rightShoulder]: [-0.19, -0.52, 0],
    [LANDMARK.leftElbow]: [0.19, -0.22, 0],
    [LANDMARK.rightElbow]: [-0.19, -0.22, 0],
    [LANDMARK.leftWrist]: [0.19, 0.04, 0],
    [LANDMARK.rightWrist]: [-0.19, 0.04, 0],
    [LANDMARK.leftKnee]: [0.09, 0.42, 0],
    [LANDMARK.rightKnee]: [-0.09, 0.42, 0],
    [LANDMARK.leftAnkle]: [0.09, 0.83, 0],
    [LANDMARK.rightAnkle]: [-0.09, 0.83, 0],
    [LANDMARK.leftHeel]: [0.09, 0.86, -0.04],
    [LANDMARK.rightHeel]: [-0.09, 0.86, -0.04],
    [LANDMARK.leftFootIndex]: [0.09, 0.86, 0.14],
    [LANDMARK.rightFootIndex]: [-0.09, 0.86, 0.14],
  };
}

describe('human frames', () => {
  it('puts up along the spine and left towards the left hip', () => {
    const frames = humanFrames(makePose(standing()));
    // Robot axes: x forward, y left, z up.
    expect(frames.pelvis.z[2]).toBeCloseTo(1, 6);
    expect(frames.pelvis.y[1]).toBeCloseTo(1, 6);
    expect(frames.pelvis.x[0]).toBeCloseTo(1, 6);
  });

  it('follows the person when they turn on the spot', () => {
    // Rotate the whole body 45 degrees about the vertical axis.
    const angle = Math.PI / 4;
    const turned = Object.fromEntries(
      Object.entries(standing()).map(([key, [x, y, z]]) => [
        key,
        [x * Math.cos(angle) - z * Math.sin(angle), y, x * Math.sin(angle) + z * Math.cos(angle)],
      ]),
    ) as Record<number, [number, number, number]>;

    const upright = limbDirectionsFromPose(makePose(standing()));
    const rotated = limbDirectionsFromPose(makePose(turned));

    // Body-local directions are unchanged by a whole-body rotation.
    for (let i = 0; i < 3; i += 1) {
      expect(rotated.leftThigh[i]!).toBeCloseTo(upright.leftThigh[i]!, 6);
      expect(rotated.leftUpperArm[i]!).toBeCloseTo(upright.leftUpperArm[i]!, 6);
    }
  });
});

describe('retargeting a standing person', () => {
  it('produces a robot standing straight', () => {
    const angles = solveAnalytical(limbDirectionsFromPose(makePose(standing())));

    for (const joint of [
      'left_hip_pitch', 'left_knee', 'right_hip_pitch', 'right_knee',
      'left_hip_roll', 'right_hip_roll', 'torso',
    ]) {
      expect(Math.abs(angles[jointIndex(joint)]!), joint).toBeLessThan(0.02);
    }

    // Arms hanging straight down means no elbow flexion.
    expect(Math.abs(angles[jointIndex('left_elbow')]!)).toBeLessThan(0.02);
    expect(Math.abs(angles[jointIndex('right_elbow')]!)).toBeLessThan(0.02);
  });

  it('bends the robot knee when the person bends theirs', () => {
    const points = standing();
    // Move the left ankle forward and up: a raised, flexed knee.
    points[LANDMARK.leftAnkle] = [0.09, 0.55, 0.3];
    points[LANDMARK.leftHeel] = [0.09, 0.58, 0.26];
    points[LANDMARK.leftFootIndex] = [0.09, 0.58, 0.44];

    const angles = solveAnalytical(limbDirectionsFromPose(makePose(points)));
    expect(angles[jointIndex('left_knee')]!).toBeGreaterThan(0.5);
    expect(angles[jointIndex('right_knee')]!).toBeCloseTo(0, 2);
  });

  it('raises the robot arm when the person raises theirs', () => {
    const points = standing();
    // Left arm straight out to the person's left, horizontal.
    points[LANDMARK.leftElbow] = [0.49, -0.52, 0];
    points[LANDMARK.leftWrist] = [0.75, -0.52, 0];

    const directions = limbDirectionsFromPose(makePose(points));
    const angles = solveAnalytical(directions);

    // The solved pose must point the upper arm where the person's points.
    const produced = forwardLimbDirections(angles);
    for (let i = 0; i < 3; i += 1) {
      expect(produced.leftUpperArm[i]!).toBeCloseTo(directions.leftUpperArm[i]!, 3);
    }
    // Abduction shows up as shoulder roll, which is what H1 has for it.
    expect(angles[jointIndex('left_shoulder_roll')]!).toBeGreaterThan(1.2);
  });
});

describe('measureHuman', () => {
  it('reports segment lengths and the robot-to-human ratio', () => {
    const scale = measureHuman(makePose(standing()));
    expect(scale.thigh).toBeCloseTo(0.42, 3);
    expect(scale.shank).toBeCloseTo(0.41, 3);
    expect(scale.upperArm).toBeCloseTo(0.3, 3);
    expect(scale.shoulderWidth).toBeCloseTo(0.38, 3);

    // H1's thigh is 0.40 m, so a 0.42 m human thigh scales down slightly.
    expect(scale.ratio.thigh).toBeCloseTo(0.4 / 0.42, 4);
  });

  it('does not divide by zero on an empty pose', () => {
    const scale = measureHuman(makePose({}));
    expect(Object.values(scale.ratio).every(Number.isFinite)).toBe(true);
  });
});
