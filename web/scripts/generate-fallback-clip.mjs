/**
 * Generate the fallback motion clip used when the camera is unavailable.
 *
 * The clip is produced by forward kinematics over a scaled human skeleton:
 * joint angle curves drive a 3D stick figure, which is then projected into
 * the same normalized image space MediaPipe emits, so every consumer
 * downstream sees exactly the shape of data it sees from a live camera.
 *
 * This is a synthetic clip, not a recording of a person. That is deliberate:
 * it ships with the repository, has no likeness or consent problem, and its
 * joint trajectories are known exactly, which makes it useful as a fixture
 * for retargeting tests as well as for the no-camera demo path.
 *
 * Usage: node scripts/generate-fallback-clip.mjs
 */
import { mkdir, writeFile } from 'node:fs/promises';

const FPS = 30;
const DURATION_S = 8;
const FRAME_COUNT = FPS * DURATION_S;

// Segment lengths in metres, roughly a 1.75 m adult.
const SEG = {
  pelvisHalfWidth: 0.09,
  spine: 0.52,
  shoulderHalfWidth: 0.19,
  upperArm: 0.30,
  forearm: 0.26,
  hand: 0.09,
  thigh: 0.42,
  shank: 0.41,
  foot: 0.18,
  neck: 0.11,
  head: 0.13,
};

const TAU = Math.PI * 2;

function add(a, b) {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}

/** Rotate a vector about the X axis (pitch, i.e. swing in the sagittal plane). */
function rotX(v, a) {
  const c = Math.cos(a);
  const s = Math.sin(a);
  return [v[0], v[1] * c - v[2] * s, v[1] * s + v[2] * c];
}

/** Rotate a vector about the Z axis (roll, i.e. swing in the coronal plane). */
function rotZ(v, a) {
  const c = Math.cos(a);
  const s = Math.sin(a);
  return [v[0] * c - v[1] * s, v[0] * s + v[1] * c, v[2]];
}

function smoothstep(edge0, edge1, x) {
  const t = Math.min(1, Math.max(0, (x - edge0) / (edge1 - edge0)));
  return t * t * (3 - 2 * t);
}

/** A window that ramps in and out over `fade` seconds. */
function window_(t, start, end, fade) {
  return smoothstep(start, start + fade, t) * (1 - smoothstep(end - fade, end, t));
}

/**
 * Choreography: eight seconds of idle sway, a right-arm wave, a two-handed
 * reach overhead, and a squat. Enough range of motion that every major joint
 * group moves, which is what makes it a useful demo when there is no camera.
 */
function posture(t) {
  const sway = Math.sin(TAU * 0.25 * t) * 0.035;
  const breathe = Math.sin(TAU * 0.35 * t) * 0.012;

  const wave = window_(t, 1.0, 3.2, 0.45);
  const waveOsc = Math.sin(TAU * 1.8 * t);

  const reach = window_(t, 3.4, 5.2, 0.5);
  const squat = window_(t, 5.4, 7.6, 0.6);

  return {
    // Root motion.
    rootLean: sway,
    rootDrop: squat * 0.30 + breathe * 0.4,
    // Arms: shoulder abduction lifts the arm sideways, flexion swings it forward.
    rightShoulderAbduct: wave * (2.05 + waveOsc * 0.12) + reach * 2.55 - 0.08,
    rightElbowFlex: wave * (0.55 + waveOsc * 0.55) + reach * 0.22 + 0.10,
    leftShoulderAbduct: reach * 2.55 - 0.08,
    leftElbowFlex: reach * 0.22 + 0.10,
    shoulderSwing: squat * 0.55,
    // Legs.
    hipFlex: squat * 0.95,
    kneeFlex: squat * 1.75,
    ankleFlex: squat * 0.72,
  };
}

function buildFrame(t) {
  const p = posture(t);

  const pelvis = [0, 0.92 - p.rootDrop, 0];
  const leftHip = add(pelvis, [SEG.pelvisHalfWidth, 0, 0]);
  const rightHip = add(pelvis, [-SEG.pelvisHalfWidth, 0, 0]);

  // Spine leans with the sway and pitches forward as the hips flex.
  const spineVec = rotZ(rotX([0, SEG.spine, 0], -p.hipFlex * 0.45), p.rootLean);
  const chest = add(pelvis, spineVec);

  const leftShoulder = add(chest, [SEG.shoulderHalfWidth, 0, 0]);
  const rightShoulder = add(chest, [-SEG.shoulderHalfWidth, 0, 0]);

  const neck = add(chest, rotZ([0, SEG.neck, 0], p.rootLean));
  const head = add(neck, rotZ(rotX([0, SEG.head, 0], -p.hipFlex * 0.25), p.rootLean));

  // Arms hang down (-Y) and abduct outward; sign flips per side.
  function arm(shoulder, side, abduct, elbowFlex) {
    const upper = rotX(rotZ([0, -SEG.upperArm, 0], side * abduct), -p.shoulderSwing);
    const elbow = add(shoulder, upper);
    const fore = rotX(rotZ([0, -SEG.forearm, 0], side * (abduct + elbowFlex)), -p.shoulderSwing);
    const wrist = add(elbow, fore);
    const handVec = rotX(rotZ([0, -SEG.hand, 0], side * (abduct + elbowFlex)), -p.shoulderSwing);
    return { elbow, wrist, hand: add(wrist, handVec) };
  }

  const leftArm = arm(leftShoulder, 1, p.leftShoulderAbduct, p.leftElbowFlex);
  const rightArm = arm(rightShoulder, -1, p.rightShoulderAbduct, p.rightElbowFlex);

  function leg(hip) {
    const thigh = rotX([0, -SEG.thigh, 0], p.hipFlex);
    const knee = add(hip, thigh);
    const shank = rotX([0, -SEG.shank, 0], p.hipFlex - p.kneeFlex);
    const ankle = add(knee, shank);
    const heel = add(ankle, [0, 0.02, -0.055]);
    const toe = add(ankle, rotX([0, 0, SEG.foot], p.ankleFlex * 0.4));
    return { knee, ankle, heel, toe };
  }

  const leftLeg = leg(leftHip);
  const rightLeg = leg(rightHip);

  // Approximate facial landmarks off the head so the overlay has a face.
  const faceF = (dx, dy, dz) => add(head, [dx, dy, dz]);

  const points = new Array(33);
  points[0] = faceF(0, 0.01, 0.10); // nose
  points[1] = faceF(0.022, 0.035, 0.085);
  points[2] = faceF(0.035, 0.035, 0.082);
  points[3] = faceF(0.048, 0.035, 0.078);
  points[4] = faceF(-0.022, 0.035, 0.085);
  points[5] = faceF(-0.035, 0.035, 0.082);
  points[6] = faceF(-0.048, 0.035, 0.078);
  points[7] = faceF(0.072, 0.02, 0.0);
  points[8] = faceF(-0.072, 0.02, 0.0);
  points[9] = faceF(0.025, -0.035, 0.08);
  points[10] = faceF(-0.025, -0.035, 0.08);
  points[11] = leftShoulder;
  points[12] = rightShoulder;
  points[13] = leftArm.elbow;
  points[14] = rightArm.elbow;
  points[15] = leftArm.wrist;
  points[16] = rightArm.wrist;
  points[17] = leftArm.hand;
  points[18] = rightArm.hand;
  points[19] = leftArm.hand;
  points[20] = rightArm.hand;
  points[21] = leftArm.wrist;
  points[22] = rightArm.wrist;
  points[23] = leftHip;
  points[24] = rightHip;
  points[25] = leftLeg.knee;
  points[26] = rightLeg.knee;
  points[27] = leftLeg.ankle;
  points[28] = rightLeg.ankle;
  points[29] = leftLeg.heel;
  points[30] = rightLeg.heel;
  points[31] = leftLeg.toe;
  points[32] = rightLeg.toe;

  return points;
}

/**
 * Project metric 3D points into MediaPipe's normalized image space: x and y
 * in [0, 1] with y pointing down, z in roughly the same units as x, negative
 * towards the camera. The camera is a fixed 2.6 m framing of a 1.75 m person.
 */
const ASPECT = 16 / 9;

function project(points) {
  const FRAME_HEIGHT_M = 2.2;
  const scaleY = 1 / FRAME_HEIGHT_M;
  const scaleX = scaleY / ASPECT;
  const groundY = -0.06;

  return points.map(([x, y, z]) => ({
    x: round(0.5 - x * scaleX),
    y: round(1 - (y - groundY) * scaleY),
    z: round(-z * scaleX),
    // Synthetic clip: every landmark is by construction fully observed.
    visibility: 1,
  }));
}

function round(v) {
  return Math.round(v * 1e4) / 1e4;
}

const frames = [];
for (let i = 0; i < FRAME_COUNT; i += 1) {
  const t = i / FPS;
  frames.push(project(buildFrame(t)));
}

const clip = {
  name: 'fallback-idle-wave-reach-squat',
  generator: 'scripts/generate-fallback-clip.mjs',
  synthetic: true,
  fps: FPS,
  frameCount: FRAME_COUNT,
  landmarkCount: 33,
  aspect: ASPECT,
  frames,
};

await mkdir(new URL('../public/fallback/', import.meta.url), { recursive: true });
await writeFile(
  new URL('../public/fallback/sample-motion.json', import.meta.url),
  JSON.stringify(clip),
);
console.log(`wrote ${FRAME_COUNT} frames (${DURATION_S}s @ ${FPS}fps)`);
