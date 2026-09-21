/**
 * Retarget exported motion capture into H1 joint angles.
 *
 * This runs the *same* engine the browser runs — analytical pass, damped
 * least squares IK, one-euro smoothing — against the same generated joint
 * map. A second retargeting implementation in Python would drift from the
 * live one, and the policy would end up trained against references the demo
 * never produces.
 *
 * Usage:
 *   node training/motions/retarget.mjs [--dir training/motions/generated]
 *   node training/motions/retarget.mjs --no-ik --out angles-analytical
 *
 * `--no-ik` writes the analytical pass alone, which is the ablation arm for
 * the tracking benchmark.
 */
import { readFile, writeFile } from 'node:fs/promises';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const engine = await import(join(here, 'generated', 'retarget.bundle.mjs'));

const {
  CHAIN_NAMES,
  DEFAULT_IK_OPTIONS,
  JOINT_NAMES,
  LANDMARK,
  OneEuroVectorFilter,
  endEffectorTargets,
  getChain,
  limbDirectionsFromPose,
  solveAnalytical,
  solveChainIK,
} = engine;

/** Where each exported joint lands in MediaPipe's 33-landmark array. */
const MEDIAPIPE_INDEX = {
  nose: LANDMARK.nose,
  leftShoulder: LANDMARK.leftShoulder,
  rightShoulder: LANDMARK.rightShoulder,
  leftElbow: LANDMARK.leftElbow,
  rightElbow: LANDMARK.rightElbow,
  leftWrist: LANDMARK.leftWrist,
  rightWrist: LANDMARK.rightWrist,
  leftHip: LANDMARK.leftHip,
  rightHip: LANDMARK.rightHip,
  leftKnee: LANDMARK.leftKnee,
  rightKnee: LANDMARK.rightKnee,
  leftAnkle: LANDMARK.leftAnkle,
  rightAnkle: LANDMARK.rightAnkle,
  leftHeel: LANDMARK.leftHeel,
  rightHeel: LANDMARK.rightHeel,
  leftFootIndex: LANDMARK.leftFootIndex,
  rightFootIndex: LANDMARK.rightFootIndex,
};

const args = process.argv.slice(2);
const dirFlag = args.indexOf('--dir');
const dir = dirFlag >= 0 ? args[dirFlag + 1] : join(here, 'generated');
const useIk = !args.includes('--no-ik');
const outFlag = args.indexOf('--out');
const stem = outFlag >= 0 ? args[outFlag + 1] : 'angles';

const manifest = JSON.parse(await readFile(join(dir, 'poses3d.json'), 'utf8'));
const raw = await readFile(join(dir, manifest.blob));
const poses = new Float32Array(raw.buffer, raw.byteOffset, raw.byteLength / 4);

const jointCount = manifest.jointCount;
const frameCount = manifest.frameCount;
const chains = Object.fromEntries(CHAIN_NAMES.map((name) => [name, getChain(name)]));

/**
 * Motion capture is y-up; MediaPipe world landmarks are y-down with z away
 * from the camera. Negating y and z preserves handedness and puts "up" where
 * the retargeter expects it. Which way the person faces does not matter: the
 * engine builds its frames from the body itself.
 */
function landmarksForFrame(frame) {
  const landmarks = Array.from({ length: 33 }, () => ({ x: 0, y: 0, z: 0, visibility: 0 }));
  const base = frame * jointCount * 3;
  manifest.jointNames.forEach((name, j) => {
    const o = base + j * 3;
    landmarks[MEDIAPIPE_INDEX[name]] = {
      x: poses[o],
      y: -poses[o + 1],
      z: -poses[o + 2],
      visibility: 1,
    };
  });
  return landmarks;
}

const angles = new Float32Array(frameCount * JOINT_NAMES.length);
// End-effector targets per frame, four chains of three floats. These are what
// the IK pass aims at, and what the tracking benchmark measures against: the
// point of the IK stage is where the hands and feet land, not what the joint
// angles are.
const targetBuffer = new Float32Array(frameCount * CHAIN_NAMES.length * 3);
const smoothed = new Array(JOINT_NAMES.length).fill(0);
let ikFallbacks = 0;

const startedAt = Date.now();
for (const clip of manifest.clips) {
  // Filter state is per clip: carrying it across a cut would smear the end
  // of one motion into the start of the next.
  const filter = new OneEuroVectorFilter(JOINT_NAMES.length);

  for (let frame = clip.start; frame < clip.end; frame += 1) {
    const landmarks = landmarksForFrame(frame);
    const analytical = solveAnalytical(limbDirectionsFromPose(landmarks));
    const solved = analytical.slice();

    const targets = endEffectorTargets(landmarks);
    CHAIN_NAMES.forEach((name, c) => {
      const base = (frame * CHAIN_NAMES.length + c) * 3;
      targetBuffer[base] = targets[name][0];
      targetBuffer[base + 1] = targets[name][1];
      targetBuffer[base + 2] = targets[name][2];
    });

    if (useIk) {
      for (const name of CHAIN_NAMES) {
        const chain = chains[name];
        const before = chain.jointIndices.map((index) => solved[index]);
        const result = solveChainIK(chain, targets[name], solved, analytical);
        if (!result.converged && result.iterations >= DEFAULT_IK_OPTIONS.maxIterations) {
          chain.jointIndices.forEach((index, i) => {
            solved[index] = before[i];
          });
          ikFallbacks += 1;
        }
      }
    }

    // Timestamps come from the clip's own frame rate, not the wall clock.
    filter.filter(solved, ((frame - clip.start) * 1000) / manifest.fps, smoothed);
    angles.set(smoothed, frame * JOINT_NAMES.length);
  }
}

await writeFile(join(dir, `${stem}.f32`), Buffer.from(angles.buffer));
await writeFile(join(dir, `${stem}-targets.f32`), Buffer.from(targetBuffer.buffer));
await writeFile(
  join(dir, `${stem}.json`),
  JSON.stringify(
    {
      blob: `${stem}.f32`,
      fps: manifest.fps,
      jointNames: JOINT_NAMES,
      jointCount: JOINT_NAMES.length,
      frameCount,
      clips: manifest.clips,
      ik: useIk,
      targetBlob: `${stem}-targets.f32`,
      chains: CHAIN_NAMES,
      ikFallbackFrames: ikFallbacks,
      engine: 'retarget/src (bundled)',
    },
    null,
    1,
  ) + '\n',
);

const seconds = (Date.now() - startedAt) / 1000;
console.log(
  `retargeted ${frameCount} frames from ${manifest.clips.length} clips in ${seconds.toFixed(1)}s ` +
    `(${(frameCount / seconds).toFixed(0)} fps, ik=${useIk}, ` +
    `${ikFallbacks} limb solves fell back) -> ${stem}.f32`,
);
