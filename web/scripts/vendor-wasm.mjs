/**
 * Copy the WASM runtimes we depend on out of node_modules and into
 * public/, so the app serves them from its own origin.
 *
 * Nothing about the pipeline should depend on a third-party CDN being
 * reachable at run time, and self-hosting keeps the network tab honest:
 * during a live session the only requests are to our own origin.
 *
 * Both runtimes resolve their .wasm payload relative to their own module
 * URL, which is why each one is copied as a directory rather than being
 * pulled through the bundler. ONNX Runtime is not here because it accepts
 * explicit asset URLs, so the bundler can emit its files directly.
 */
import { cp, mkdir, rm } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { dirname, join } from 'node:path';

const require = createRequire(import.meta.url);

/**
 * `into` places a runtime under src/ instead of public/, for runtimes that
 * accept explicit asset URLs: the bundler then emits and fingerprints the
 * files like any other asset.
 *
 * `only` restricts the copy to the files actually loaded at run time. The
 * MuJoCo package also ships a multi-threaded build and source maps, which
 * together triple the deployed asset size; the multi-threaded build needs
 * cross-origin isolation headers we do not set.
 *
 * @type {Array<{ name: string, entry: string, subdir?: string, target: string, only?: string[] }>}
 */
const RUNTIMES = [
  {
    // The SIMD build and its no-SIMD fallback. The `module` variant is for
    // MediaPipe's graph API, which this project does not use, and dropping
    // it takes the deployed bundle down by a third.
    name: 'MediaPipe vision',
    entry: '@mediapipe/tasks-vision',
    subdir: 'wasm',
    target: 'mediapipe',
    only: [
      'vision_wasm_internal.js',
      'vision_wasm_internal.wasm',
      'vision_wasm_nosimd_internal.js',
      'vision_wasm_nosimd_internal.wasm',
    ],
  },
  {
    name: 'MuJoCo',
    entry: '@mujoco/mujoco',
    target: 'mujoco',
    only: ['mujoco.js', 'mujoco.wasm'],
  },
  {
    // Only the single-threaded SIMD build: the threaded one needs
    // cross-origin isolation headers, and the lifting model is a handful of
    // matrix multiplies that does not need threads. Its files live under
    // src/ because the package does not export them by path, so they are
    // imported with `?url` rather than fetched from a fixed location.
    name: 'ONNX Runtime Web',
    entry: 'onnxruntime-web',
    target: 'onnx',
    into: 'src/vendor',
    only: ['ort-wasm-simd-threaded.mjs', 'ort-wasm-simd-threaded.wasm'],
  },
];

for (const runtime of RUNTIMES) {
  // These packages do not export package.json, so locate them via their entry.
  const entry = require.resolve(runtime.entry);
  const source = runtime.subdir ? join(dirname(entry), runtime.subdir) : dirname(entry);
  const target = new URL(
    `../${runtime.into ?? 'public'}/${runtime.target}/`,
    import.meta.url,
  );

  await rm(target, { recursive: true, force: true });
  await mkdir(target, { recursive: true });
  if (runtime.only) {
    for (const file of runtime.only) {
      await cp(join(source, file), new URL(file, target));
    }
  } else {
    await cp(source, target, { recursive: true });
  }
  console.log(`vendored ${runtime.name} runtime from ${source}`);
}
