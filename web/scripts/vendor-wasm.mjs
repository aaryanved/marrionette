/**
 * Copy the MediaPipe vision WASM runtime out of node_modules and into
 * public/mediapipe so the app serves it from its own origin.
 *
 * Nothing about the pipeline should depend on a third-party CDN being
 * reachable at run time, and self-hosting keeps the network tab honest:
 * during a live session the only requests are to our own origin.
 */
import { cp, mkdir, rm } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { dirname, join } from 'node:path';

const require = createRequire(import.meta.url);
// The package does not export package.json, so locate it via its entry point.
const entry = require.resolve('@mediapipe/tasks-vision');
const source = join(dirname(entry), 'wasm');
const target = new URL('../public/mediapipe/', import.meta.url);

await rm(target, { recursive: true, force: true });
await mkdir(target, { recursive: true });
await cp(source, target, { recursive: true });
console.log(`vendored MediaPipe wasm runtime from ${source}`);
