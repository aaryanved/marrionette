/**
 * Bundle the retargeting engine for use outside the browser.
 *
 * The training pipeline has to retarget motion capture into robot joint
 * angles, and it must do it with the *same* code the live demo uses — a
 * second implementation in Python would drift, and the policy would then be
 * trained against references the browser never produces.
 *
 * Node cannot resolve the engine's TypeScript sources directly (they use
 * extension-rewritten imports), so esbuild flattens them into one ESM file.
 *
 * Usage: node training/motions/build-bundle.mjs
 */
import { build } from 'esbuild';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

const here = dirname(fileURLToPath(import.meta.url));
const out = join(here, 'generated', 'retarget.bundle.mjs');

await build({
  entryPoints: [join(here, '..', '..', 'retarget', 'src', 'index.ts')],
  outfile: out,
  bundle: true,
  format: 'esm',
  platform: 'node',
  target: 'node22',
  loader: { '.json': 'json' },
  logLevel: 'warning',
});

console.log(`bundled retargeting engine to ${out}`);
