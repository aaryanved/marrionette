/**
 * What a visitor actually experiences: push the robot, see what happens.
 *
 * The offline sweep in bench/recovery.py measures the policy in the training
 * environment. This measures the shipped page — same physics, same
 * controller, same support rig, driven through the same button.
 *
 * Usage: node bench/pushes.mjs [--trials 3] [--url http://127.0.0.1:4173]
 *        [--json bench/results/pushes.json]
 */
import { mkdir, writeFile } from 'node:fs/promises';
import { dirname } from 'node:path';
import { chromium } from 'playwright';

const args = process.argv.slice(2);
const flag = (n, d) => { const i = args.indexOf(`--${n}`); return i >= 0 ? args[i + 1] : d; };
const url = flag('url', 'http://127.0.0.1:4173');
const trials = Number(flag('trials', '3'));
const jsonPath = flag('json', 'bench/results/pushes.json');

const MAGNITUDES = [50, 100, 150, 200, 250, 300, 400];
const DIRECTIONS = [
  ['Push forwards', 'forwards'],
  ['Push backwards', 'backwards'],
  ['Push left', 'left'],
  ['Push right', 'right'],
];

const browser = await chromium.launch({
  args: ['--use-gl=angle', '--enable-unsafe-swiftshader',
         '--disable-renderer-backgrounding', '--disable-background-timer-throttling'],
});

const page = await browser.newPage({ viewport: { width: 1100, height: 760 } });
await page.goto(url);
await page.waitForFunction(() => globalThis.__marionette?.physicsHz > 100, null, { timeout: 60_000 });

async function pushOnce(magnitude, buttonName) {
  await page.evaluate(() => globalThis.__marionette.reset());
  await page.waitForTimeout(1200);

  await page.locator('input[type="range"]').fill(String(magnitude));
  await page.getByRole('button', { name: new RegExp(buttonName) }).click();

  // Three seconds, matching the offline recovery criterion.
  let peakAssist = 0;
  for (let i = 0; i < 6; i += 1) {
    await page.waitForTimeout(500);
    const s = await page.evaluate(() => globalThis.__marionette);
    peakAssist = Math.max(peakAssist, s.support.forceN);
  }
  const s = await page.evaluate(() => globalThis.__marionette);
  return {
    recovered: s.pelvisHeight > 0.6 && s.uprightness > 0.7,
    peakAssist,
  };
}

const rows = [];
for (const magnitude of MAGNITUDES) {
  let recovered = 0;
  let total = 0;
  let peak = 0;
  for (const [buttonName] of DIRECTIONS) {
    for (let t = 0; t < trials; t += 1) {
      const r = await pushOnce(magnitude, buttonName);
      if (r.recovered) recovered += 1;
      peak = Math.max(peak, r.peakAssist);
      total += 1;
    }
  }
  rows.push({ magnitude, recovered, total, rate: recovered / total, peakAssist: peak });
  console.log(
    `${String(magnitude).padStart(4)} N  ${String(recovered).padStart(2)}/${total} recovered` +
    `  (${((recovered / total) * 100).toFixed(0)}%)  peak rig assist ${peak.toFixed(0)} N`,
  );
}

const report = { benchmark: 'push-recovery-in-page', trials, rows };
console.log('\n' + JSON.stringify(report, null, 2));

if (jsonPath) {
  await mkdir(dirname(jsonPath), { recursive: true });
  await writeFile(jsonPath, JSON.stringify(report, null, 2) + '\n');
  console.log(`\nwrote ${jsonPath}`);
}

await browser.close();
