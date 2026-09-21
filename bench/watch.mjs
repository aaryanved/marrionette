/**
 * Watch the robot stand, with and without the learned residual.
 *
 * Reads the runtime's own diagnostics rather than measuring pixels: the
 * numbers here are the ones the telemetry panel is built from.
 *
 * Usage: node bench/watch.mjs [--seconds 30] [--url http://127.0.0.1:4173]
 */
import { chromium } from 'playwright';

const args = process.argv.slice(2);
const flag = (n, d) => { const i = args.indexOf(`--${n}`); return i >= 0 ? args[i + 1] : d; };
const url = flag('url', 'http://127.0.0.1:4173');
const seconds = Number(flag('seconds', '30'));

const browser = await chromium.launch({
  args: ['--use-gl=angle', '--enable-unsafe-swiftshader',
         '--disable-renderer-backgrounding', '--disable-background-timer-throttling'],
});

async function trial(policyEnabled) {
  const page = await browser.newPage({ viewport: { width: 1000, height: 700 } });
  await page.goto(url);
  await page.waitForFunction(() => globalThis.__marionette?.physicsHz > 100, null, { timeout: 60_000 });
  await page.evaluate((on) => globalThis.__marionette.setPolicyEnabled(on), policyEnabled);
  await page.evaluate(() => document.querySelector('.stage')?.dispatchEvent(new Event('x')));

  // Reset so the trial starts from a clean stance with the toggle already set.
  await page.getByRole('button', { name: 'Reset' }).click();

  let fellAt = null;
  const samples = [];
  for (let t = 0; t < seconds; t += 1) {
    await page.waitForTimeout(1000);
    const s = await page.evaluate(() => globalThis.__marionette);
    samples.push(s);
    if (fellAt === null && s.pelvisHeight < 0.6) fellAt = t + 1;
  }
  const last = samples[samples.length - 1];
  await page.close();
  return { fellAt, finalHeight: last.pelvisHeight, drift: last.drift, samples };
}

for (const [label, on] of [['PD only          ', false], ['PD + residual    ', true]]) {
  const r = await trial(on);
  console.log(
    `${label} ${r.fellAt ? `fell at ${r.fellAt}s` : `stood ${seconds}s`}` +
    `  final z ${r.finalHeight.toFixed(3)}  drift ${r.drift.toFixed(2)} m`,
  );
  console.log('   z by second:', r.samples.slice(0, 12).map((s) => s.pelvisHeight.toFixed(2)).join(' '));
}

await browser.close();
