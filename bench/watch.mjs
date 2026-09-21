/**
 * Watch the robot stand, across the configurations that matter.
 *
 * Reads the runtime's own diagnostics rather than measuring pixels: these
 * are the numbers the telemetry panel is built from.
 *
 * Usage: node bench/watch.mjs [--seconds 40] [--url http://127.0.0.1:4173]
 */
import { chromium } from 'playwright';

const args = process.argv.slice(2);
const flag = (n, d) => { const i = args.indexOf(`--${n}`); return i >= 0 ? args[i + 1] : d; };
const url = flag('url', 'http://127.0.0.1:4173');
const seconds = Number(flag('seconds', '40'));

const browser = await chromium.launch({
  args: ['--use-gl=angle', '--enable-unsafe-swiftshader',
         '--disable-renderer-backgrounding', '--disable-background-timer-throttling'],
});

async function trial({ policy, rig }) {
  const page = await browser.newPage({ viewport: { width: 1000, height: 700 } });
  await page.goto(url);
  await page.waitForFunction(() => globalThis.__marionette?.physicsHz > 100, null, { timeout: 60_000 });
  await page.evaluate(([p, r]) => {
    globalThis.__marionette.setPolicyEnabled(p);
    globalThis.__marionette.setSupportEnabled(r);
    globalThis.__marionette.reset();
  }, [policy, rig]);

  let fellAt = null;
  let peakAssist = 0;
  let peakTilt = 0;
  for (let t = 0; t < seconds; t += 1) {
    await page.waitForTimeout(1000);
    const s = await page.evaluate(() => globalThis.__marionette);
    peakAssist = Math.max(peakAssist, s.support.forceN);
    peakTilt = Math.max(peakTilt, s.support.tiltDeg);
    if (fellAt === null && s.pelvisHeight < 0.6) fellAt = t + 1;
  }
  const s = await page.evaluate(() => globalThis.__marionette);
  await page.close();
  return { fellAt, height: s.pelvisHeight, drift: s.drift, peakAssist, peakTilt };
}

for (const cfg of [
  { label: 'rig + PD only      ', policy: false, rig: true },
  { label: 'rig + PD + policy  ', policy: true, rig: true },
  { label: 'no rig, PD only    ', policy: false, rig: false },
]) {
  const r = await trial(cfg);
  console.log(
    `${cfg.label} ${r.fellAt ? `fell ${r.fellAt}s` : `STOOD ${seconds}s`}` +
    `  z ${r.height.toFixed(2)}  drift ${r.drift.toFixed(2)}m` +
    `  peak assist ${r.peakAssist.toFixed(0)}N  peak lean ${r.peakTilt.toFixed(1)}deg`,
  );
}

await browser.close();
