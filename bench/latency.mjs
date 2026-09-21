/**
 * Benchmark 1: camera-to-render latency, by pipeline stage and device tier.
 *
 * Device tiers are emulated with Chrome's CPU throttling rather than by
 * finding three laptops, which makes the experiment reproducible on one
 * machine at the cost of being an approximation: throttling slows
 * JavaScript and WASM but not the GPU, so a genuinely weak GPU will do
 * worse than the "low" tier here suggests.
 *
 * The run also reports which tiers trip the automatic fallback, which is
 * the number that decides where that threshold belongs.
 *
 * Usage:
 *   node bench/latency.mjs --url http://127.0.0.1:4173 --json bench/results/latency.json
 */
import { chromium } from 'playwright';
import { mkdir, writeFile } from 'node:fs/promises';
import { dirname } from 'node:path';

const args = process.argv.slice(2);
const flag = (name, fallback) => {
  const index = args.indexOf(`--${name}`);
  return index >= 0 ? args[index + 1] : fallback;
};

const url = flag('url', 'http://127.0.0.1:4173');
const jsonPath = flag('json', null);
const seconds = Number(flag('seconds', '20'));

/**
 * CPU throttling rates. 1 is the machine as it is; 4 and 8 stand in for a
 * mid-range laptop and a low-end one.
 */
const TIERS = [
  { name: 'high', throttle: 1 },
  { name: 'mid', throttle: 4 },
  { name: 'low', throttle: 8 },
];

function parseNumber(text) {
  const value = Number.parseFloat(text);
  return Number.isFinite(value) ? value : null;
}

async function readTelemetry(page) {
  const rows = await page.locator('.telemetry__row').all();
  const out = {};
  for (const row of rows) {
    const key = (await row.locator('dt').innerText()).trim();
    out[key] = (await row.locator('dd').innerText()).trim();
  }
  return out;
}

const browser = await chromium.launch({
  args: [
    '--use-gl=angle',
    '--enable-unsafe-swiftshader',
    '--disable-renderer-backgrounding',
    '--disable-background-timer-throttling',
    '--use-fake-device-for-media-stream',
    '--use-fake-ui-for-media-stream',
  ],
});

const results = [];

for (const tier of TIERS) {
  const context = await browser.newContext({ viewport: { width: 1280, height: 800 } });
  const page = await context.newPage();
  const client = await context.newCDPSession(page);

  await client.send('Emulation.setCPUThrottlingRate', { rate: tier.throttle });
  await page.goto(url);

  // Let the pipeline warm up: WASM instantiates, shaders compile, the
  // models download. Measuring through that would measure the download.
  await page.waitForTimeout(8_000);
  await page.evaluate(() => performance.mark('bench-start'));
  await page.waitForTimeout(seconds * 1000);

  const telemetry = await readTelemetry(page);
  results.push({
    tier: tier.name,
    cpuThrottle: tier.throttle,
    poseMs: parseNumber(telemetry.inference),
    liftMs: parseNumber(telemetry.lift),
    retargetMs: parseNumber(telemetry.retarget),
    policyMs: parseNumber(telemetry.policy),
    physicsMsPerFrame: parseNumber(telemetry['step cost']),
    renderFps: parseNumber(telemetry.render),
    physicsHz: parseNumber(telemetry.physics),
    latencyP95Ms: parseNumber(telemetry.latency),
    droppedFrames: parseNumber(telemetry.dropped),
    mode: telemetry.mode,
    balance: telemetry.balance,
  });

  const last = results[results.length - 1];
  console.log(
    `${tier.name.padEnd(5)} cpu/${tier.throttle}  ` +
      `latency p95 ${String(last.latencyP95Ms).padStart(5)} ms  ` +
      `render ${String(last.renderFps).padStart(3)} fps  ` +
      `physics ${String(last.physicsHz).padStart(4)} Hz  ` +
      `mode ${last.mode}`,
  );

  await context.close();
}

await browser.close();

const report = {
  benchmark: 'camera-to-render-latency',
  url,
  secondsPerTier: seconds,
  note:
    'Device tiers are emulated with Chrome CPU throttling, which slows ' +
    'JavaScript and WASM but not the GPU. A machine with a genuinely weak ' +
    'GPU will do worse than the low tier here suggests.',
  tiers: results,
};

console.log();
console.log(JSON.stringify(report, null, 2));

if (jsonPath) {
  await mkdir(dirname(jsonPath), { recursive: true });
  await writeFile(jsonPath, JSON.stringify(report, null, 2) + '\n');
  console.log(`\nwrote ${jsonPath}`);
}
