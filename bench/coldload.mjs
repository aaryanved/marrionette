/**
 * Cold load: how long until the page is interactive and the robot is
 * simulating, from an empty cache.
 *
 * "Interactive" here is not first paint. It is the moment the telemetry
 * panel reports physics actually stepping, which is when a visitor can
 * press Push and see something happen.
 *
 * Usage: node bench/coldload.mjs --url http://127.0.0.1:4173 --json bench/results/coldload.json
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
const runs = Number(flag('runs', '3'));

/**
 * Throttling profiles. "fast 3G" and "broadband" are the two that matter:
 * the target is under five seconds on a typical connection.
 */
const NETWORKS = [
  { name: 'broadband', downloadMbps: 50, uploadMbps: 10, latencyMs: 20 },
  { name: 'slow broadband', downloadMbps: 10, uploadMbps: 3, latencyMs: 40 },
];

const browser = await chromium.launch({
  args: ['--use-gl=angle', '--enable-unsafe-swiftshader', '--disable-renderer-backgrounding'],
});

const results = [];

for (const network of NETWORKS) {
  const samples = [];
  let transferred = 0;

  for (let run = 0; run < runs; run += 1) {
    // A fresh context every run: no cache, no service worker, nothing warm.
    const context = await browser.newContext({ viewport: { width: 1280, height: 800 } });
    const page = await context.newPage();
    const client = await context.newCDPSession(page);

    await client.send('Network.enable');
    await client.send('Network.emulateNetworkConditions', {
      offline: false,
      downloadThroughput: (network.downloadMbps * 1e6) / 8,
      uploadThroughput: (network.uploadMbps * 1e6) / 8,
      latency: network.latencyMs,
    });

    let bytes = 0;
    page.on('response', async (response) => {
      const length = response.headers()['content-length'];
      if (length) bytes += Number(length);
    });

    const started = Date.now();
    await page.goto(url, { waitUntil: 'commit' });

    // Wait for physics to actually be stepping, which is when the page is
    // useful rather than merely painted.
    await page
      .locator('.telemetry__row')
      .filter({ hasText: 'physics' })
      .locator('dd')
      .filter({ hasText: /[1-9]\d* Hz/ })
      .waitFor({ timeout: 60_000 });

    samples.push(Date.now() - started);
    transferred = Math.max(transferred, bytes);
    await context.close();
  }

  samples.sort((a, b) => a - b);
  const median = samples[Math.floor(samples.length / 2)];
  results.push({
    network: network.name,
    downloadMbps: network.downloadMbps,
    runs: samples.length,
    medianMs: median,
    worstMs: samples[samples.length - 1],
    transferredBytes: transferred,
  });

  console.log(
    `${network.name.padEnd(15)} median ${(median / 1000).toFixed(2)}s  ` +
      `worst ${(samples[samples.length - 1] / 1000).toFixed(2)}s  ` +
      `${(transferred / 1e6).toFixed(1)} MB`,
  );
}

await browser.close();

const report = {
  benchmark: 'cold-load',
  url,
  definition: 'navigation start until the telemetry panel reports physics stepping',
  networks: results,
};

if (jsonPath) {
  await mkdir(dirname(jsonPath), { recursive: true });
  await writeFile(jsonPath, JSON.stringify(report, null, 2) + '\n');
  console.log(`\nwrote ${jsonPath}`);
}
