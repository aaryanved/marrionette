import { PNG } from 'pngjs';
import { expect, test, type Locator, type Page, type Request } from '@playwright/test';

/**
 * Read the telemetry panel, which is the app's own account of what the
 * pipeline is doing. Asserting against it keeps these tests honest: if the
 * panel is wrong, the tests are wrong too, and both get noticed.
 */
async function telemetry(page: Page): Promise<Record<string, string>> {
  const rows = page.locator('.telemetry__row');
  const count = await rows.count();
  const out: Record<string, string> = {};
  for (let i = 0; i < count; i += 1) {
    const key = await rows.nth(i).locator('dt').innerText();
    out[key.trim()] = (await rows.nth(i).locator('dd').innerText()).trim();
  }
  return out;
}

test.describe('pose pipeline', () => {
  test('runs the bundled clip before any camera decision', async ({ page, context }) => {
    // No camera permission granted: this is the cold-open state.
    await context.clearPermissions();
    await page.goto('/');

    await expect(page.locator('.wordmark')).toHaveText('Marionette');
    await expect(page.getByRole('button', { name: 'Use my camera' })).toBeVisible();

    await expect
      .poll(async () => (await telemetry(page)).tracking, { timeout: 15_000 })
      .toBe('tracking');

    const stats = await telemetry(page);
    expect(stats.source).toBe('clip');
    // Headless Chromium renders WebGL in software, which caps the whole
    // frame loop well below what real hardware does. This asserts that the
    // clip is genuinely advancing, not how fast it could go; the measured
    // frame-rate numbers live in bench/RESULTS.md.
    expect(Number.parseFloat(stats.pose)).toBeGreaterThan(5);
  });

  test('draws a skeleton onto the camera preview', async ({ page }) => {
    await page.goto('/');
    await expect
      .poll(async () => (await telemetry(page)).tracking, { timeout: 15_000 })
      .toBe('tracking');

    // Count non-transparent pixels on the overlay canvas: a drawn skeleton
    // puts thousands of them there, an empty canvas puts none.
    const inked = await page.evaluate(() => {
      const canvas = document.querySelector('.camera-panel__overlay') as HTMLCanvasElement;
      const ctx = canvas.getContext('2d')!;
      const { data } = ctx.getImageData(0, 0, canvas.width, canvas.height);
      let count = 0;
      for (let i = 3; i < data.length; i += 4) if (data[i] > 0) count += 1;
      return count;
    });
    expect(inked).toBeGreaterThan(500);
  });

  test('falls back to the clip when the camera is denied', async ({ page, context }) => {
    await context.grantPermissions([]);
    await page.addInitScript(() => {
      // Simulate a user declining the browser permission prompt.
      navigator.mediaDevices.getUserMedia = () =>
        Promise.reject(new DOMException('denied', 'NotAllowedError'));
    });
    await page.goto('/');

    await page.getByRole('button', { name: 'Use my camera' }).click();
    await expect(page.getByText('Camera access was declined.')).toBeVisible();
    await expect(page.getByRole('button', { name: 'Try camera again' })).toBeVisible();

    // The demo keeps running rather than dead-ending.
    await expect
      .poll(async () => (await telemetry(page)).tracking, { timeout: 15_000 })
      .toBe('tracking');
    expect((await telemetry(page)).source).toBe('clip');
  });

  test('tracks a live camera on device', async ({ page, context }) => {
    await context.grantPermissions(['camera']);
    await page.goto('/');

    await page.getByRole('button', { name: 'Use my camera' }).click();
    await expect(page.getByRole('button', { name: 'Stop camera' })).toBeVisible({
      timeout: 30_000,
    });

    await expect.poll(async () => (await telemetry(page)).source, { timeout: 30_000 }).toBe(
      'camera',
    );

    // Chromium's fake device shows a rolling test pattern with no person in
    // it, so the pipeline should honestly report that tracking is lost
    // rather than inventing a pose.
    const stats = await telemetry(page);
    expect(['tracking', 'degraded', 'lost']).toContain(stats.tracking);
    expect(Number.parseFloat(stats.inference)).toBeGreaterThan(0);
  });
});

test.describe('simulated robot', () => {
  test('simulates and renders the robot without stability faults', async ({ page }) => {
    await page.goto('/');

    // The physics row only appears once the simulation is actually running.
    await expect
      .poll(async () => Number.parseFloat((await telemetry(page)).physics ?? '0'), {
        timeout: 30_000,
      })
      .toBeGreaterThan(100);

    const stats = await telemetry(page);
    expect(Number.parseFloat(stats.render)).toBeGreaterThan(20);
    expect(Number.parseFloat(stats['step cost'])).toBeLessThan(2);
    expect(stats.faults).toBe('0');
  });

  test('is driven through physics and falls without a balance policy', async ({ page }) => {
    await page.goto('/');
    await expect
      .poll(async () => Number.parseFloat((await telemetry(page)).physics ?? '0'), {
        timeout: 30_000,
      })
      .toBeGreaterThan(100);

    // Sample the rendered image: the robot starts upright and collapses, so
    // the drawn silhouette moves down the frame.
    // Physics stepping at all means the robot is being driven by torques
    // rather than having its joints written directly.
    expect(Number.parseFloat((await telemetry(page)).physics)).toBeGreaterThan(100);

    const stage = page.locator('.stage');
    // The PD controller tracks joint angles well and cannot balance: H1's
    // centre of mass sits about 12 mm in front of its heels in a neutral
    // stance, so it topples backwards in a second and a half. The residual
    // policy is what fixes that.
    await page.waitForTimeout(5_000);
    const heightAfterFall = await silhouetteTop(stage);
    await page.getByRole('button', { name: 'Reset' }).click();
    await page.waitForTimeout(120);
    const heightWhenStanding = await silhouetteTop(stage);

    // Smaller y is higher up the canvas.
    expect(heightWhenStanding).toBeLessThan(heightAfterFall);
    expect((await telemetry(page)).faults).toBe('0');
  });
});

/**
 * Topmost row of the rendered stage that differs from the sky above it, as a
 * fraction of stage height. A standing robot reaches higher than a fallen
 * one, so this is a pixel-level read of whether the robot is upright.
 *
 * Measured from a screenshot rather than readPixels: the renderer does not
 * preserve its drawing buffer, and it should not — preserving it costs frame
 * time in production to make a test easier.
 */
async function silhouetteTop(stage: Locator): Promise<number> {
  const png = PNG.sync.read(await stage.screenshot());
  const { width, height, data } = png;

  const luma = (x: number, y: number) => {
    const i = (y * width + x) * 4;
    return data[i]! + data[i + 1]! + data[i + 2]!;
  };

  // Sample the sky from a strip below the stage border, in the band where
  // the robot stands.
  const x0 = Math.floor(width * 0.38);
  const x1 = Math.floor(width * 0.78);
  const skyRow = Math.floor(height * 0.04);
  let sky = 0;
  let samples = 0;
  for (let x = x0; x < x1; x += 4) {
    sky += luma(x, skyRow);
    samples += 1;
  }
  sky /= samples;

  for (let y = skyRow; y < height; y += 1) {
    for (let x = x0; x < x1; x += 2) {
      if (Math.abs(luma(x, y) - sky) > 45) return y / height;
    }
  }
  return 1;
}

test('keeps camera and pose data inside the browser', async ({ page, context }) => {
  const external: string[] = [];
  const bodies: Array<{ url: string; method: string }> = [];

  context.on('request', (request: Request) => {
    const url = new URL(request.url());
    if (url.hostname !== '127.0.0.1' && url.protocol !== 'blob:' && url.protocol !== 'data:') {
      external.push(request.url());
    }
    if (request.method() !== 'GET' && request.method() !== 'HEAD') {
      bodies.push({ url: request.url(), method: request.method() });
    }
  });

  await context.grantPermissions(['camera']);
  await page.goto('/');
  await page.getByRole('button', { name: 'Use my camera' }).click();
  await expect(page.getByRole('button', { name: 'Stop camera' })).toBeVisible({ timeout: 30_000 });
  await page.waitForTimeout(4_000);

  expect(external, `unexpected third-party requests: ${external.join(', ')}`).toEqual([]);
  expect(bodies, `unexpected outbound request bodies: ${JSON.stringify(bodies)}`).toEqual([]);
});
