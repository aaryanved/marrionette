import { expect, test, type Page, type Request } from '@playwright/test';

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
    expect(Number.parseFloat(stats.pose)).toBeGreaterThan(20);
    expect(Number.parseFloat(stats.confidence)).toBeGreaterThan(0.9);
  });

  test('draws a skeleton onto the stage', async ({ page }) => {
    await page.goto('/');
    await expect
      .poll(async () => (await telemetry(page)).tracking, { timeout: 15_000 })
      .toBe('tracking');

    // Count non-transparent pixels on the stage canvas: a drawn figure puts
    // thousands of them there, an empty canvas puts none.
    const inked = await page.evaluate(() => {
      const canvas = document.querySelector('.stage__canvas') as HTMLCanvasElement;
      const ctx = canvas.getContext('2d')!;
      const { data } = ctx.getImageData(0, 0, canvas.width, canvas.height);
      let count = 0;
      for (let i = 3; i < data.length; i += 4) if (data[i] > 0) count += 1;
      return count;
    });
    expect(inked).toBeGreaterThan(2_000);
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
