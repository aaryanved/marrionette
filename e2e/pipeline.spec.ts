import { expect, test, type Page, type Request } from '@playwright/test';

/**
 * End-to-end checks against a production build.
 *
 * Pipeline state is read from the telemetry panel, because if the panel is
 * wrong these tests are wrong too and both get noticed. Robot state is read
 * from the runtime's diagnostics surface, because measuring a falling robot
 * from a screenshot was guesswork.
 */

interface Diagnostics {
  physicsHz: number;
  renderFps: number;
  physicsMs: number;
  pelvisHeight: number;
  uprightness: number;
  drift: number;
  stabilityFaults: number;
  support: { enabled: boolean; forceN: number; torqueNm: number; tiltDeg: number };
  policy: 'residual' | 'pd-only';
  latency: { p95: number; samples: number };
}

/** Read the telemetry panel as a label -> value map. */
async function telemetry(page: Page): Promise<Record<string, string>> {
  const rows = page.locator('.telemetry__row');
  const out: Record<string, string> = {};
  for (let i = 0; i < (await rows.count()); i += 1) {
    const key = await rows.nth(i).locator('dt').innerText();
    out[key.trim()] = (await rows.nth(i).locator('dd').innerText()).trim();
  }
  return out;
}

function diagnostics(page: Page): Promise<Diagnostics> {
  return page.evaluate(() => (globalThis as unknown as { __marionette: Diagnostics }).__marionette);
}

/** Wait until the simulation is actually running. */
async function waitForRobot(page: Page): Promise<void> {
  await page.waitForFunction(
    () => (globalThis as unknown as { __marionette?: { physicsHz: number } }).__marionette
      ?.physicsHz ?? 0 > 100,
    null,
    { timeout: 60_000 },
  );
}

test.describe('pose pipeline', () => {
  test('runs the bundled clip before any camera decision', async ({ page, context }) => {
    await context.clearPermissions();
    await page.goto('/');

    await expect(page.locator('.wordmark')).toHaveText('Marionette');
    await expect(page.getByRole('button', { name: 'Use my camera' })).toBeVisible();

    await expect
      .poll(async () => (await telemetry(page)).tracking, { timeout: 20_000 })
      .toBe('tracking');

    const stats = await telemetry(page);
    expect(stats.input).toBe('sample clip');
    // Headless Chromium renders WebGL in software, which caps the whole
    // frame loop. This asserts the clip is advancing, not how fast it could.
    expect(Number.parseFloat(stats.rate)).toBeGreaterThan(5);
  });

  test('draws a skeleton onto the camera preview', async ({ page }) => {
    await page.goto('/');
    await expect
      .poll(async () => (await telemetry(page)).tracking, { timeout: 20_000 })
      .toBe('tracking');

    const inked = await page.evaluate(() => {
      const canvas = document.querySelector('.camera-panel__overlay') as HTMLCanvasElement;
      const ctx = canvas.getContext('2d')!;
      const { data } = ctx.getImageData(0, 0, canvas.width, canvas.height);
      let count = 0;
      for (let i = 3; i < data.length; i += 4) if (data[i] > 0) count += 1;
      return count;
    });
    // The exact count depends on the pose and the panel size; what matters
    // is that a skeleton is there rather than an empty canvas.
    expect(inked).toBeGreaterThan(200);
  });

  test('falls back to the clip when the camera is denied', async ({ page, context }) => {
    await context.grantPermissions([]);
    await page.addInitScript(() => {
      navigator.mediaDevices.getUserMedia = () =>
        Promise.reject(new DOMException('denied', 'NotAllowedError'));
    });
    await page.goto('/');

    await page.getByRole('button', { name: 'Use my camera' }).click();
    await expect(page.getByText('Camera access was declined.')).toBeVisible();
    await expect(page.getByRole('button', { name: 'Try again' })).toBeVisible();

    // The demo keeps running rather than dead-ending.
    await expect
      .poll(async () => (await telemetry(page)).tracking, { timeout: 20_000 })
      .toBe('tracking');
    expect((await telemetry(page)).input).toBe('sample clip');
  });

  test('tracks a live camera on device', async ({ page, context }) => {
    await context.grantPermissions(['camera']);
    await page.goto('/');

    await page.getByRole('button', { name: 'Use my camera' }).click();
    await expect(page.getByRole('button', { name: 'Stop camera' })).toBeVisible({
      timeout: 40_000,
    });

    await expect.poll(async () => (await telemetry(page)).input, { timeout: 30_000 }).toBe('camera');

    // Chromium's fake device shows a rolling test pattern with no person in
    // it, so the pipeline should report honestly rather than invent a pose.
    const stats = await telemetry(page);
    expect(['tracking', 'degraded', 'lost']).toContain(stats.tracking);
  });
});

test.describe('simulated robot', () => {
  test('simulates and renders without stability faults', async ({ page }) => {
    await page.goto('/');
    await waitForRobot(page);
    await page.waitForTimeout(3_000);

    const state = await diagnostics(page);
    expect(state.physicsHz).toBeGreaterThan(400);
    expect(state.physicsMs).toBeLessThan(2);
    expect(state.stabilityFaults).toBe(0);
    expect(state.latency.p95).toBeLessThan(80);
  });

  test('stands on its own, with the rig barely helping', async ({ page }) => {
    await page.goto('/');
    await waitForRobot(page);

    // Fifteen seconds is well past where the PD controller alone fell over.
    let peakForce = 0;
    for (let i = 0; i < 15; i += 1) {
      await page.waitForTimeout(1_000);
      const state = await diagnostics(page);
      peakForce = Math.max(peakForce, state.support.forceN);
      expect(state.pelvisHeight, `fell after ${i + 1}s`).toBeGreaterThan(0.6);
    }

    const state = await diagnostics(page);
    expect(state.uprightness).toBeGreaterThan(0.95);
    expect(state.drift, 'wandered off').toBeLessThan(0.3);
    // The rig holds orientation; the robot's own control does the rest.
    expect(peakForce, 'rig had to catch it while standing still').toBeLessThan(20);
  });

  test('falls over without the support rig, and Reset stands it up', async ({ page }) => {
    await page.goto('/');
    await waitForRobot(page);

    await page.evaluate(() =>
      (globalThis as unknown as { __marionette: { setSupportEnabled(v: boolean): void } })
        .__marionette.setSupportEnabled(false),
    );
    await page.getByRole('button', { name: 'Reset' }).click();

    // This is the honest baseline: unassisted, H1 goes down in a few seconds.
    await expect
      .poll(async () => (await diagnostics(page)).pelvisHeight, { timeout: 20_000 })
      .toBeLessThan(0.6);

    await page.evaluate(() =>
      (globalThis as unknown as { __marionette: { setSupportEnabled(v: boolean): void } })
        .__marionette.setSupportEnabled(true),
    );
    await page.getByRole('button', { name: 'Reset' }).click();
    await page.waitForTimeout(500);

    expect((await diagnostics(page)).pelvisHeight).toBeGreaterThan(0.9);
  });

  test('records what a push did', async ({ page }) => {
    await page.goto('/');
    await waitForRobot(page);
    await page.waitForTimeout(2_000);

    await page.getByRole('button', { name: /Push forwards/ }).click();
    await expect
      .poll(async () => (await telemetry(page)).pushes, { timeout: 20_000 })
      .toMatch(/[01]\/1 recovered/);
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
  await expect(page.getByRole('button', { name: 'Stop camera' })).toBeVisible({ timeout: 40_000 });
  await page.waitForTimeout(4_000);

  expect(external, `unexpected third-party requests: ${external.join(', ')}`).toEqual([]);
  expect(bodies, `unexpected outbound request bodies: ${JSON.stringify(bodies)}`).toEqual([]);
});
