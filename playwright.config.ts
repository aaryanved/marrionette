import { defineConfig, devices } from '@playwright/test';

/**
 * End-to-end checks run against a production build served by vite preview,
 * so what is tested is what ships.
 */
export default defineConfig({
  testDir: './e2e',
  timeout: 60_000,
  fullyParallel: false,
  workers: 1,
  reporter: process.env.CI ? [['github'], ['list']] : [['list']],
  use: {
    baseURL: 'http://127.0.0.1:4173',
    trace: 'retain-on-failure',
  },
  projects: [
    {
      name: 'chromium',
      use: {
        ...devices['Desktop Chrome'],
        launchOptions: {
          args: [
            // A synthetic camera device, so the granted-permission path is
            // exercised without needing real hardware in CI.
            '--use-fake-device-for-media-stream',
            '--use-fake-ui-for-media-stream',
            // Headless Chromium otherwise throttles rAF to a crawl, which
            // makes frame-rate assertions meaningless.
            '--disable-background-timer-throttling',
            '--disable-backgrounding-occluded-windows',
            '--disable-renderer-backgrounding',
            // Headless Chromium has no GPU here; ask for the software GL
            // path explicitly so WebGL is available rather than silently
            // unavailable.
            '--use-gl=angle',
            '--enable-unsafe-swiftshader',
          ],
        },
      },
    },
  ],
  webServer: {
    command: 'npm run build -w web && npm run preview -w web -- --port 4173 --host 127.0.0.1',
    url: 'http://127.0.0.1:4173',
    reuseExistingServer: !process.env.CI,
    timeout: 120_000,
  },
});
