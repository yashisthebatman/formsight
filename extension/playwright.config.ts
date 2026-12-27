import { resolve } from 'node:path';

export default {
  testDir: resolve(__dirname, '../tests/e2e'),
  testMatch: '**/*.spec.ts',
  timeout: 240_000,
  workers: 1,
  fullyParallel: false,
  reporter: [['list']],
  use: { trace: 'retain-on-failure' },
};
