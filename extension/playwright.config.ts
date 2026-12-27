import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

export default {
  testDir: resolve(dirname(fileURLToPath(import.meta.url)), '../tests/e2e'),
  testMatch: '**/*.spec.ts',
  timeout: 240_000,
  workers: 1,
  fullyParallel: false,
  reporter: [['list']],
  use: { trace: 'retain-on-failure' },
};
