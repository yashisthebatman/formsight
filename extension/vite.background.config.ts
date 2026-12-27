import { resolve } from 'node:path';
import { defineConfig } from 'vite';
import { copyExtensionAssets, HERE } from './vite.shared';

export default defineConfig({
  root: HERE,
  logLevel: 'warn',
  build: {
    outDir: 'dist',
    emptyOutDir: false,
    target: 'es2022',
    rollupOptions: {
      input: { background: resolve(HERE, 'src/background/service-worker.ts') },
      output: { format: 'iife', entryFileNames: 'background/service-worker.js' },
    },
  },
  plugins: [copyExtensionAssets()],
});
