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
      input: { content: resolve(HERE, 'src/content/content.ts') },
      output: { format: 'iife', name: 'FormSightContent', entryFileNames: 'content/content.js' },
    },
  },
  plugins: [copyExtensionAssets()],
});
