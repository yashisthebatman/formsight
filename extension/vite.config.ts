import { resolve } from 'node:path';
import { defineConfig } from 'vite';
import { copyExtensionAssets, HERE } from './vite.shared';

export default defineConfig({
  root: HERE,
  publicDir: 'public',
  logLevel: 'warn',
  build: {
    outDir: 'dist',
    emptyOutDir: true,
    target: 'es2022',
    rollupOptions: {
      input: {
        popup: resolve(HERE, 'popup.html'),
        offscreen: resolve(HERE, 'src/offscreen/offscreen.html'),
      },
    },
  },
  plugins: [copyExtensionAssets()],
});
