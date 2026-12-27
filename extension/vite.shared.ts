import { copyFileSync, existsSync, mkdirSync, readdirSync, rmSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import type { Plugin } from 'vite';

export const HERE = dirname(fileURLToPath(import.meta.url));

/** Copy manifest.json to dist root and bundle the onnxruntime-web CPU SIMD .wasm. */
export function copyExtensionAssets(): Plugin {
  return {
    name: 'formsight-copy-assets',
    closeBundle() {
      const dist = resolve(HERE, 'dist');
      mkdirSync(dist, { recursive: true });
      const manifest = resolve(HERE, 'manifest.json');
      if (existsSync(manifest)) copyFileSync(manifest, resolve(dist, 'manifest.json'));
      const wasmSrc = resolve(HERE, 'node_modules/onnxruntime-web/dist');
      const wasmDst = resolve(dist, 'wasm');
      mkdirSync(wasmDst, { recursive: true });
      if (existsSync(wasmSrc)) {
        // Only the CPU SIMD threaded binary is bundled (single-threaded use in
        // the offscreen document); copying all ORT variants would add ~75 MB.
        for (const f of readdirSync(wasmSrc)) {
          if (f === 'ort-wasm-simd-threaded.wasm') copyFileSync(resolve(wasmSrc, f), resolve(wasmDst, f));
        }
      }
      // Vite also emits ORT's JSEP/WebGPU wasm as a bundled asset (~29 MB);
      // runtime loads wasm via wasmPaths instead, so drop emitted .wasm assets.
      const assetsDir = resolve(dist, 'assets');
      if (existsSync(assetsDir)) {
        for (const f of readdirSync(assetsDir)) {
          if (f.endsWith('.wasm')) rmSync(resolve(assetsDir, f), { force: true });
        }
      }
    },
  };
}
