/**
 * Optional WebGPU LLM escalation lane (LiquidAI LFM2.5-350M) — DISABLED by
 * default and never required. Feature-detects WebGPU + shader-f16, degrades
 * to UNKNOWN predictions (never throws into the fill path) when unavailable.
 * The production default remains the INT8 MiniLM WASM engine.
 */
import type { InferenceEngine, Prediction, FieldTriple } from './types';

interface GpuLike {
  requestAdapter(options?: unknown): Promise<unknown>;
}

export async function detectWebGpu(): Promise<boolean> {
  try {
    const gpu = (navigator as unknown as { gpu?: GpuLike }).gpu;
    if (!gpu) return false;
    const adapter = await gpu.requestAdapter();
    if (!adapter) return false;
    const features = (adapter as { features?: Set<string> }).features;
    // f16 is a nice-to-have; absence must not break detection of basic WebGPU.
    void (features?.has('shader-f16') ?? false);
    return true;
  } catch {
    return false;
  }
}

export class OptionalWebGPULLMEngine implements InferenceEngine {
  readonly name = 'webgpu-llm';
  enabled = false;

  async init(): Promise<boolean> {
    this.enabled = await detectWebGpu();
    return this.enabled;
  }

  async predict(triples: FieldTriple[]): Promise<Prediction[]> {
    if (!this.enabled) await this.init().catch(() => false);
    // No bundled LLM weights in the default build: escalate to UNKNOWN rather
    // than guessing. A future WebGPU build injects the LFM2.5 runtime here.
    return triples.map(() => ({
      canonical_key: 'UNKNOWN_DO_NOT_FILL',
      confidence: 0,
      engine: this.enabled ? 'webgpu-llm-stub' : 'webgpu-llm-unavailable',
    }));
  }
}
