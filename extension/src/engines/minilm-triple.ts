/**
 * Primary production engine: pruned MiniLM triple-context ONNX (WASM).
 *
 * encode(prev/cur/next) with the shared 4-layer encoder -> masked-mean pooled
 * embeddings -> fused = [cur, prev, next, cur-prev, cur-next] (1920-d) ->
 * classification head -> temperature-calibrated softmax.
 *
 * The ONNX loading itself lives in the offscreen document
 * (src/offscreen/inference-worker.ts); load/embed/head functions are injected
 * so the fusion/calibration logic is unit-testable without ORT.
 */
import { formatFieldContext } from '../shared/context-formatter';
import type { UnigramTokenizer } from '../shared/unigram-tokenizer';
import type { InferenceEngine, Prediction, FieldTriple } from './types';

export type EmbedFn = (
  inputIds: number[][],
  attentionMask: number[][],
) => Promise<number[][]>;
export type HeadFn = (fused: number[][]) => Promise<number[][]>;

export interface MiniLMDeps {
  tokenizer: UnigramTokenizer;
  labelKeys: string[];
  temperature?: number;
  loadEmbed: () => Promise<EmbedFn>;
  loadHead: () => Promise<HeadFn>;
}

function softmax(logits: number[], temperature: number): number[] {
  const t = Math.max(1e-6, temperature);
  const scaled = logits.map((x) => x / t);
  const max = Math.max(...scaled);
  const exps = scaled.map((x) => Math.exp(x - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((x) => x / sum);
}

export function fuseEmbeddings(prev: number[], cur: number[], next: number[]): number[] {
  const out = [...cur, ...prev, ...next];
  for (let i = 0; i < cur.length; i++) out.push(cur[i] - prev[i]);
  for (let i = 0; i < cur.length; i++) out.push(cur[i] - next[i]);
  return out;
}

export class MiniLMTripleEngine implements InferenceEngine {
  readonly name = 'minilm-int8';
  private embedFn: EmbedFn | null = null;
  private headFn: HeadFn | null = null;
  private loading: Promise<void> | null = null;

  constructor(private deps: MiniLMDeps) {}

  async init(): Promise<void> {
    if (this.embedFn && this.headFn) return;
    this.loading ??= (async () => {
      this.embedFn = await this.deps.loadEmbed();
      this.headFn = await this.deps.loadHead();
    })();
    try {
      await this.loading;
    } catch (e) {
      this.loading = null;
      throw e;
    }
  }

  async predict(triples: FieldTriple[]): Promise<Prediction[]> {
    await this.init();
    const embed = this.embedFn!;
    const head = this.headFn!;
    // flatten triples -> one batch through the shared encoder
    const seqs: number[][] = [];
    for (const t of triples) {
      seqs.push(this.deps.tokenizer.encodeToIds(formatFieldContext(t.prev)));
      seqs.push(this.deps.tokenizer.encodeToIds(formatFieldContext(t.cur)));
      seqs.push(this.deps.tokenizer.encodeToIds(formatFieldContext(t.next)));
    }
    const maxLen = Math.max(1, ...seqs.map((s) => s.length));
    const padId = this.deps.tokenizer.padId;
    const inputIds = seqs.map((s) => [...s, ...Array(maxLen - s.length).fill(padId)]);
    const attentionMask = seqs.map((s) => [...Array(s.length).fill(1), ...Array(maxLen - s.length).fill(0)]);
    const embeddings = await embed(inputIds, attentionMask);
    const fused: number[][] = [];
    for (let i = 0; i < triples.length; i++) {
      fused.push(fuseEmbeddings(embeddings[3 * i], embeddings[3 * i + 1], embeddings[3 * i + 2]));
    }
    const logits = await head(fused);
    const temperature = this.deps.temperature ?? 1;
    return logits.map((row) => {
      const probs = softmax(row, temperature);
      let best = 0;
      for (let i = 1; i < probs.length; i++) if (probs[i] > probs[best]) best = i;
      return {
        canonical_key: this.deps.labelKeys[best] ?? 'UNKNOWN_DO_NOT_FILL',
        confidence: probs[best] ?? 0,
        engine: this.name,
      };
    });
  }
}
