/**
 * Offscreen-document inference host.
 *
 * Loads the bundled INT8 ONNX models + pruned Unigram tokenizer once (cached
 * via Cache API when available), then answers FORMSIGHT_PREDICT relays from
 * the background worker. Runs entirely locally: model assets are extension
 * resources; page contexts arrive only via extension messaging.
 */
import * as ort from 'onnxruntime-web';
import { MiniLMTripleEngine, type EmbedFn, type HeadFn } from '../engines/minilm-triple';
import type { FieldTriple, Prediction } from '../engines/types';
import { UnigramTokenizer } from '../shared/unigram-tokenizer';

let engine: MiniLMTripleEngine | null = null;
let engineError: string | null = null;

async function fetchAsset(path: string): Promise<ArrayBuffer> {
  const url = chrome.runtime.getURL(path);
  try {
    const cache = await caches.open('formsight-models-v1');
    const hit = await cache.match(url);
    if (hit) return hit.arrayBuffer();
    const res = await fetch(url);
    if (!res.ok) throw new Error(`HTTP ${res.status} for ${path}`);
    await cache.put(url, res.clone()).catch(() => undefined);
    return res.arrayBuffer();
  } catch {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`HTTP ${res.status} for ${path}`);
    return res.arrayBuffer();
  }
}

async function fetchJson<T>(path: string): Promise<T> {
  const buf = await fetchAsset(path);
  return JSON.parse(new TextDecoder().decode(buf)) as T;
}

function toInt64Tensor(rows: number[][]): ort.Tensor {
  const flat: bigint[] = [];
  for (const r of rows) for (const v of r) flat.push(BigInt(v));
  return new ort.Tensor('int64', BigInt64Array.from(flat), [rows.length, rows[0]?.length ?? 0]);
}

async function buildEngine(): Promise<MiniLMTripleEngine> {
  ort.env.wasm.wasmPaths = chrome.runtime.getURL('wasm/');
  ort.env.wasm.numThreads = 1; // no COOP/COEP in extension pages; SIMD still applies
  const [tokenizerJson, labelMap, temperatureJson, embedBuf, headBuf] = await Promise.all([
    fetchJson<ConstructorParameters<typeof UnigramTokenizer>[0]>('models/tokenizer.json'),
    fetchJson<{ keys: string[] }>('models/label_map.json'),
    fetchJson<{ temperature: number }>('models/temperature.json').catch(() => ({ temperature: 1 })),
    fetchAsset('models/embed_int8.onnx'),
    fetchAsset('models/head_int8.onnx'),
  ]);
  const tokenizer = new UnigramTokenizer(tokenizerJson);
  const embedSession = await ort.InferenceSession.create(embedBuf, { executionProviders: ['wasm'] });
  const headSession = await ort.InferenceSession.create(headBuf, { executionProviders: ['wasm'] });
  const embedFn: EmbedFn = async (inputIds, attentionMask) => {
    const out = await embedSession.run({
      input_ids: toInt64Tensor(inputIds),
      attention_mask: toInt64Tensor(attentionMask),
    });
    const tensor = out['embedding'] as ort.Tensor;
    return rowsOf(tensor);
  };
  const headFn: HeadFn = async (fused) => {
    const flat = new Float32Array(fused.flat());
    const out = await headSession.run({ fused: new ort.Tensor('float32', flat, [fused.length, fused[0]?.length ?? 0]) });
    const tensor = out['logits'] as ort.Tensor;
    return rowsOf(tensor);
  };
  return new MiniLMTripleEngine({
    tokenizer,
    labelKeys: labelMap.keys,
    temperature: temperatureJson.temperature ?? 1,
    loadEmbed: async () => embedFn,
    loadHead: async () => headFn,
  });
}

function rowsOf(tensor: ort.Tensor): number[][] {
  const data = tensor.data as Float32Array;
  const [rows, cols] = tensor.dims;
  const out: number[][] = [];
  for (let i = 0; i < rows; i++) out.push(Array.from(data.subarray(i * cols, (i + 1) * cols)));
  return out;
}

async function getEngine(): Promise<MiniLMTripleEngine> {
  if (engineError) throw new Error(engineError);
  if (!engine) {
    try {
      engine = await buildEngine();
      await engine.init();
    } catch (e) {
      engineError = String(e);
      throw e;
    }
  }
  return engine;
}

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  const msg = message as { type?: string; triples?: FieldTriple[] };
  if (msg.type === 'OFFSCREEN_PING') {
    sendResponse({ ok: true });
    return false;
  }
  if (msg.type === 'OFFSCREEN_PREDICT') {
    (async () => {
      try {
        const eng = await getEngine();
        const predictions: Prediction[] = await eng.predict(msg.triples ?? []);
        sendResponse({ ok: true, predictions, engine: eng.name });
      } catch (e) {
        sendResponse({ ok: false, error: String(e) });
      }
    })();
    return true;
  }
  return false;
});
