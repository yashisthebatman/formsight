/**
 * Content script entry: extract -> predict (MiniLM via background/offscreen,
 * or local heuristic baseline) -> gate by calibrated confidence + sensitive
 * opt-in + overwrite rules -> inject vault values -> overlay badges.
 *
 * Vault values arrive in the fill message from the (unlocked) popup and are
 * injected here; they are never written to the page beyond the target input,
 * never logged, and never sent anywhere else.
 */
import { HeuristicBaselineEngine, heuristicPredict } from '../engines/heuristics';
import type { Prediction } from '../engines/types';
import { extractFields, triplesForInference, type ExtractedField } from './dom-extractor';
import { fillField, fieldIsEmpty, type FillRecord } from './injector';
import { OverlayManager, type BadgeInfo } from './overlay';
import canonicalSchema from '../shared/canonical_fields.json';

interface SchemaField { key: string; sensitive?: boolean; opt_in?: boolean }
const OPT_IN_KEYS = new Set(
  (canonicalSchema.fields as SchemaField[]).filter((f) => f.opt_in).map((f) => f.key),
);
const UNKNOWN = 'UNKNOWN_DO_NOT_FILL';

let overlay: OverlayManager | null = null;
let lastRecords: FillRecord[] = [];

interface FillPayload {
  values: Record<string, string>;
  engine: 'minilm' | 'heuristic' | 'compare';
  optInSensitive?: boolean;
  overwrite?: boolean;
}

interface FillOutcome {
  canonicalKey: string;
  confidence: number;
  status: 'filled-green' | 'filled-amber' | 'skipped';
  reason?: string;
}

async function predictViaBackground(triples: ReturnType<typeof triplesForInference>): Promise<Prediction[] | null> {
  try {
    const res = await chrome.runtime.sendMessage({ type: 'FORMSIGHT_PREDICT', triples }) as
      { ok: boolean; predictions?: Prediction[]; error?: string } | undefined;
    if (res?.ok && res.predictions && res.predictions.length === triples.length) return res.predictions;
    return null;
  } catch {
    return null;
  }
}

async function runFill(payload: FillPayload): Promise<{ outcomes: FillOutcome[]; engineUsed: string; disagreements?: number; fillable: number }> {
  const extraction = extractFields(document);
  const fields = extraction.fields;
  const triples = triplesForInference(fields);
  let predictions: Prediction[];
  let engineUsed: string = payload.engine;
  let disagreements: number | undefined;

  if (payload.engine === 'heuristic') {
    predictions = await new HeuristicBaselineEngine().predict(triples);
  } else {
    const minilm = await predictViaBackground(triples);
    if (payload.engine === 'compare') {
      const heur = triples.map((t) => heuristicPredict(t.cur));
      if (minilm) {
        disagreements = heur.filter((h, i) => h.canonical_key !== minilm[i].canonical_key).length;
        predictions = minilm;
        engineUsed = 'minilm (compare)';
      } else {
        predictions = heur;
        engineUsed = 'heuristic (MiniLM unavailable)';
        disagreements = 0;
      }
    } else if (minilm) {
      predictions = minilm;
    } else {
      // WASM/model failure must never break autofill: degrade to heuristic.
      predictions = await new HeuristicBaselineEngine().predict(triples);
      engineUsed = 'heuristic (MiniLM unavailable)';
    }
  }

  const outcomes: FillOutcome[] = [];
  const badges: BadgeInfo[] = [];
  const records: FillRecord[] = [];
  fields.forEach((field: ExtractedField, i: number) => {
    const pred = predictions[i];
    const base = { canonicalKey: pred.canonical_key, confidence: pred.confidence };
    if (pred.canonical_key === UNKNOWN || pred.confidence < 0.5) {
      outcomes.push({ ...base, status: 'skipped', reason: pred.canonical_key === UNKNOWN ? 'unknown' : 'low-confidence' });
      return;
    }
    if (OPT_IN_KEYS.has(pred.canonical_key) && !payload.optInSensitive) {
      outcomes.push({ ...base, status: 'skipped', reason: 'sensitive-opt-in-required' });
      return;
    }
    const raw = payload.values[pred.canonical_key];
    if (raw === undefined || raw === '') {
      outcomes.push({ ...base, status: 'skipped', reason: 'no-vault-value' });
      return;
    }
    if (!payload.overwrite && !fieldIsEmpty(field)) {
      outcomes.push({ ...base, status: 'skipped', reason: 'already-filled' });
      return;
    }
    const record = fillField(field, pred.canonical_key, raw, payload.values);
    if (!record) {
      outcomes.push({ ...base, status: 'skipped', reason: 'inject-failed' });
      return;
    }
    records.push(record);
    const amber = pred.confidence < 0.8 || Boolean(record.warning);
    badges.push({ record, status: amber ? 'amber' : 'green', confidence: pred.confidence });
    outcomes.push({ ...base, status: amber ? 'filled-amber' : 'filled-green', reason: record.warning });
  });

  lastRecords = records;
  overlay ??= new OverlayManager(document);
  overlay.show(badges);
  return { outcomes, engineUsed, disagreements, fillable: fields.length };
}

function runUndo(): { undone: number } {
  const n = lastRecords.length;
  for (const r of lastRecords) r.undo();
  lastRecords = [];
  overlay?.clear();
  return { undone: n };
}

async function runPredictOnly(engine: 'minilm' | 'heuristic'): Promise<Prediction[]> {
  const extraction = extractFields(document);
  const triples = triplesForInference(extraction.fields);
  if (engine === 'heuristic') return new HeuristicBaselineEngine().predict(triples);
  const minilm = await predictViaBackground(triples);
  if (minilm) return minilm;
  return new HeuristicBaselineEngine().predict(triples);
}

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  const msg = message as { type?: string; payload?: FillPayload; engine?: 'minilm' | 'heuristic' };
  if (msg.type === 'FORMSIGHT_FILL' && msg.payload) {
    runFill(msg.payload).then(sendResponse).catch((e) => sendResponse({ error: String(e), outcomes: [] }));
    return true;
  }
  if (msg.type === 'FORMSIGHT_UNDO') {
    sendResponse(runUndo());
    return false;
  }
  if (msg.type === 'FORMSIGHT_PREDICT_ONLY') {
    runPredictOnly(msg.engine ?? 'heuristic').then((predictions) => sendResponse({ predictions })).catch((e) => sendResponse({ error: String(e) }));
    return true;
  }
  return false;
});
