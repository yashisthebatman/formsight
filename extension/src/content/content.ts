/**
 * Content script entry.
 *
 * Responsibilities:
 *  - detect whether the page has a fillable form and report the field count
 *    (the background worker shows it as the toolbar badge; the popup shows
 *    "N fields found" — no on-page UI clutter)
 *  - build a fill *plan* (extract -> predict -> gate) for preview, without
 *    touching the DOM
 *  - execute the plan on confirmation (native-setter injection + overlay)
 *
 * Vault values arrive in messages from the popup and are injected here;
 * they are never written anywhere else, logged, or sent over the network.
 * The model only ever sees sanitised context triples.
 */
import { HeuristicBaselineEngine, heuristicPredict } from '../engines/heuristics';
import type { Prediction } from '../engines/types';
import { transformValueForField } from '../shared/format-transforms';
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

type EngineChoice = 'minilm' | 'heuristic' | 'compare';

interface PlanOptions {
  values: Record<string, string>;
  engine: EngineChoice;
  optInSensitive?: boolean;
  overwrite?: boolean;
}

interface PlanItem {
  index: number;
  field: ExtractedField;
  prediction: Prediction;
  action: 'fill' | 'skip';
  reason?: string;
  transformedValue?: string;
  warning?: string;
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

async function computePlan(opts: PlanOptions): Promise<{
  items: PlanItem[]; engineUsed: string; disagreements?: number; fillable: number;
}> {
  const extraction = extractFields(document);
  const fields = extraction.fields;
  const triples = triplesForInference(fields);
  let predictions: Prediction[];
  let engineUsed: string = opts.engine;
  let disagreements: number | undefined;

  if (opts.engine === 'heuristic') {
    predictions = await new HeuristicBaselineEngine().predict(triples);
  } else {
    const minilm = await predictViaBackground(triples);
    if (opts.engine === 'compare') {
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

  const items: PlanItem[] = fields.map((field, i) => {
    const pred = predictions[i];
    const base = { index: i, field, prediction: pred };
    if (pred.canonical_key === UNKNOWN || pred.confidence < 0.5) {
      return { ...base, action: 'skip' as const, reason: pred.canonical_key === UNKNOWN ? 'Not a personal-data field' : 'Not confident enough' };
    }
    if (OPT_IN_KEYS.has(pred.canonical_key) && !opts.optInSensitive) {
      return { ...base, action: 'skip' as const, reason: 'Sensitive ID — enable in Settings to fill' };
    }
    const raw = opts.values[pred.canonical_key];
    if (raw === undefined || raw === '') {
      return { ...base, action: 'skip' as const, reason: 'Not in your profile' };
    }
    if (!opts.overwrite && !fieldIsEmpty(field)) {
      return { ...base, action: 'skip' as const, reason: 'Already filled' };
    }
    const { value, warning } = transformValueForField(pred.canonical_key, raw, field.attrs, opts.values);
    return { ...base, action: 'fill' as const, transformedValue: value, warning };
  });
  return { items, engineUsed, disagreements, fillable: fields.length };
}

interface PreviewItem {
  index: number;
  label: string;
  canonicalKey: string;
  confidence: number;
  action: 'fill' | 'skip';
  reason?: string;
  value?: string;
  warning?: string;
}

function toPreview(plan: Awaited<ReturnType<typeof computePlan>>): PreviewItem[] {
  return plan.items.map((it) => ({
    index: it.index,
    label: String(it.field.context.label ?? '') || it.prediction.canonical_key,
    canonicalKey: it.prediction.canonical_key,
    confidence: it.prediction.confidence,
    action: it.action,
    reason: it.reason,
    value: it.transformedValue,
    warning: it.warning,
  }));
}

async function runPreview(opts: PlanOptions) {
  const plan = await computePlan(opts);
  return { items: toPreview(plan), engineUsed: plan.engineUsed, fillable: plan.fillable };
}

async function runFill(opts: PlanOptions & { indices?: number[] }) {
  const plan = await computePlan(opts);
  const wanted = opts.indices ? new Set(opts.indices) : null;
  const outcomes = plan.items.map((it) => ({
    canonicalKey: it.prediction.canonical_key,
    confidence: it.prediction.confidence,
    status: it.action === 'skip' ? 'skipped' : (it.prediction.confidence < 0.8 || it.warning ? 'filled-amber' : 'filled-green'),
    reason: it.reason ?? it.warning,
  }));
  const badges: BadgeInfo[] = [];
  const records: FillRecord[] = [];
  for (const it of plan.items) {
    if (it.action !== 'fill') continue;
    if (wanted && !wanted.has(it.index)) continue;
    const raw = opts.values[it.prediction.canonical_key];
    const record = fillField(it.field, it.prediction.canonical_key, raw, opts.values);
    if (!record) continue;
    records.push(record);
    const amber = it.prediction.confidence < 0.8 || Boolean(record.warning);
    badges.push({ record, status: amber ? 'amber' : 'green', confidence: it.prediction.confidence });
  }
  lastRecords = records;
  overlay ??= new OverlayManager(document);
  overlay.show(badges);
  const filledOutcomes = outcomes.filter((o) => o.status.startsWith('filled'));
  return {
    outcomes,
    filled: records.length,
    engineUsed: plan.engineUsed,
    disagreements: plan.disagreements,
    fillable: plan.fillable,
    // Back-compat fields used by older popup/tests:
    _filledCount: filledOutcomes.length,
  };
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

// ---------------------------------------------------------------- detection
let lastAnnouncedCount = -1;
function announceDetection(): void {
  try {
    const count = extractFields(document).fields.length;
    if (count !== lastAnnouncedCount) {
      lastAnnouncedCount = count;
      chrome.runtime.sendMessage({ type: 'FORMSIGHT_FORM_DETECTED', count }).catch(() => undefined);
    }
  } catch { /*;*/
  }
}

let announceTimer: ReturnType<typeof setTimeout> | null = null;
function scheduleAnnounce(): void {
  if (announceTimer) clearTimeout(announceTimer);
  announceTimer = setTimeout(announceDetection, 1200);
}

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  const msg = message as { type?: string; payload?: PlanOptions & { indices?: number[] }; engine?: 'minilm' | 'heuristic' };
  if (msg.type === 'FORMSIGHT_PREVIEW' && msg.payload) {
    runPreview(msg.payload).then(sendResponse).catch((e) => sendResponse({ error: String(e), items: [] }));
    return true;
  }
  if (msg.type === 'FORMSIGHT_FILL' && msg.payload) {
    runFill(msg.payload).then(sendResponse).catch((e) => sendResponse({ error: String(e), outcomes: [] }));
    return true;
  }
  if (msg.type === 'FORMSIGHT_UNDO') {
    sendResponse(runUndo());
    return false;
  }
  if (msg.type === 'FORMSIGHT_COUNT') {
    try { sendResponse({ count: extractFields(document).fields.length }); } catch { sendResponse({ count: 0 }); }
    return false;
  }
  if (msg.type === 'FORMSIGHT_LAST_FILL') {
    sendResponse({ count: lastRecords.length });
    return false;
  }
  if (msg.type === 'FORMSIGHT_PREDICT_ONLY') {
    runPredictOnly(msg.engine ?? 'heuristic').then((predictions) => sendResponse({ predictions })).catch((e) => sendResponse({ error: String(e) }));
    return true;
  }
  return false;
});

// Announce form presence now and whenever the DOM changes materially (SPAs).
announceDetection();
try {
  const observer = new MutationObserver(scheduleAnnounce);
  observer.observe(document.documentElement, { childList: true, subtree: true });
} catch { /* observer unavailable - detection on load still works */ }
