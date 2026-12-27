# FormSight — Execution Plan

Privacy-first MV3 autofill: models see only sanitised DOM triples
`(prev_ctx, cur_ctx, next_ctx)`, emit `canonical_key + confidence`;
real values come from an AES-256-GCM local vault and are injected
deterministically. No servers, no auto-submit, sensitive fields excluded.

## Milestones (each ends in a passing test run + a git commit)

1. **Scaffold** — git init, `.gitignore`, plan, canonical schema
   (`schema/canonical_fields.json`, 67 field classes + `UNKNOWN_DO_NOT_FILL`),
   cross-language context-format spec.
2. **Dataset** — `ml/generate_dataset.py`: deterministic synthetic generator,
   15+ portal archetypes, 40% attribute-stripped rows, neighbour-disambiguation
   pairs, Hinglish labels, prompt-injection hard negatives, form-grouped
   75/12.5/12.5 splits. Python tests: formatter parity, split disjointness,
   class coverage, unknown fraction.
3. **Kaggle single-file** — clean modules (`generate_dataset.py`, `train_core.py`)
   assembled by `ml/build_kaggle_notebook.py` into standalone
   `ml/kaggle_train_all_in_one.py` + `.ipynb` (zero local imports):
   Unigram vocab pruning (train+val only, float64 scores preserved),
   4-layer `[0,3,7,11]` truncation, triple-context fusion head,
   temperature scaling, ONNX FP32 → `onnxslim` → INT8 QInt8 with self-heal
   fallback, Herb-R/Kestrel/Herb-150m zero-shot benchmark cell (dynamic
   license/loader inspection, shortlist + full-schema + permutation tests),
   optional LFM2.5-350M LoRA ablation cell (disabled by default).
   Smoke-run locally on CPU, copy artifacts to `extension/public/models/`.
4. **Extension** — MV3 manifest (least privilege), background service worker,
   offscreen-document WASM inference (`onnxruntime-web`, bundled `.wasm`),
   DOM extractor (Shadow DOM + same-origin iframes, hidden/sensitive skip),
   native-setter injector (React/Vue/Angular), Shadow-DOM overlay
   (no `innerHTML` with page strings), standalone float64 Unigram tokenizer,
   format-transform engine, encrypted vault (PBKDF2 250k + AES-256-GCM),
   Preact popup.
5. **Extension unit tests** (vitest): formatter + tokenizer parity vs Python,
   crypto/vault, transforms, extractor security, heuristic engine,
   Herb wrapper logic (mocked).
6. **E2E** (Playwright, real unpacked MV3 Chromium): 25+ fixtures
   (Workday/React controlled inputs, Greenhouse, Indian campus/govt portals,
   Shadow DOM, iframes, honeypots, prompt injections, sensitive exclusions),
   zero console/CSP/outbound-network assertions, undo, engine comparison.
7. **Parity + benchmarks** — PyTorch vs ONNX FP32 vs INT8 checks,
   `benchmarks/run_benchmarks.py` (Heuristic vs Herb vs MiniLM INT8),
   bundle/latency report, final README (Mermaid, licenses, Kaggle steps,
   metrics table), final full test pass.

## Verified external facts (checked against live HF API, 2026-12-27)

- MiniLM tokenizer: SentencePiece Unigram, WhitespaceSplit+Metaspace (`▁`,
  add-prefix-space), unk_id=3, specials `<s>=0 <pad>=1 </s>=2 <unk>=3 <mask>=250001`,
  `do_lower_case=true`, config hidden=384/layers=12/heads=12/intermediate=1536.
- `ericlewis/herb-r-150m`, `ericlewis/kestrel-150m`, `ericlewis/herb-150m`:
  all `license: apache-2.0` per HF repo cards (recorded dynamically at runtime too).
  herb-r/kestrel load via `snapshot_download` + repo `modeling_*.py`
  `load_herb_bundle_auto(...)` → `model.predict(tok, state=, questions={choice...})`.

## Assumptions (stated, per instructions to keep scope minimal)

- Paste/keep real git history locally; `git push` needs a remote URL that was
  not provided — commits are kept human-style and push-ready (`origin` unset).
- Local smoke training freezes the encoder and trains the fusion head on
  cached pooled embeddings (1 CPU epoch); the Kaggle full run fine-tunes
  end-to-end (env `FORMSIGHT_FREEZE_ENCODER=0` default-ON behaviour there).
- Playwright E2E serves fixtures from a localhost static server (test harness
  only); the extension itself makes zero network requests.
