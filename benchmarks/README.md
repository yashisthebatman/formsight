# FormSight benchmarks

Reproducible side-by-side comparison on the **same held-out test split**
(form-grouped, template/domain-stratified; no form appears in more than one split).

## Models compared

| Model | Role | Size | Runtime |
|---|---|---:|---|
| Heuristic regex baseline | Chrome-style `autocomplete`/keyword rules (`heuristic_predict`) | 0 MB | CPU instant |
| Zero-shot decision model (`ericlewis/herb-r-150m`, fallbacks `ericlewis/kestrel-150m`, `ericlewis/herb-150m`) | Kaggle-only benchmark baseline — **never shipped in the extension** (too large, custom recurrent runtime) | ~600 MB (recorded dynamically) | Kaggle T4 GPU |
| Fine-tuned pruned MiniLM INT8 (ours) | Production model shipped in the extension | < 30 MB (asserted; typically ~9-25 MB depending on the parity-selected quantization variant) | `onnxruntime-web` WASM, CPU |

## Protocol

- **Primary model:** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
  (Apache-2.0) pruned to 4 layers `[0,3,7,11]`, vocab pruned on train+val only,
  triple-context fusion head, temperature-calibrated on validation logits,
  exported FP32 → `onnxslim` → INT8 QInt8 (per-channel, reduce-range) with a
  validation-selected mixed-precision self-heal fallback when the
  FP32↔INT8 top-1 agreement gate (≥ 99%) would otherwise miss.
- **Herb zero-shot:** dynamic repo inspection (`config.json`/`README.md` via
  `huggingface_hub`) records the exact license (Apache-2.0 for all three
  candidates at time of writing — verified on the live HF API), revision SHA,
  architecture and loader method (`load_herb_bundle_auto` + `predict(...)` with
  `type:"choice"` questions, or `pipeline("decision", trust_remote_code=True)`
  on transformers ≥ 5.24 when available). Evaluated in two honest regimes:
  1. **Full-schema** zero-shot over all 68 canonical classes (capped sub-slice).
  2. **Shortlist** zero-shot with K=10 hard candidates (ground truth + sibling
     distractors such as `addr_curr.*` vs `addr_perm.*`, `edu.class10.*` vs
     `edu.class12.*`, plus `UNKNOWN_DO_NOT_FILL`).
  Plus an option-order permutation sensitivity check (50 rows, shuffled
  candidate order) reporting the flip rate.
- **Metrics:** overall accuracy, macro-F1, attribute-stripped accuracy,
  neighbour-disambiguation accuracy, `UNKNOWN_DO_NOT_FILL` precision/recall,
  ECE (before/after temperature), disk size, median latency/field.

## Run

```bash
# local (uses formsight_artifacts/ + ml/data/test.jsonl)
python benchmarks/run_benchmarks.py

# with the zero-shot Herb baseline (downloads ~600 MB, best on GPU)
python benchmarks/run_benchmarks.py --herb --limit 400
```

The Kaggle notebook (`ml/kaggle_train_all_in_one.ipynb`) runs the same
benchmark on T4 by default (`RUN_HERB_BENCHMARK=True`) and emits
`accuracy_vs_size.png`, `confusion_matrix.png`, `reliability_diagram.png`,
`model_comparison.png` and `benchmark_results.json` inside
`formsight_artifacts.zip`.
