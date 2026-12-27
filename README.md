# FormSight — local AI autofill that never sees your data

**Privacy-first Manifest V3 Chrome/Edge extension.** A small fine-tuned encoder
classifies messy form fields (React/Workday, Shadow DOM, Greenhouse/Lever,
Indian campus & govt portals) into canonical keys — it only ever sees
*sanitised DOM structure*, never your name, phone, marks or IDs. Real values
come deterministically from an **AES-256-GCM encrypted local vault** and are
injected with framework-safe native setters. Zero servers. Zero auto-submit.

```mermaid
flowchart LR
    subgraph Page["Host page (untrusted)"]
        DOM[DOM + Shadow DOM + same-origin iframes]
    end
    subgraph Ext["FormSight extension (all local)"]
        EX[Extractor<br/>hidden/sensitive/honeypot skip]
        CTX[Triple context<br/>prev | cur | next]
        ENG[MiniLM INT8 WASM<br/>offscreen document]
        HEU[Heuristic baseline<br/>compare mode]
        VAULT[AES-256-GCM vault<br/>PBKDF2 250k, auto-lock]
        INJ[Native-setter injector<br/>React/Vue/Angular safe]
        OV[Shadow-DOM overlay<br/>green ≥80% · amber 50-79%]
    end
    DOM --> EX --> CTX --> ENG
    CTX -.compare.-> HEU
    ENG -->|canonical_key + confidence only| INJ
    VAULT -->|values, on-device only| INJ
    INJ --> DOM
    INJ --> OV
```

## How the privacy guarantee works

1. **Decoupled classification:** the model receives only DOM metadata triples
   (`section/tag/type/label/placeholder/aria/name/id/ac/opts/hint` of the
   previous/current/next field) and emits `canonical_key + confidence`.
2. **Deterministic injection:** values are fetched from the encrypted vault
   and format-transformed (dates `DD/MM/YYYY`, `+91` phones, UPPERCASE govt
   portals, `<select>` synonym/fuzzy matching) — the model never generates text.
3. **Exclusions by default:** `password`, `hidden`, `cc-*`, CVV/OTP/CAPTCHA
   fields are skipped; PAN/Aadhaar/passport are locked behind an explicit
   opt-in toggle. Hidden/honeypot/prompt-injection DOM is stripped or skipped.
4. **No network:** inference runs in an MV3 offscreen document with bundled
   WASM. There is no telemetry, no sync, no submit-clicking — ever.

## Model (primary, shipped)

- Base: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (**Apache-2.0**),
  SentencePiece **Unigram** tokenizer (case-sensitive; `▁` Metaspace).
- Pruned for the browser: vocabulary pruned on **train+val only** (float64
  scores preserved), 4 of 12 layers kept (`[0,3,7,11]`), triple-context fusion
  head `concat[cur, prev, next, cur−prev, cur−next] → 68 classes`.
- Exported FP32 → `onnxslim` → INT8 QInt8 (`embed_int8.onnx` + `head_int8.onnx`,
  asserted < 30 MB total), temperature-calibrated on validation logits.
  FP32↔INT8 agreement is gated at ≥ 99% with a validation-selected
  mixed-precision self-heal fallback (see `benchmarks/README.md`).
- The extension ships a standalone float64 Unigram tokenizer bit-matched to
  Python on 50 parity strings (English, Hinglish, Unicode, emoji, HTML attrs).

### Benchmark baselines (Kaggle only, never shipped)

- **Zero-shot decision model:** `ericlewis/herb-r-150m` → fallback chain
  `ericlewis/kestrel-150m` → `ericlewis/herb-150m`. All three were verified
  **Apache-2.0** on their live HF cards (the trainer re-records license +
  revision dynamically at runtime). Too large for WASM — benchmark only.
- **Heuristic baseline:** Chrome-style `autocomplete`/keyword rules, also
  available live in the popup "Compare" mode.
- **Optional generative lane (off by default):** `LiquidAI/LFM2.5-350M` LoRA
  ablation template in the notebook. Note the **LFM Open License v1.0**
  obligations (`lfm1.0`) if you enable/redistribute that lane: follow the
  license text at Liquid AI, keep the license notice, and do not use a
  derivative to compete with LFM offerings where the license forbids it.
  The default INT8 MiniLM build is unaffected.

### Design credit

Triple-encoding (previous/current/next field context) is inspired by
Firefox's `Firefox-AI/form-autofill` / `Mozilla/form-autofill-embed` design.
FormSight trains its **own clean weights and classification head** for its own
schema on synthetic data — no Mozilla weights are copied or used.

## Quick start

### 1. Train the model on Kaggle (one file, one click)

1. Open [kaggle.com](https://www.kaggle.com) → **New Notebook** → upload
   **`ml/kaggle_train_all_in_one.ipynb`** (single self-contained file).
2. Settings: **Accelerator = GPU T4**, **Internet = ON**. Click **Run All**.
   (Defaults: full 7,200-row synthetic dataset, end-to-end fine-tuning,
   `RUN_HERB_BENCHMARK=True`, `RUN_LLM_ABLATION=False`.)
3. When it finishes, download **`/kaggle/working/formsight_artifacts.zip`**
   and unzip it into **`extension/public/models/`** (keep
   `embed_int8.onnx`, `head_int8.onnx`, `tokenizer.json`, `label_map.json`,
   `temperature.json`, `vocab_parity_cases.json`). The zip also contains the
   benchmark plots (`accuracy_vs_size.png`, …) and `model_card.md`.

Local smoke run (CPU, frozen encoder, small subset):

```bash
SMOKE_TEST=1 FORMSIGHT_NO_PIP=1 RUN_HERB_BENCHMARK=0 python ml/kaggle_train_all_in_one.py
python ml/export_parity_check.py --artifacts formsight_artifacts
```

### 2. Build & load the extension

```bash
cd extension
npm install
npm run build            # copies schema + models, typechecks, builds MV3 dist/
```

Chrome/Edge → `chrome://extensions` → enable **Developer mode** →
**Load unpacked** → select `extension/dist`. Click the FormSight icon,
set a vault passphrase, hit **Load synthetic demo profile**, open any form
page and press **Fill this page**.

### 3. Develop / test

```bash
# Python (dataset, formatter spec, trainer units incl. mocked Herb fallback)
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/unit -q

# TypeScript (formatter/tokenizer parity, vault crypto, transforms, DOM/injector)
cd extension && npx vitest run

# E2E (real unpacked MV3 Chromium + Playwright)
cd extension && npm run build && npm run test:e2e
```

## Metrics

Held-out test results. *Smoke* = local CPU smoke training (frozen encoder,
2,400-row pool); *Full* = Kaggle T4 end-to-end run (fill after your run).

| Model | Accuracy | Macro-F1 | Neighbour acc. | UNKNOWN P/R | Size | Latency/field |
|---|---:|---:|---:|---|---:|---:|
| Heuristic regex baseline (smoke) | 0.826 | 0.738 | — | 0.76 / 0.91 | 0 MB | <0.1 ms |
| MiniLM pruned INT8 (smoke) | 0.888 | 0.884 | — | 1.00 / 0.58 | see `model_meta.json` | ~17 ms (CPU ORT) |
| Zero-shot Herb-R 150M (Kaggle, shortlist K=10) | _pending Kaggle run_ | — | — | — | ~600 MB | T4 GPU |
| **MiniLM pruned INT8 (full Kaggle)** | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ |

The trainer asserts INT8 accuracy drop ≤ 0.01 vs PyTorch and total INT8 size
< 30 MB; `ml/export_parity_check.py` is the hard FP32↔INT8 parity release gate.

## Repository layout

```
schema/      canonical_fields.json (68 classes, single source of truth) + format golden spec
ml/          dataset generator · train_core · Kaggle builder · all-in-one .py/.ipynb · parity checker
extension/   MV3 extension (background SW, offscreen WASM inference, content extractor/injector/overlay, vault, popup)
tests/       unit (pytest + vitest) · fixtures (28 messy forms) · e2e (Playwright, real MV3)
benchmarks/  Heuristic vs Herb vs MiniLM runner + methodology
```

All training data, demo profiles and fixtures are **100% synthetic**
(`Aarav Sharma`, `aarav.test@example.com`, `9876500001`, PIN `226001`, …).

## License

Extension and training code: MIT (see below for model weights). Pretrained
MiniLM weights: Apache-2.0. Herb/Kestrel benchmark weights: Apache-2.0
(recorded dynamically in `benchmark_results.json`). Optional LFM lane:
LFM Open License v1.0 — not part of the default build.
