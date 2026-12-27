"""Reproducible benchmark: Heuristic vs Zero-Shot Herb vs MiniLM INT8.

Uses the artifacts in --artifacts (default: formsight_artifacts/) and the
held-out test split (--test-rows, default ml/data/test.jsonl).
Herb evaluation is optional (--herb) and reuses train_core's dynamic loader
with the herb-r-150m -> kestrel-150m -> herb-150m fallback chain; locally it
is skipped unless --herb is passed explicitly (the Kaggle notebook runs it
on GPU by default). Writes benchmarks/results.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ml"))

from generate_dataset import LABEL_MAP, heuristic_predict  # noqa: E402
import train_core as tc  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", default=str(ROOT / "formsight_artifacts"))
    ap.add_argument("--test-rows", default=str(ROOT / "ml/data/test.jsonl"))
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--herb", action="store_true", help="also run the zero-shot Herb benchmark (downloads ~600 MB)")
    ap.add_argument("--out", default=str(ROOT / "benchmarks/results.json"))
    args = ap.parse_args()

    art = Path(args.artifacts)
    rows = [json.loads(l) for l in Path(args.test_rows).read_text(encoding="utf-8").splitlines() if l.strip()][:args.limit]
    labels = [LABEL_MAP[r["canonical_key"]] for r in rows]
    results = {"n_test": len(rows), "artifacts": str(art)}

    t0 = time.perf_counter()
    heur = [LABEL_MAP[heuristic_predict(r["field"])[0]] for r in rows]
    results["heuristic"] = tc.subset_metrics(rows, labels, heur)
    results["heuristic"]["median_ms_per_field"] = round((time.perf_counter() - t0) * 1000 / max(1, len(rows)), 3)
    results["heuristic"]["size_mb"] = 0.0
    print("heuristic:", results["heuristic"]["overall"])

    from transformers import AutoTokenizer

    tok_dir = art if (art / "tokenizer.json").exists() else art / "tokenizer_prep"
    tokenizer = AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True)
    temperature = 1.0
    if (art / "temperature.json").exists():
        temperature = json.loads((art / "temperature.json").read_text())["temperature"]
    int8 = tc.onnx_predict(art / "embed_int8.onnx", art / "head_int8.onnx", rows, tokenizer, temperature)
    results["minilm_int8"] = tc.subset_metrics(rows, labels, int8["preds"], int8["probs"])
    results["minilm_int8"]["median_ms_per_field"] = round(int8["median_ms_per_field"], 2)
    results["minilm_int8"]["size_mb"] = round(sum((art / n).stat().st_size for n in ("embed_int8.onnx", "head_int8.onnx")) / 1e6, 2)
    results["minilm_int8"]["browser_wasm_compatible"] = True
    print("minilm_int8:", results["minilm_int8"]["overall"], f"{results['minilm_int8']['size_mb']} MB")

    if args.herb:
        device = "cuda" if tc.torch.cuda.is_available() else "cpu"
        results["herb_zero_shot"] = tc.run_herb_benchmark(rows, max_rows=args.limit, device=device)
        print("herb:", results["herb_zero_shot"].get("status"), results["herb_zero_shot"].get("model_id"))
    else:
        results["herb_zero_shot"] = {"status": "skipped", "reason": "pass --herb (runs by default on Kaggle GPU)"}

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
