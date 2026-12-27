"""Verify FP32 vs INT8 ONNX parity + latency for a FormSight artifacts dir.

Usage:
    python ml/export_parity_check.py --artifacts formsight_artifacts [--rows ml/data/test.jsonl]
Exits non-zero if INT8 accuracy drop > 0.5pts, top-1 agreement < 99%,
mean cosine < 0.99, or total INT8 size >= 30 MB.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_core import LABEL_MAP, onnx_predict, parity_report  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", default="formsight_artifacts")
    ap.add_argument("--rows", default="ml/data/test.jsonl")
    ap.add_argument("--limit", type=int, default=500)
    args = ap.parse_args()
    art = Path(args.artifacts)
    from transformers import AutoTokenizer

    tok_dir = art if (art / "tokenizer.json").exists() else art / "tokenizer_prep"
    tokenizer = AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True)
    temperature = 1.0
    if (art / "temperature.json").exists():
        temperature = json.loads((art / "temperature.json").read_text())["temperature"]
    rows = [json.loads(l) for l in Path(args.rows).read_text(encoding="utf-8").splitlines() if l.strip()][:args.limit]
    labels = [LABEL_MAP[r["canonical_key"]] for r in rows]
    fp32 = onnx_predict(art / "embed_fp32_slim.onnx", art / "head_fp32_slim.onnx", rows, tokenizer, temperature)
    int8 = onnx_predict(art / "embed_int8.onnx", art / "head_int8.onnx", rows, tokenizer, temperature)
    report = parity_report(fp32["logits"], fp32["logits"], int8["logits"], labels)
    # parity_report(torch=fp32 here): drop is vs FP32
    size_mb = sum((art / n).stat().st_size for n in ("embed_int8.onnx", "head_int8.onnx")) / 1e6
    report.update({"int8_size_mb": round(size_mb, 2), "n": len(rows),
                   "int8_median_ms_per_field": round(int8["median_ms_per_field"], 2)})
    print(json.dumps(report, indent=2))
    ok = (report["fp32_accuracy"] - report["int8_accuracy"] <= 0.005
          and report["fp32_vs_int8_top1_agreement"] >= 0.99
          and report["fp32_vs_int8_mean_cosine"] >= 0.99
          and size_mb < 30)
    print("PARITY", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
