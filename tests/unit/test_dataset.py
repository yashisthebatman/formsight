import collections
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml"))

from generate_dataset import (  # noqa: E402
    CANONICAL_KEYS, format_field_context, generate_rows, heuristic_predict,
    dataset_summary,
)


@pytest.fixture(scope="module")
def rows():
    return generate_rows(seed=42, target_rows=7200)


def test_formatter_golden_spec():
    spec = json.loads((ROOT / "schema/feature_format_spec.json").read_text(encoding="utf-8"))
    assert len(spec["cases"]) >= 50
    for case in spec["cases"]:
        assert format_field_context(case["input"]) == case["expected"], case["input"]


def test_formatter_clamps_and_collapses():
    out = format_field_context({"label": "  a\n\n b\tc  ", "section": "x" * 500})
    label_part = [p for p in out.split(" | ") if p.startswith("label=")][0]
    section_part = [p for p in out.split(" | ") if p.startswith("section=")][0]
    assert label_part == "label=a b c"
    assert len(section_part) == len("section=") + 180
    assert "\n" not in format_field_context({"label": "a\nb"})


def test_dataset_size_and_classes(rows):
    assert 6500 <= len(rows) <= 8100
    summary = dataset_summary(rows)
    assert summary["num_classes"] == len(CANONICAL_KEYS) == 68
    assert 0.15 <= summary["unknown_fraction"] <= 0.22
    assert 0.35 <= summary["stripped_fraction"] <= 0.46
    assert summary["neighbor_rows"] > 200


def test_splits_form_disjoint_and_stratified(rows):
    forms_by_split = collections.defaultdict(set)
    for r in rows:
        forms_by_split[r["split"]].add(r["form_id"])
    assert not (forms_by_split["train"] & forms_by_split["val"])
    assert not (forms_by_split["train"] & forms_by_split["test"])
    assert not (forms_by_split["val"] & forms_by_split["test"])
    total = len(rows)
    for split, lo, hi in (("train", 0.70, 0.80), ("val", 0.09, 0.16), ("test", 0.09, 0.16)):
        frac = sum(r["split"] == split for r in rows) / total
        assert lo <= frac <= hi, (split, frac)


def test_every_class_in_train(rows):
    train_keys = {r["canonical_key"] for r in rows if r["split"] == "train"}
    assert train_keys == set(CANONICAL_KEYS)


def test_triples_and_no_real_pii(rows):
    for r in rows[:500]:
        for k in ("prev_ctx", "cur_ctx", "next_ctx"):
            assert "section=" in r[k] and "label=" in r[k]
        assert r["cur_ctx"] == format_field_context(r["field"])
    blob = "\n".join(r["cur_ctx"] for r in rows)
    assert "aarav.test@example.com" in blob  # synthetic example only
    assert "@gmail.com" not in blob and "@yahoo" not in blob


def test_heuristic_baseline_sane(rows):
    sample = rows[::17]
    acc = sum(heuristic_predict(r["field"])[0] == r["canonical_key"] for r in sample) / len(sample)
    assert acc > 0.6  # Chrome-style baseline is decent on easy labels...
    neigh = [r for r in rows if r["is_neighbor_disambiguation"]][::7]
    nacc = sum(heuristic_predict(r["field"])[0] == r["canonical_key"] for r in neigh) / max(1, len(neigh))
    assert nacc < acc  # ...but degrades on neighbour-disambiguation rows
