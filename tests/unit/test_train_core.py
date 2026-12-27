import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml"))

import train_core as tc  # noqa: E402


def test_temperature_scaling_improves_ece():
    rng = np.random.RandomState(0)
    labels = rng.randint(0, 5, size=400)
    logits = rng.randn(400, 5) * 4.0  # overconfident
    for i, y in enumerate(labels):
        logits[i, y] += 2.0
    temp = tc.fit_temperature(logits.tolist(), labels.tolist())
    assert temp > 1.0
    ece_before = tc.expected_calibration_error(labels, tc.calibrated_probs(logits, 1.0))
    ece_after = tc.expected_calibration_error(labels, tc.calibrated_probs(logits, temp))
    assert ece_after <= ece_before + 1e-9


def test_shortlist_contains_gt_and_siblings():
    cands = tc.build_shortlist("addr_perm.city", k=10, seed_text="City")
    assert "addr_perm.city" in cands
    assert "addr_curr.city" in cands
    assert "UNKNOWN_DO_NOT_FILL" in cands
    assert len(cands) == 10 and len(set(cands)) == 10
    cands12 = tc.build_shortlist("edu.class12_board", k=8, seed_text="Board")
    assert "edu.class12_board" in cands12 and "edu.class10_board" in cands12


def test_flip_rate_and_choice_extraction():
    assert tc.compute_flip_rate(["a", "b", "c"], ["a", "x", "c"]) == pytest.approx(1 / 3)
    assert tc.extract_choice_label({"field_type": {"choice": "contact.email"}}) == "contact.email"
    assert tc.extract_choice_label("links.github") == "links.github"
    assert tc.extract_choice_label([{"label": "person.dob"}]) == "person.dob"
    assert tc.extract_choice_label(None) is None


def _mock_rows(n=12):
    rows = []
    for i in range(n):
        key = tc.CANONICAL_KEYS[i % 5]
        rows.append({"prev_ctx": "section= | label=Prev", "cur_ctx": f"section= | label=Field{i}",
                     "next_ctx": "section= | label=Next", "canonical_key": key,
                     "is_attribute_stripped": i % 3 == 0, "is_neighbor_disambiguation": False})
    return rows


def test_herb_fallback_chain_with_mock_loader():
    calls = []

    def loader(model_id, device):
        calls.append(model_id)
        if model_id == "ericlewis/herb-r-150m":
            raise RuntimeError("mock load failure")

        def predict(state, candidates):
            # mock zero-shot: pick the candidate whose key appears as FieldN parity
            return candidates[0]

        return predict, {"disk_mb": 123.0, "loader": "mock"}

    result = tc.run_herb_benchmark(_mock_rows(), max_rows=6, loader_fn=loader)
    assert calls[0] == "ericlewis/herb-r-150m"
    assert result["status"] == "ok"
    assert result["model_id"] == "ericlewis/kestrel-150m"  # fallback #1 used
    assert result["n_evaluated"] == 6
    assert "permutation_flip_rate_50" in result


def test_herb_all_failures_never_raise():
    def loader(model_id, device):
        raise RuntimeError("boom")

    result = tc.run_herb_benchmark(_mock_rows(3), max_rows=3, loader_fn=loader)
    assert result["status"] == "skipped"
    assert len([a for a in result["attempts"] if a["stage"] == "load"]) == 3


def test_lora_target_detection():
    import torch
    import torch.nn as nn

    class Dummy(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(4, 4)
            self.k_proj = nn.Linear(4, 4)
            self.mlp = nn.Linear(4, 4)

    assert tc.detect_lora_targets(Dummy()) == ["k_proj", "q_proj"]
    assert tc.run_llm_ablation()["status"] == "skipped"  # disabled by default


def test_parity_report_fields():
    a = [[2.0, 0.0], [0.0, 3.0]]
    b = [[2.1, 0.1], [0.1, 2.9]]
    rep = tc.parity_report(a, a, b, [0, 1])
    assert rep["fp32_vs_int8_top1_agreement"] == 1.0
    assert rep["int8_accuracy"] == 1.0
    assert rep["fp32_vs_int8_mean_cosine"] > 0.99


def test_kaggle_files_exist_and_are_valid():
    py = ROOT / "ml/kaggle_train_all_in_one.py"
    nb = ROOT / "ml/kaggle_train_all_in_one.ipynb"
    assert py.exists() and nb.exists()
    src = py.read_text(encoding="utf-8")
    compile(src, str(py), "exec")  # syntax gate
    assert "from generate_dataset import" not in src
    assert "EMBEDDED_SCHEMA_JSON = " in src
    import nbformat
    doc = nbformat.read(str(nb), as_version=4)
    nbformat.validate(doc)
    assert len(doc.cells) > 5
