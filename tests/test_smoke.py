"""Smoke tests that do not require the NITIDA dataset."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import feature_selection as fs
import treatment_and_evaluation as te
from evaluation import compute_classification_metrics
from output_paths import ReviewerOutputWriter, imputation_subdir


def _synthetic_dataset(n=120, n_features=20, seed=7):
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 4, size=(n, n_features))
    y = (X[:, :5].sum(axis=1) >= 6).astype(int)
    cols = [f"SNAP.{i}" for i in range(1, n_features + 1)]
    return pd.DataFrame(X, columns=cols).assign(TDAH=y)


def test_metrics_and_output_layout():
    data = _synthetic_dataset()
    writer = ReviewerOutputWriter("smoke_test", {"seed": 7})
    result0, result1 = te.evaluate_models(
        data,
        n_iterations=20,
        seed=7,
        output_writer=writer,
    )

    assert result0.metrics.f1 > 0
    assert result0.roc_auc >= 0.5
    assert result0.pr_auc >= 0
    assert result0.metrics.to_dict()["tp"] >= 0

    metrics = compute_classification_metrics(result0.y_test, result0.predictions)
    assert metrics.f1 == result0.metrics.f1

    importance = fs.extract_feature_importance(result0.model, model_global=result0.model_global)
    assert not importance.empty

    interactions = fs.extract_top_interactions(result0.model, model_global=result0.model_global)
    assert "is_interaction" in interactions.columns or interactions.empty

    nan0_dir = imputation_subdir(writer.run_id, 0)
    assert nan0_dir.exists()
    assert (nan0_dir / "roc_curve.png").exists()
    assert (nan0_dir / "pr_curve.png").exists()

    manifest = writer.finalize()
    with manifest.open(encoding="utf-8") as f:
        payload = json.load(f)
    assert "R2-C3" in payload["comment_outputs"]
    assert any("roc_curve.png" in p for p in payload["comment_outputs"]["R2-C3"])

    print("smoke_test passed")
    print(f"F1 nan0={result0.metrics.f1:.3f} nan-1={result1.metrics.f1:.3f}")


if __name__ == "__main__":
    test_metrics_and_output_layout()
