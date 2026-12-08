"""Unit tests for pure-Python JSON tree inference and native XGBoost parity."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from seqsynth import (
    TreeEnsembleModel,
    extract_features,
    load_default_model,
    load_model_metadata,
    sigmoid,
)
from seqsynth.tree_inference import _flatten_xgb_tree


def test_sigmoid_stability() -> None:
    assert sigmoid(0.0) == pytest.approx(0.5)
    assert sigmoid(500.0) == pytest.approx(1.0)
    assert sigmoid(-500.0) == pytest.approx(0.0)
    assert 0.0 < sigmoid(-10.0) < 0.001


def test_handcrafted_ensemble_additivity_and_missing(tmp_path: Path) -> None:
    # Two-tree ensemble testing yes/no/missing paths and exact Saabas telescoping sum
    model = TreeEnsembleModel(
        version="test",
        feature_names=["x0", "x1"],
        base_score=0.25,
        trees=[
            [
                {"f": 0, "t": 1.0, "y": 1, "n": 2, "m": 2, "v": 0.1},
                {"l": -0.4},
                {"l": 0.6},
            ],
            [
                {"f": 1, "t": 5.0, "y": 1, "n": 2, "m": 1, "v": -0.05},
                {"l": 0.3},
                {"l": -0.2},
            ],
        ],
    )

    # Path: x0=0.5 (<1.0 -> -0.4), x1=6.0 (>=5.0 -> -0.2)
    prob, margin, base_logit, contribs = model.predict_with_contributions({"x0": 0.5, "x1": 6.0})
    assert margin == pytest.approx(0.25 - 0.4 - 0.2)
    assert prob == pytest.approx(sigmoid(margin))
    assert base_logit == pytest.approx(0.25 + 0.1 - 0.05)
    assert contribs[0] == pytest.approx(-0.4 - 0.1)
    assert contribs[1] == pytest.approx(-0.2 - (-0.05))
    assert base_logit + sum(contribs) == pytest.approx(margin, abs=1e-12)

    # Missing value (NaN): x0 -> missing=2 (+0.6), x1 -> missing=1 (+0.3)
    prob_nan, margin_nan, base_nan, contribs_nan = model.predict_with_contributions([float("nan"), float("nan")])
    assert margin_nan == pytest.approx(0.25 + 0.6 + 0.3)
    assert prob_nan == pytest.approx(sigmoid(margin_nan))
    assert base_nan + sum(contribs_nan) == pytest.approx(margin_nan, abs=1e-12)

    # Save / reload round-trip
    out_file = tmp_path / "mini_model.json"
    model.save(out_file)
    loaded = TreeEnsembleModel.load(out_file)
    assert loaded.predict_proba({"x0": 0.5, "x1": 6.0}) == pytest.approx(prob, abs=1e-12)


def test_default_shipped_model_and_metadata() -> None:
    model = load_default_model()
    meta = load_model_metadata()
    assert model.n_features == meta.metrics.n_features
    assert model.n_trees == meta.metrics.n_trees
    assert list(model.feature_names) == meta.feature_names
    assert 0.85 < meta.metrics.cv_roc_auc < 1.0
    assert 0.85 < meta.metrics.holdout_roc_auc < 1.0

    # Verify shipped JSON file size is compact (50-200 KB target)
    model_path = Path(__file__).resolve().parent.parent / "src" / "seqsynth" / "models" / "default_model.json"
    size_kb = model_path.stat().st_size / 1024.0
    assert 40.0 <= size_kb <= 250.0


def test_exact_numeric_parity_with_native_xgboost() -> None:
    """Verify abs(prob_json - prob_xgb) < 1e-6 on diverse real sequences (requires [train])."""
    xgb = pytest.importorskip("xgboost")

    sequences = [
        "ATGAGCAAAGGTGAAGAACTGTTCACCGGTGTTGTGCCGATCCTGGTTGAACTGGATGGTGACGTTAACGGCCACAAATTCAGCGTTTCT" * 3,
        "GCGCGGCGCGCGCCGCGGCGCGCGCCGCGGCGCGCGCCGC" * 6,
        "AATATTAATT" * 24,
        "ACGTTGCATGCAACTGGCCA" * 12,
        "ATGCTAGTCAGTCATGCTAGTCAGTCA" * 3 + "GCGCGCGCGCGCGCAAAAGCGCGCGCGCGCGC" + "CTGACTGACTGATCGATCG" * 4,
        "ACGTACGT" * 15 + "A" * 20 + "GGGGAGGGAGGGAGGG" + "TGCATGCA" * 15,
    ]
    feat_dicts = [extract_features(s) for s in sequences]
    feat_names = sorted(feat_dicts[0].keys())
    rng = np.random.default_rng(7)
    X_seq = np.array([[d[k] for k in feat_names] for d in feat_dicts], dtype=np.float32)

    # Train a realistic multi-depth XGBoost binary classifier on synthetic + real feature vectors
    X_train = np.vstack([X_seq, rng.normal(loc=0.5, scale=1.0, size=(200, len(feat_names))).astype(np.float32)])
    y_train = np.array([1, 0, 0, 0, 0, 0] + [int(i % 2 == 0) for i in range(200)], dtype=np.int32)

    clf = xgb.XGBClassifier(
        n_estimators=50,
        max_depth=4,
        learning_rate=0.08,
        subsample=0.8,
        colsample_bytree=0.7,
        eval_metric="logloss",
        random_state=42,
    )
    clf.fit(X_train, y_train)

    exported = TreeEnsembleModel.from_xgboost(clf, feature_names=feat_names)
    xgb_probs = clf.predict_proba(X_seq)[:, 1]
    xgb_margins = clf.predict(X_seq, output_margin=True)

    for idx, fd in enumerate(feat_dicts):
        prob_json, margin_json, base_logit, contribs = exported.predict_with_contributions(fd)
        assert abs(prob_json - float(xgb_probs[idx])) < 1e-6
        assert abs(margin_json - float(xgb_margins[idx])) < 1e-5
        assert abs((base_logit + sum(contribs)) - margin_json) < 1e-10
        assert math.isfinite(prob_json)


def test_tree_ensemble_validation_properties_and_empty_trees() -> None:
    with pytest.raises(ValueError, match="feature_names cannot be empty"):
        TreeEnsembleModel(version="bad", feature_names=[], base_score=0.0, trees=[])

    # Include an empty tree (skipped) and a leaf-only tree alongside a split tree.
    model = TreeEnsembleModel(
        version="edge",
        feature_names=["a", "b"],
        base_score=0.5,
        trees=[
            [],
            [{"l": 0.25}],
            [
                {"f": 0, "t": 2.0, "y": 1, "n": 2, "m": 1, "v": 0.1},
                {"l": -0.3},
                {"l": 0.4},
            ],
        ],
    )
    assert model.expected_base_log_odds == pytest.approx(0.5 + 0.25 + 0.1)

    prob, margin, base_logit, contribs = model.predict_with_contributions([1.0, 0.0])
    assert base_logit == pytest.approx(model.expected_base_log_odds)
    assert model.predict_margin([1.0, 0.0]) == pytest.approx(margin)
    assert model.predict_proba([1.0, 0.0]) == pytest.approx(prob)
    assert base_logit + sum(contribs) == pytest.approx(margin, abs=1e-12)

    with pytest.raises(KeyError, match="Missing required model feature 'b'"):
        model.predict_with_contributions({"a": 1.0})
    with pytest.raises(ValueError, match="Expected 2 features, got 1"):
        model.predict_with_contributions([1.0])


def test_flatten_xgb_tree_named_features_missing_yes_zero_cover_and_errors() -> None:
    # Named split feature, missing == yes, and zero-cover fallback to simple average.
    xgb_tree = {
        "nodeid": 0,
        "split": "gc_content",
        "split_condition": 0.5,
        "yes": 1,
        "no": 2,
        "missing": 1,
        "cover": 0.0,
        "children": [
            {"nodeid": 1, "leaf": -0.4, "cover": 0.0},
            {"nodeid": 2, "leaf": 0.8, "cover": 0.0},
        ],
    }
    flat = _flatten_xgb_tree(xgb_tree, {"gc_content": 0})
    assert flat[0]["f"] == 0
    assert flat[0]["m"] == flat[0]["y"]
    assert flat[0]["v"] == pytest.approx(0.2)

    # Unknown split feature name raises ValueError.
    bad_split = dict(xgb_tree, split="not_a_feature")
    with pytest.raises(ValueError, match="Unknown split feature"):
        _flatten_xgb_tree(bad_split, {"gc_content": 0})

    # Unexpected missing branch id raises ValueError.
    bad_missing = dict(xgb_tree, missing=99)
    with pytest.raises(ValueError, match="Unexpected missing branch id"):
        _flatten_xgb_tree(bad_missing, {"gc_content": 0})


def test_from_xgboost_raw_booster_and_invalid_base_score() -> None:
    class _StubBooster:
        def __init__(self, base_score: str) -> None:
            self._base_score = base_score

        def save_config(self) -> str:
            return json.dumps({"learner": {"learner_model_param": {"base_score": self._base_score}}})

        def get_dump(self, dump_format: str = "json", with_stats: bool = True) -> list[str]:
            assert dump_format == "json" and with_stats is True
            return [
                json.dumps(
                    {
                        "nodeid": 0,
                        "split": "overall_gc",
                        "split_condition": 0.6,
                        "yes": 1,
                        "no": 2,
                        "missing": 1,
                        "cover": 10.0,
                        "children": [
                            {"nodeid": 1, "leaf": 0.5, "cover": 6.0},
                            {"nodeid": 2, "leaf": -0.5, "cover": 4.0},
                        ],
                    }
                )
            ]

    # Raw booster (no get_booster method) exports cleanly.
    exported = TreeEnsembleModel.from_xgboost(_StubBooster("[0.5]"), feature_names=["overall_gc"])
    assert exported.base_score == pytest.approx(0.0)
    assert exported.predict_margin({"overall_gc": 0.4}) == pytest.approx(0.5)
    assert exported.predict_margin({"overall_gc": float("nan")}) == pytest.approx(0.5)

    # Out-of-range base_score probabilities raise ValueError.
    for bad_bs in ("0.0", "1.0"):
        with pytest.raises(ValueError, match="base_score probability"):
            TreeEnsembleModel.from_xgboost(_StubBooster(bad_bs), feature_names=["overall_gc"])
