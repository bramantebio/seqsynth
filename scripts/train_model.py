"""Reproducible, leak-free XGBoost training and pure-Python JSON export for seqsynth.

Methodology (strictly zero train/test leakage):
1. Load deduplicated sequences from ``data/training_data_combined.csv`` (generated
   via ``scripts/fetch_training_data.py``).
2. Extract ``seqlint`` physicochemical, hairpin, repeat, motif, and
   complexity features for every sequence.
3. Split 80% train / 20% stratified hold-out FIRST (``random_state=42``). The 20%
   hold-out set is locked away and never used for feature selection or tuning.
4. Perform feature pruning and hyperparameter tuning strictly inside 5-fold
   stratified cross-validation on the 80% training split ONLY (feature ranking
   is recomputed inside every training fold).
5. Fit the final selected pipeline once on the 80% training split, evaluate ONCE
   on the untouched 20% hold-out set, verify exact float32 parity (< 1e-6) against
   the exported pure-Python JSON tree ensemble, and save:
   - ``src/seqsynth/models/default_model.json``
   - ``src/seqsynth/models/model_metadata.json``
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from xgboost import XGBClassifier

from seqsynth import __version__
from seqsynth.datamodel import ModelMetadata, ModelMetrics
from seqsynth.features import extract_features
from seqsynth.tree_inference import TreeEnsembleModel


def _extract_one(seq: str) -> dict[str, float]:
    return extract_features(seq)


def load_or_extract_feature_matrix(
    dataset_csv: Path,
    cache_path: Path | None = None,
    force_extract: bool = False,
) -> tuple[list[str], list[str], np.ndarray, np.ndarray]:
    """Load sequences and extract (or read cached) ``seqlint`` feature matrix."""
    if cache_path is not None and cache_path.exists() and not force_extract:
        with cache_path.open("r", encoding="utf-8") as fh:
            cached = json.load(fh)
        return (
            cached["sequences"],
            cached["feature_names"],
            np.asarray(cached["X"], dtype=np.float32),
            np.asarray(cached["y"], dtype=np.int32),
        )

    sequences: list[str] = []
    labels: list[int] = []
    with dataset_csv.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            sequences.append(row["sequence"].strip().upper())
            labels.append(1 if row["success"].strip().lower() in ("true", "1") else 0)

    t0 = time.perf_counter()
    workers = max(1, min(os.cpu_count() or 1, 8))
    print(f"Extracting seqlint features for {len(sequences)} sequences using {workers} workers...")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        feature_dicts = list(pool.map(_extract_one, sequences, chunksize=32))
    elapsed = time.perf_counter() - t0
    print(f"Feature extraction completed in {elapsed:.1f}s ({elapsed / len(sequences) * 1000:.1f} ms/seq wall).")

    feature_names = sorted(feature_dicts[0].keys())
    X = np.array([[fd[name] for name in feature_names] for fd in feature_dicts], dtype=np.float32)
    y = np.array(labels, dtype=np.int32)

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with cache_path.open("w", encoding="utf-8") as fh:
            json.dump(
                {
                    "sequences": sequences,
                    "feature_names": feature_names,
                    "X": X.tolist(),
                    "y": y.tolist(),
                },
                fh,
            )

    return sequences, feature_names, X, y


def compute_binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    """Compute ROC-AUC, PR-AUC, F1, Accuracy, and Brier score."""
    y_pred = (y_prob >= threshold).astype(np.int32)
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "f1": float(f1_score(y_true, y_pred)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "brier": float(brier_score_loss(y_true, y_prob)),
    }


def _select_top_k_indices(X_tr: np.ndarray, y_tr: np.ndarray, top_k: int, random_state: int) -> np.ndarray:
    """Rank features strictly on ``(X_tr, y_tr)`` using regularized XGBoost gain importance."""
    if top_k >= X_tr.shape[1]:
        return np.arange(X_tr.shape[1], dtype=np.int64)
    selector = XGBClassifier(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.7,
        min_child_weight=5,
        reg_lambda=3.0,
        eval_metric="logloss",
        random_state=random_state,
        n_jobs=4,
    )
    selector.fit(X_tr, y_tr)
    # Use gain importance from booster for stable feature ranking
    booster = selector.get_booster()
    scores = booster.get_score(importance_type="total_gain")
    ranked = np.zeros(X_tr.shape[1], dtype=np.float64)
    for key, val in scores.items():
        if key.startswith("f") and key[1:].isdigit():
            ranked[int(key[1:])] = float(val)
    top_indices = np.argsort(-ranked, kind="mergesort")[:top_k]
    return np.sort(top_indices)


def evaluate_config_cv(
    X_train: np.ndarray,
    y_train: np.ndarray,
    top_k: int,
    params: dict[str, Any],
    random_state: int,
    n_splits: int = 5,
) -> tuple[dict[str, float], np.ndarray]:
    """Run leak-free 5-fold stratified CV (with fold-internal feature selection)."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    oof_probs = np.zeros(len(y_train), dtype=np.float64)
    fold_metrics: list[dict[str, float]] = []

    for fold_idx, (tr_idx, val_idx) in enumerate(skf.split(X_train, y_train)):
        X_tr, y_tr = X_train[tr_idx], y_train[tr_idx]
        X_val, y_val = X_train[val_idx], y_train[val_idx]

        sel_idx = _select_top_k_indices(X_tr, y_tr, top_k=top_k, random_state=random_state + fold_idx)
        clf = XGBClassifier(
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=4,
            **params,
        )
        clf.fit(X_tr[:, sel_idx], y_tr)
        probs = clf.predict_proba(X_val[:, sel_idx])[:, 1]
        oof_probs[val_idx] = probs
        fold_metrics.append(compute_binary_metrics(y_val, probs))

    mean_metrics = {
        key: float(np.mean([fm[key] for fm in fold_metrics]))
        for key in ("roc_auc", "pr_auc", "f1", "accuracy", "brier")
    }
    return mean_metrics, oof_probs


def main() -> None:
    parser = argparse.ArgumentParser(description="Train seqsynth XGBoost model and export pure-Python JSON.")
    parser.add_argument("--data-csv", type=Path, default=Path("data/training_data_combined.csv"))
    parser.add_argument("--cache-json", type=Path, default=Path("data/feature_matrix_cache.json"))
    parser.add_argument("--force-extract", action="store_true")
    parser.add_argument("--output-model", type=Path, default=Path("src/seqsynth/models/default_model.json"))
    parser.add_argument("--output-meta", type=Path, default=Path("src/seqsynth/models/model_metadata.json"))
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    _, feature_names, X, y = load_or_extract_feature_matrix(
        args.data_csv,
        cache_path=args.cache_json,
        force_extract=args.force_extract,
    )
    print(
        f"Dataset loaded: n={len(y)} (pos={int(np.sum(y))}, neg={int(len(y) - np.sum(y))}), raw_features={X.shape[1]}"
    )

    # 1. Lock away untouched 20% stratified hold-out split FIRST (zero leakage)
    X_train, X_holdout, y_train, y_holdout = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=args.random_state,
    )
    print(f"Split: train={len(y_train)}, untouched_holdout={len(y_holdout)}")

    # 2. Compact, well-regularized candidate search strictly inside 5-fold CV on X_train
    #    (sized so exported JSON stays cleanly in the ~50-200 KB sweet spot)
    candidates: list[tuple[int, dict[str, Any]]] = [
        (
            35,
            {
                "n_estimators": 140,
                "max_depth": 4,
                "learning_rate": 0.05,
                "subsample": 0.8,
                "colsample_bytree": 0.75,
                "min_child_weight": 5,
                "gamma": 0.2,
                "reg_alpha": 0.1,
                "reg_lambda": 3.0,
            },
        ),
        (
            45,
            {
                "n_estimators": 160,
                "max_depth": 4,
                "learning_rate": 0.045,
                "subsample": 0.8,
                "colsample_bytree": 0.7,
                "min_child_weight": 4,
                "gamma": 0.15,
                "reg_alpha": 0.1,
                "reg_lambda": 2.5,
            },
        ),
        (
            45,
            {
                "n_estimators": 120,
                "max_depth": 5,
                "learning_rate": 0.05,
                "subsample": 0.8,
                "colsample_bytree": 0.7,
                "min_child_weight": 5,
                "gamma": 0.2,
                "reg_alpha": 0.1,
                "reg_lambda": 3.0,
            },
        ),
        (
            60,
            {
                "n_estimators": 160,
                "max_depth": 4,
                "learning_rate": 0.05,
                "subsample": 0.8,
                "colsample_bytree": 0.65,
                "min_child_weight": 4,
                "gamma": 0.1,
                "reg_alpha": 0.05,
                "reg_lambda": 2.0,
            },
        ),
        (
            60,
            {
                "n_estimators": 180,
                "max_depth": 3,
                "learning_rate": 0.06,
                "subsample": 0.8,
                "colsample_bytree": 0.7,
                "min_child_weight": 3,
                "gamma": 0.1,
                "reg_alpha": 0.1,
                "reg_lambda": 2.0,
            },
        ),
        (
            len(feature_names),
            {
                "n_estimators": 160,
                "max_depth": 4,
                "learning_rate": 0.05,
                "subsample": 0.8,
                "colsample_bytree": 0.6,
                "min_child_weight": 4,
                "gamma": 0.15,
                "reg_alpha": 0.1,
                "reg_lambda": 2.5,
            },
        ),
    ]

    best_score = -1.0
    best_k = 45
    best_params: dict[str, Any] = {}
    best_cv_metrics: dict[str, float] = {}

    print("\n--- 5-Fold Stratified CV on 80% Train Split (fold-internal feature selection) ---")
    for idx, (top_k, params) in enumerate(candidates, 1):
        cv_m, _ = evaluate_config_cv(X_train, y_train, top_k=top_k, params=params, random_state=args.random_state)
        print(
            f"Candidate {idx}: top_k={top_k:3d} depth={params['max_depth']} trees={params['n_estimators']:3d} "
            f"| ROC-AUC={cv_m['roc_auc']:.4f} PR-AUC={cv_m['pr_auc']:.4f} "
            f"F1={cv_m['f1']:.4f} Acc={cv_m['accuracy']:.4f} Brier={cv_m['brier']:.4f}"
        )
        # Select by weighted CV composite score (ROC-AUC minus 0.05 * Brier penalty)
        composite = cv_m["roc_auc"] - 0.05 * cv_m["brier"]
        if composite > best_score:
            best_score = composite
            best_k = top_k
            best_params = params
            best_cv_metrics = cv_m

    print(f"\nSelected config: top_k={best_k}, params={best_params}")
    print(f"5-Fold CV metrics: {best_cv_metrics}")

    # 3. Fit final feature selector + model ONCE on the full 80% training split
    sel_indices = _select_top_k_indices(X_train, y_train, top_k=best_k, random_state=args.random_state)
    selected_features = [feature_names[i] for i in sel_indices]

    final_clf = XGBClassifier(
        eval_metric="logloss",
        random_state=args.random_state,
        n_jobs=4,
        **best_params,
    )
    final_clf.fit(X_train[:, sel_indices], y_train)

    # 4. Evaluate ONCE on the untouched 20% hold-out test set
    holdout_probs_xgb = final_clf.predict_proba(X_holdout[:, sel_indices])[:, 1]
    holdout_metrics = compute_binary_metrics(y_holdout, holdout_probs_xgb)
    print("\n--- Untouched 20% Hold-Out Evaluation (evaluated ONCE) ---")
    print(
        f"Hold-out: ROC-AUC={holdout_metrics['roc_auc']:.4f} PR-AUC={holdout_metrics['pr_auc']:.4f} "
        f"F1={holdout_metrics['f1']:.4f} Acc={holdout_metrics['accuracy']:.4f} Brier={holdout_metrics['brier']:.4f}"
    )

    metrics_model = ModelMetrics(
        cv_roc_auc=round(best_cv_metrics["roc_auc"], 6),
        cv_pr_auc=round(best_cv_metrics["pr_auc"], 6),
        cv_f1=round(best_cv_metrics["f1"], 6),
        cv_accuracy=round(best_cv_metrics["accuracy"], 6),
        cv_brier=round(best_cv_metrics["brier"], 6),
        holdout_roc_auc=round(holdout_metrics["roc_auc"], 6),
        holdout_pr_auc=round(holdout_metrics["pr_auc"], 6),
        holdout_f1=round(holdout_metrics["f1"], 6),
        holdout_accuracy=round(holdout_metrics["accuracy"], 6),
        holdout_brier=round(holdout_metrics["brier"], 6),
        n_train=int(len(y_train)),
        n_holdout=int(len(y_holdout)),
        n_total=int(len(y)),
        n_features=len(selected_features),
        n_trees=int(best_params["n_estimators"]),
    )

    # 5. Export pure-Python JSON tree ensemble & verify exact parity (< 1e-6)
    json_model = TreeEnsembleModel.from_xgboost(
        final_clf,
        feature_names=selected_features,
        metrics=metrics_model.model_dump(),
        version=__version__,
    )
    json_model.save(args.output_model)
    reloaded = TreeEnsembleModel.load(args.output_model)

    max_prob_err = 0.0
    max_additivity_err = 0.0
    for row_idx in range(len(X_holdout)):
        row_vec = [float(v) for v in X_holdout[row_idx, sel_indices]]
        prob_json, margin_json, base_logit, contribs = reloaded.predict_with_contributions(row_vec)
        prob_err = abs(prob_json - float(holdout_probs_xgb[row_idx]))
        add_err = abs((base_logit + sum(contribs)) - margin_json)
        if prob_err > max_prob_err:
            max_prob_err = prob_err
        if add_err > max_additivity_err:
            max_additivity_err = add_err

    model_size_kb = args.output_model.stat().st_size / 1024.0
    print(f"\nExported JSON model: {args.output_model} ({model_size_kb:.1f} KB)")
    print(f"Parity check on {len(X_holdout)} hold-out rows: max |prob_json - prob_xgb| = {max_prob_err:.3e}")
    print(f"Attribution additivity check: max |(base + sum(contribs)) - margin| = {max_additivity_err:.3e}")
    assert max_prob_err < 1e-6, f"Parity check failed: {max_prob_err}"
    assert max_additivity_err < 1e-6, f"Additivity check failed: {max_additivity_err}"

    # 6. Write model_metadata.json
    metadata = ModelMetadata(
        model_version=__version__,
        feature_names=selected_features,
        metrics=metrics_model,
        datasets=[
            "Halper, Hossain & Salis (2020), ACS Synthetic Biology 9(7):1563-1571 (sb9b00460_si_002.xlsx)",
            "Zheng et al. (2023), Science China Life Sciences 66(7):1615-1625 (S-index 1101 dataset)",
        ],
        split_strategy=(
            f"80% train / 20% stratified hold-out (random_state={args.random_state}); "
            "5-fold stratified CV with fold-internal feature selection on train split only"
        ),
        random_state=args.random_state,
        hyperparameters={k: v for k, v in best_params.items()},
    )
    args.output_meta.parent.mkdir(parents=True, exist_ok=True)
    args.output_meta.write_text(metadata.model_dump_json(indent=2) + "\n", encoding="utf-8")
    print(f"Wrote metadata: {args.output_meta}")


if __name__ == "__main__":
    main()
