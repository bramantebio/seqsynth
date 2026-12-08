"""High-level DNA synthesis success prediction API built on pure-Python tree inference."""

from __future__ import annotations

import importlib.resources
import json
from collections.abc import Sequence
from functools import lru_cache

from seqsynth.analyzer import build_problem_report
from seqsynth.config import DEFAULT_THRESHOLDS, SynthesisThresholds
from seqsynth.datamodel import (
    ContributionDirection,
    FeatureContribution,
    ModelMetadata,
    PredictionResult,
    RiskTier,
)
from seqsynth.features import FEATURE_LABELS, extract_analysis_artifacts
from seqsynth.tree_inference import TreeEnsembleModel


@lru_cache(maxsize=1)
def load_default_model() -> TreeEnsembleModel:
    """Load and cache the default shipped pure-Python JSON synthesis prediction model."""
    model_resource = importlib.resources.files("seqsynth.models").joinpath("default_model.json")
    data = json.loads(model_resource.read_text(encoding="utf-8"))
    return TreeEnsembleModel.from_json_dict(data)


@lru_cache(maxsize=1)
def load_model_metadata() -> ModelMetadata:
    """Load and cache benchmark & provenance metadata for the default shipped model."""
    meta_resource = importlib.resources.files("seqsynth.models").joinpath("model_metadata.json")
    return ModelMetadata.model_validate_json(meta_resource.read_text(encoding="utf-8"))


def _classify_risk_tier(probability: float) -> RiskTier:
    if probability >= 0.70:
        return "low"
    if probability >= 0.40:
        return "moderate"
    return "high"


def _contribution_direction(value: float) -> ContributionDirection:
    if value > 1e-9:
        return "increases_success"
    if value < -1e-9:
        return "increases_risk"
    return "neutral"


def predict_synthesis_success(
    sequence: str,
    *,
    threshold: float = 0.5,
    top_k_factors: int = 5,
    thresholds: SynthesisThresholds | None = None,
    model: TreeEnsembleModel | None = None,
) -> PredictionResult:
    """Predict DNA synthesis success probability, risk tier, key drivers, and lint problems.

    Args:
        sequence: DNA or RNA sequence to evaluate (whitespace stripped; RNA ``U`` mapped to ``T``).
        threshold: Probability cutoff for binary ``success`` classification (default ``0.5``).
        top_k_factors: Maximum number of top feature attributions to include in ``key_factors``.
        thresholds: Optional custom ``SynthesisThresholds`` for heuristic problem linting
            (does not alter ML model features or predicted probability).
        model: Optional custom ``TreeEnsembleModel``; defaults to the shipped JSON ensemble.

    Returns:
        ``PredictionResult`` containing calibrated synthesis success probability, risk tier,
        confidence, exact additive log-odds feature contributions, and the full heuristic
        ``SequenceProblemReport``.
    """
    if not (0.0 <= threshold <= 1.0):
        raise ValueError(f"threshold must be in [0.0, 1.0], got {threshold}")
    if top_k_factors < 0:
        raise ValueError(f"top_k_factors must be >= 0, got {top_k_factors}")

    ensemble = model or load_default_model()

    model_artifacts = extract_analysis_artifacts(sequence, DEFAULT_THRESHOLDS)
    if thresholds is None or thresholds == DEFAULT_THRESHOLDS:
        lint_artifacts = model_artifacts
        lint_thr = DEFAULT_THRESHOLDS
    else:
        lint_artifacts = extract_analysis_artifacts(sequence, thresholds)
        lint_thr = thresholds
    problems = build_problem_report(lint_artifacts, lint_thr)
    prob, raw_logit, base_logit, raw_contribs = ensemble.predict_with_contributions(model_artifacts.features)

    total_abs = sum(abs(c) for c in raw_contribs)
    denom = total_abs if total_abs > 0.0 else 1.0

    all_contribs: list[FeatureContribution] = []
    for feat_name, contrib_val in zip(ensemble.feature_names, raw_contribs, strict=True):
        all_contribs.append(
            FeatureContribution(
                feature=feat_name,
                label=FEATURE_LABELS.get(feat_name, feat_name.replace("_", " ").capitalize()),
                value=float(model_artifacts.features[feat_name]),
                contribution=float(contrib_val),
                direction=_contribution_direction(contrib_val),
                share=float(abs(contrib_val) / denom),
            )
        )

    all_contribs.sort(key=lambda item: (-abs(item.contribution), item.feature))
    key_factors = all_contribs[:top_k_factors] if top_k_factors > 0 else []

    return PredictionResult(
        sequence_length=len(model_artifacts.sequence),
        probability=float(prob),
        success=bool(prob >= threshold),
        threshold=float(threshold),
        risk_tier=_classify_risk_tier(prob),
        confidence=float(abs(2.0 * prob - 1.0)),
        base_log_odds=float(base_logit),
        raw_log_odds=float(raw_logit),
        key_factors=key_factors,
        all_contributions=all_contribs,
        problems=problems,
    )


def predict_batch(
    sequences: Sequence[str],
    *,
    threshold: float = 0.5,
    top_k_factors: int = 5,
    thresholds: SynthesisThresholds | None = None,
    model: TreeEnsembleModel | None = None,
) -> list[PredictionResult]:
    """Predict synthesis success for a batch of DNA/RNA sequences."""
    ensemble = model or load_default_model()
    return [
        predict_synthesis_success(
            seq,
            threshold=threshold,
            top_k_factors=top_k_factors,
            thresholds=thresholds,
            model=ensemble,
        )
        for seq in sequences
    ]
