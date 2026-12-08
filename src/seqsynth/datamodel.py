"""Pydantic result and metadata models for seqsynth."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Severity = Literal["info", "warning", "error"]
RiskTier = Literal["low", "moderate", "high"]
ProblemCategory = Literal["gc", "tm", "hairpin", "repeat", "motif", "complexity"]
ContributionDirection = Literal["increases_success", "increases_risk", "neutral"]


class ProblemRegion(BaseModel):
    """A localized or global sequence feature flagged as a DNA synthesis risk."""

    category: ProblemCategory
    code: str = Field(description="Machine-readable rule code (e.g. 'high_gc_region', 'homopolymer')")
    severity: Severity
    start: int = Field(ge=0, description="0-based inclusive start coordinate")
    end: int = Field(ge=0, description="0-based exclusive end coordinate")
    value: float | None = Field(default=None, description="Measured metric value for this region")
    message: str = Field(description="Human-readable explanation of the synthesis issue")


class SequenceProblemReport(BaseModel):
    """Structured heuristic synthesis-problem lint report returned by ``analyze_sequence``."""

    sequence_length: int
    problems: list[ProblemRegion] = Field(default_factory=list)
    error_count: int = 0
    warning_count: int = 0
    has_problems: bool = False
    summary_by_category: dict[str, int] = Field(default_factory=dict)
    features: dict[str, float] = Field(
        default_factory=dict,
        description="Full numeric feature dictionary computed during sequence analysis",
    )


class FeatureContribution(BaseModel):
    """Per-feature additive log-odds contribution (Saabas / TreePath attribution)."""

    feature: str = Field(description="Internal model feature name")
    label: str = Field(description="Human-readable feature description")
    value: float = Field(description="Extracted feature value for this sequence")
    contribution: float = Field(
        description="Signed log-odds contribution (+ increases synthesis success, - increases failure risk)"
    )
    direction: ContributionDirection
    share: float = Field(ge=0.0, le=1.0, description="Fraction of total absolute log-odds attribution")


class ModelMetrics(BaseModel):
    """Cross-validation and untouched hold-out evaluation benchmarks for a trained model."""

    cv_roc_auc: float
    cv_pr_auc: float
    cv_f1: float
    cv_accuracy: float
    cv_brier: float
    holdout_roc_auc: float
    holdout_pr_auc: float
    holdout_f1: float
    holdout_accuracy: float
    holdout_brier: float
    n_train: int
    n_holdout: int
    n_total: int
    n_features: int
    n_trees: int


class ModelMetadata(BaseModel):
    """Provenance, feature list, and honest benchmark metadata for the shipped model."""

    model_version: str
    feature_names: list[str]
    metrics: ModelMetrics
    datasets: list[str]
    split_strategy: str
    random_state: int
    hyperparameters: dict[str, float | int | str]


class PredictionResult(BaseModel):
    """Synthesis success prediction with risk tier, additive feature attributions, and lint problems."""

    sequence_length: int
    probability: float = Field(ge=0.0, le=1.0, description="Predicted probability of synthesis success")
    success: bool = Field(description="Whether probability >= threshold")
    threshold: float = Field(description="Decision threshold used for binary classification")
    risk_tier: RiskTier = Field(description="Risk tier: 'low' (>=0.70), 'moderate' (0.40-0.70), 'high' (<0.40)")
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Distance from the 0.5 decision boundary scaled to [0, 1] (|2p - 1|)",
    )
    base_log_odds: float = Field(description="Model baseline expected log-odds across the training distribution")
    raw_log_odds: float = Field(description="Predicted raw log-odds (base_log_odds + sum of feature contributions)")
    key_factors: list[FeatureContribution] = Field(
        default_factory=list,
        description="Top contributing features ranked by |contribution| descending",
    )
    all_contributions: list[FeatureContribution] = Field(
        default_factory=list,
        description="Complete additive log-odds contributions across all model features",
    )
    problems: SequenceProblemReport = Field(description="Heuristic synthesis problem report for this sequence")
