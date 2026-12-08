"""seqsynth: Lightweight, pure-Python DNA synthesis difficulty prediction and sequence linting."""

from seqsynth.analyzer import analyze_sequence
from seqsynth.config import DEFAULT_THRESHOLDS, SynthesisThresholds, normalize_sequence
from seqsynth.datamodel import (
    FeatureContribution,
    ModelMetadata,
    ModelMetrics,
    PredictionResult,
    ProblemRegion,
    SequenceProblemReport,
)
from seqsynth.features import FEATURE_LABELS, extract_features
from seqsynth.predictor import (
    load_default_model,
    load_model_metadata,
    predict_batch,
    predict_synthesis_success,
)
from seqsynth.tree_inference import TreeEnsembleModel, sigmoid

__version__ = "0.1.0"

__all__ = [
    "__version__",
    # Primary entry points
    "predict_synthesis_success",
    "predict_batch",
    "analyze_sequence",
    "extract_features",
    # Model loading & pure-Python inference
    "TreeEnsembleModel",
    "load_default_model",
    "load_model_metadata",
    "sigmoid",
    # Configuration & normalization
    "SynthesisThresholds",
    "DEFAULT_THRESHOLDS",
    "normalize_sequence",
    "FEATURE_LABELS",
    # Result models
    "PredictionResult",
    "FeatureContribution",
    "ProblemRegion",
    "SequenceProblemReport",
    "ModelMetrics",
    "ModelMetadata",
]
