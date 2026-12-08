"""Integration and biological sanity tests for predict_synthesis_success."""

from __future__ import annotations

import pytest

from seqsynth import (
    SynthesisThresholds,
    TreeEnsembleModel,
    load_default_model,
    predict_batch,
    predict_synthesis_success,
    sigmoid,
)
from seqsynth.predictor import _classify_risk_tier

CLEAN_EGFP = (
    "ATGAGCAAAGGTGAAGAACTGTTCACCGGTGTTGTGCCGATCCTGGTTGAACTGGATGGTGACGTTAACGGCCACAAATTCAGCGTTTCT"
    "GGCGAAGGTGAAGGCGATGCGACCTACGGTAAACTGACCCTGAAATTCATCTGCACCACCGGTAAACTGCCGGTTCCGTGGCCGACCCTG"
    "GTTACCACCCTGACCTACGGTGTTCAGTGCTTCAGCCGTTACCCGGACCACATGAAACAGCATGACTTCTTCAAAAGCGCAATGCCGGAA"
    "GGTTACGTTCAGGAACGTACCATCTTCTTCAAAGATGACGGTAACTACAAAACCCGTGCTGAAGTTAAATTCGAAGGTGACACCCTGGTT"
    "AACCGTATCGAACTGAAAGGTATCGACTTCAAAGAAGATGGTAACATCCTGGGCCACAAACTGGAATACAACTACAACAGCCACAACGTT"
    "TACATCACCGCAGACAAACAGAAAAACGGTATCAAAGCTAACTTCAAAATCCGCCACAACATCGAAGATGGTAGCGTTCAGCTGGCGGAC"
    "CACTACCAGCAGAACACCCCGATCGGTGACGGTCCGGTTCTGCTGCCGGACAACCACTACCTGAGCACCCAGAGCGCTCTGAGCAAAGAC"
    "CCGAACGAAAAACGTGACCACATGGTTCTGCTGGAATTCGTTACCGCTGCTGGTATCACCCACGGTATGGATGAACTGTACAAATAA"
)


def test_biological_monotonicity_clean_vs_failure_constructs() -> None:
    clean_res = predict_synthesis_success(CLEAN_EGFP)
    high_gc_res = predict_synthesis_success("GCGCGGCGCGCGCCGCGGCGCGCGCCGCGGCGCGCGCCGC" * 10)
    poly_a_res = predict_synthesis_success(
        CLEAN_EGFP[:200] + ("A" * 30) + ("G" * 20) + ("T" * 30) + CLEAN_EGFP[280:500]
    )
    heavy_repeat_res = predict_synthesis_success("ACGTTGCATGCAACGTTGCATGCAACTGGCCA" * 16)
    strong_hp_res = predict_synthesis_success(
        CLEAN_EGFP[:120]
        + "GCGCGCGCGCGCGCGCGCGCAAAAGCGCGCGCGCGCGCGCGCGC"
        + CLEAN_EGFP[164:300]
        + "CGCGCGCGCGCGCGCGCGCGTTTTCGCGCGCGCGCGCGCGCGCG"
        + CLEAN_EGFP[344:500]
    )

    assert clean_res.probability > 0.85
    assert clean_res.success is True
    assert clean_res.risk_tier == "low"

    for bad_res in (high_gc_res, poly_a_res, heavy_repeat_res, strong_hp_res):
        assert bad_res.probability < 0.30
        assert bad_res.success is False
        assert bad_res.risk_tier == "high"
        assert clean_res.probability - bad_res.probability > 0.55
        assert bad_res.problems.error_count > 0


def test_prediction_result_invariants_and_additivity() -> None:
    res = predict_synthesis_success(CLEAN_EGFP, top_k_factors=6)
    assert res.sequence_length == len(CLEAN_EGFP)
    assert len(res.key_factors) == 6
    assert len(res.all_contributions) == load_default_model().n_features
    assert res.confidence == pytest.approx(abs(2.0 * res.probability - 1.0), abs=1e-12)
    assert sigmoid(res.raw_log_odds) == pytest.approx(res.probability, abs=1e-12)

    # Exact TreePath / Saabas additivity across all features
    reconstructed = res.base_log_odds + sum(c.contribution for c in res.all_contributions)
    assert reconstructed == pytest.approx(res.raw_log_odds, abs=1e-9)

    # Shares sum to 1.0 and key_factors are sorted by |contribution| descending
    assert sum(c.share for c in res.all_contributions) == pytest.approx(1.0, abs=1e-9)
    abs_contribs = [abs(c.contribution) for c in res.key_factors]
    assert abs_contribs == sorted(abs_contribs, reverse=True)


def test_rna_and_lowercase_invariance_and_batch() -> None:
    r_dna = predict_synthesis_success(CLEAN_EGFP)
    r_lower = predict_synthesis_success(CLEAN_EGFP.lower())
    r_rna = predict_synthesis_success(CLEAN_EGFP.replace("T", "U"))

    assert r_dna.probability == pytest.approx(r_lower.probability, abs=1e-12)
    assert r_dna.probability == pytest.approx(r_rna.probability, abs=1e-12)

    batch = predict_batch([CLEAN_EGFP, "GCGCGCGCGC" * 20], threshold=0.6)
    assert len(batch) == 2
    assert batch[0].threshold == 0.6
    assert batch[0].probability > batch[1].probability


def test_invalid_prediction_arguments() -> None:
    with pytest.raises(ValueError, match="threshold"):
        predict_synthesis_success(CLEAN_EGFP, threshold=1.5)
    with pytest.raises(ValueError, match="threshold"):
        predict_synthesis_success(CLEAN_EGFP, threshold=-0.1)
    with pytest.raises(ValueError, match="top_k_factors"):
        predict_synthesis_success(CLEAN_EGFP, top_k_factors=-1)


def test_risk_tiers_zero_contrib_model_and_zero_top_k() -> None:
    assert _classify_risk_tier(0.70) == "low"
    assert _classify_risk_tier(0.699) == "moderate"
    assert _classify_risk_tier(0.40) == "moderate"
    assert _classify_risk_tier(0.399) == "high"

    # Single-leaf constant model: raw_log_odds = 0.2 -> prob ≈ 0.5498 ("moderate"),
    # all feature contributions are 0.0 ("neutral"), and total_abs == 0.0 fallback is hit.
    flat_model = TreeEnsembleModel(
        version="flat-test",
        feature_names=["overall_gc"],
        base_score=0.2,
        trees=[[{"l": 0.0}]],
    )
    res = predict_synthesis_success(CLEAN_EGFP, model=flat_model, top_k_factors=0)
    assert res.risk_tier == "moderate"
    assert res.probability == pytest.approx(sigmoid(0.2), abs=1e-12)
    assert res.key_factors == []
    assert len(res.all_contributions) == 1
    assert res.all_contributions[0].direction == "neutral"
    assert res.all_contributions[0].share == 0.0


def test_custom_thresholds_do_not_alter_ml_prediction() -> None:
    default_res = predict_synthesis_success(CLEAN_EGFP)
    strict_thresholds = SynthesisThresholds(
        high_gc_threshold=0.50,
        very_high_gc_threshold=0.55,
        max_allowed_tm=50.0,
        hairpin_warning_delta_g=-1.0,
        homopolymer_warning_length=4,
        high_density_threshold_70bp=0.10,
    )
    custom_res = predict_synthesis_success(CLEAN_EGFP, thresholds=strict_thresholds)

    # Custom thresholds must affect heuristic linting...
    assert custom_res.problems.error_count + custom_res.problems.warning_count > (
        default_res.problems.error_count + default_res.problems.warning_count
    )
    # ...while leaving ML features, probability, log-odds, and contributions strictly identical.
    assert custom_res.probability == default_res.probability
    assert custom_res.raw_log_odds == default_res.raw_log_odds
    assert custom_res.base_log_odds == default_res.base_log_odds
    assert custom_res.all_contributions == default_res.all_contributions
