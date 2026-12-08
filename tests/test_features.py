"""Unit tests for DNA synthesis feature extraction."""

from __future__ import annotations

import math

import pytest

from seqsynth import FEATURE_LABELS, extract_features, load_default_model, normalize_sequence
from seqsynth.features import (
    _calculate_repeat_dominance,
    _compute_repeat_9mer_metric,
    _hairpin_mask_coverage,
    _hairpin_terminal_coverage,
    _median_and_mad,
    _rolling_kmer_complexity,
    _rolling_shannon_and_var,
    _window_density_hits,
)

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


def test_normalize_sequence_variants_and_errors() -> None:
    assert normalize_sequence("  acgu\nACGT ") == "ACGTACGT"
    with pytest.raises(ValueError, match="empty"):
        normalize_sequence("   ")
    with pytest.raises(ValueError, match="unsupported"):
        normalize_sequence("ACGTNXYZ")
    with pytest.raises(TypeError):
        normalize_sequence(123)  # type: ignore[arg-type]


def test_extract_features_determinism_and_completeness() -> None:
    f1 = extract_features(CLEAN_EGFP)
    f2 = extract_features(CLEAN_EGFP.lower())
    f3 = extract_features(CLEAN_EGFP.replace("T", "U"))

    assert f1 == f2 == f3
    assert len(f1) >= 100
    assert all(math.isfinite(val) for val in f1.values())
    assert set(f1.keys()).issubset(set(FEATURE_LABELS.keys()))

    model = load_default_model()
    assert set(model.feature_names).issubset(set(f1.keys()))


@pytest.mark.parametrize(
    "seq",
    [
        "A",
        "ACGT",
        "ACGTTGCATGCA",
        "G" * 30,
        "A" * 50,
        "GCGCGCGCGCGCGCGCGCGC" * 4,
    ],
)
def test_extract_features_edge_cases_short_and_extreme(seq: str) -> None:
    feats = extract_features(seq)
    assert feats["construct_length"] == float(len(seq))
    assert all(math.isfinite(v) for v in feats.values())


def test_biophysical_feature_signals() -> None:
    # High GC
    high_gc = extract_features("GCGCGGCGCGCGCCGC" * 10)
    assert high_gc["overall_gc"] == 1.0
    assert high_gc["high_gc_fraction_100bp"] == 1.0
    assert high_gc["high_tm_fraction"] > 0.9

    # Poly-A homopolymer
    poly_a = extract_features("ACGTACGT" * 10 + "A" * 25 + "TGCATGCA" * 10)
    assert poly_a["max_polyA_length"] >= 25.0
    assert poly_a["max_homopolymer_length"] >= 25.0
    assert poly_a["polyA_fraction"] > 0.1

    # Strong stem-loop hairpin (14 bp GC stem + 4 nt loop)
    hp_seq = "ATCGTAGCATCG" * 5 + "GCGCGCGCGCGCGC" + "AAAA" + "GCGCGCGCGCGCGC" + "CTAGCTAGCTAG" * 5
    hp_feats = extract_features(hp_seq)
    assert hp_feats["hairpin_count"] >= 1.0
    assert hp_feats["longest_hairpin_stem"] >= 14.0
    assert hp_feats["min_hairpin_delta_g"] < -10.0
    assert hp_feats["hairpin_coverage"] > 0.0

    # Heavy tandem repeats
    rep_feats = extract_features("ACGTTGCATGCAACTGGCCA" * 12)
    assert rep_feats["total_repeat_density"] > 0.85
    assert rep_feats["max_repeat_length"] >= 20.0
    assert rep_feats["repeat_9mer_metric"] > 4.0


def test_feature_helper_boundary_conditions() -> None:
    import numpy as np

    assert _median_and_mad([]) == (0.0, 0.0, 0.0, 0.0)
    assert _rolling_kmer_complexity("ACGT", window=10, k=4) == []
    assert _rolling_kmer_complexity("ACGTACGT", window=3, k=4) == []
    assert _rolling_shannon_and_var("ACGT", window=10) == ([], [])
    assert _rolling_shannon_and_var("ACGT", window=0) == ([], [])
    assert _compute_repeat_9mer_metric(0, [], [], []) == 0.0
    assert _calculate_repeat_dominance([], [], [], 0, 0.2) == (0.0, [])
    assert _hairpin_mask_coverage([], 100) == 0.0
    assert _hairpin_mask_coverage([], 0) == 0.0
    assert _hairpin_terminal_coverage([], 100, 60) == 0.0
    assert _hairpin_terminal_coverage([], 0, 60) == 0.0
    frac, locs = _window_density_hits(np.zeros(5, dtype=bool), window_size=10, threshold=0.5)
    assert frac == 0.0
    assert locs == []
