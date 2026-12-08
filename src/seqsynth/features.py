"""DNA synthesis feature extraction built on ``seqlint``.

Computes deterministic physicochemical, structural, repeat, motif, and complexity
features purely in Python + NumPy with zero ViennaRNA or C-library dependencies.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from seqlint.complexity import (
    calculate_entropy,
    calculate_kmer_linguistic_complexity,
    calculate_lempel_ziv_complexity,
    calculate_linguistic_complexity,
    calculate_z_complexity,
)
from seqlint.config import HairpinConfig, MotifConfig, RepeatConfig
from seqlint.datamodel import HairpinAnalysisResults, MotifResults, RepeatResults
from seqlint.datatypes import DirectRepeat, HairpinMatch, InvertedRepeat, Location, Palindrome, WindowedData
from seqlint.gc_content import at_skew, base_composition, gc_content, gc_skew, range_based_gc_swing
from seqlint.hairpin import analyze_local_hairpins
from seqlint.melting_temp import calculate_tm, range_based_tm_swing, sliding_tm
from seqlint.motifs import analyze_motifs
from seqlint.repeats import analyze_repeats, gather_unique_repeats_in_range
from seqlint.utils import merge_overlapping_windows

from seqsynth.config import DEFAULT_THRESHOLDS, SynthesisThresholds, normalize_sequence

#: Human-readable labels for extracted features (used in PredictionResult.key_factors).
FEATURE_LABELS: dict[str, str] = {
    "construct_length": "Construct length (bp)",
    "log_construct_length": "Log construct length",
    "overall_gc": "Overall GC content",
    "gc_distance_from_50": "GC deviation from 50%",
    "gc_skew": "Overall GC skew",
    "at_skew": "Overall AT skew",
    "gc_content_5prime": "5' terminal GC content (60 bp)",
    "gc_content_3prime": "3' terminal GC content (60 bp)",
    "gc_5p_3p_diff": "5' vs 3' terminal GC difference",
    "max_gc_20bp": "Max local GC content (20 bp)",
    "min_gc_20bp": "Min local GC content (20 bp)",
    "median_gc_20bp": "Median local GC content (20 bp)",
    "mad_gc_20bp": "GC variability MAD (20 bp)",
    "high_gc_fraction_20bp": "Fraction of extreme high-GC windows (20 bp)",
    "low_gc_fraction_20bp": "Fraction of extreme low-GC windows (20 bp)",
    "high_gc_terminal_fraction": "Terminal extreme high-GC fraction",
    "low_gc_terminal_fraction": "Terminal extreme low-GC fraction",
    "max_gc_100bp": "Max regional GC content (100 bp)",
    "min_gc_100bp": "Min regional GC content (100 bp)",
    "median_gc_100bp": "Median regional GC content (100 bp)",
    "mad_gc_100bp": "Regional GC variability MAD (100 bp)",
    "high_gc_fraction_100bp": "Fraction of high-GC windows (100 bp)",
    "low_gc_fraction_100bp": "Fraction of low-GC windows (100 bp)",
    "max_gc_change_100bp": "Max GC swing across 100 bp",
    "gc_changes_fraction_100bp": "Fraction of high GC-swing regions",
    "overall_tm": "Overall melting temperature (°C)",
    "tm_5prime": "5' terminal Tm (°C)",
    "tm_3prime": "3' terminal Tm (°C)",
    "highest_tm_20bp": "Max 20 bp window Tm (°C)",
    "lowest_tm_20bp": "Min 20 bp window Tm (°C)",
    "tm_range_20bp": "20 bp window Tm range (°C)",
    "median_tm_20bp": "Median 20 bp window Tm (°C)",
    "high_tm_fraction": "Fraction of high-Tm windows (20 bp)",
    "low_tm_fraction": "Fraction of low-Tm windows (20 bp)",
    "high_tm_terminal_fraction": "Terminal high-Tm window fraction",
    "low_tm_terminal_fraction": "Terminal low-Tm window fraction",
    "max_tm_change_100bp": "Max Tm swing across 100 bp (°C)",
    "tm_changes_fraction_100bp": "Fraction of high Tm-swing regions",
    "hairpin_count": "Total stable hairpins",
    "hairpin_density": "Stable hairpins per kb",
    "longest_hairpin_stem": "Longest hairpin stem (bp)",
    "min_hairpin_delta_g": "Most stable hairpin ΔG (kcal/mol)",
    "mean_hairpin_delta_g": "Mean hairpin ΔG (kcal/mol)",
    "min_window_delta_g_per_nt": "Worst local folding ΔG/nt",
    "strong_hairpin_count": "Strong hairpins (ΔG <= -6 kcal/mol)",
    "severe_hairpin_count": "Severe hairpins (ΔG <= -10 kcal/mol)",
    "strong_hairpin_density": "Strong hairpins per kb",
    "gc_richest_hairpin_gc": "GC-richest hairpin GC content",
    "long_stem_hairpin_count": "Long-stem hairpins (>=10 bp stem)",
    "terminal_hairpin_count": "Terminal hairpins (first/last 60 bp)",
    "hairpin_coverage": "Sequence fraction in hairpins",
    "strong_hairpin_coverage": "Sequence fraction in strong hairpins",
    "terminal_hairpin_coverage": "Terminal fraction in hairpins",
    "g_quadruplex_count": "G-quadruplex count",
    "g_quadruplex_density": "G-quadruplexes per kb",
    "i_motif_count": "i-motif count",
    "i_motif_density": "i-motifs per kb",
    "polyA_fraction": "Poly-A homopolymer coverage",
    "polyT_fraction": "Poly-T homopolymer coverage",
    "polyC_fraction": "Poly-C homopolymer coverage",
    "polyG_fraction": "Poly-G homopolymer coverage",
    "homopolymer_fraction": "Total homopolymer coverage",
    "max_polyA_length": "Longest poly-A run (bp)",
    "max_polyT_length": "Longest poly-T run (bp)",
    "max_polyC_length": "Longest poly-C run (bp)",
    "max_polyG_length": "Longest poly-G run (bp)",
    "max_homopolymer_length": "Longest homopolymer run (bp)",
    "short_tandem_repeat_fraction": "Short tandem repeat coverage",
    "max_str_length": "Longest short tandem repeat (bp)",
    "max_str_repeats": "Max short tandem repeat copy number",
    "max_repeat_length": "Longest repeat (bp)",
    "max_direct_repeat_length": "Longest direct repeat (bp)",
    "max_inverted_repeat_length": "Longest inverted repeat (bp)",
    "max_palindrome_length": "Longest palindrome (bp)",
    "most_abundant_repeat_count": "Most abundant direct repeat copy count",
    "most_abundant_repeat_length": "Most abundant direct repeat length (bp)",
    "palindrome_count_per_kb": "Palindromes per kb",
    "palindrome_coverage": "Sequence fraction in palindromes",
    "tandem_repeat_count_per_kb": "Tandem repeats per kb",
    "tandem_repeat_coverage": "Sequence fraction in tandem repeats",
    "max_tandem_repeat_length": "Longest tandem repeat (bp)",
    "terminal_repeat_count": "Terminal repeats count",
    "terminal_repeat_coverage": "Terminal repeat coverage",
    "max_terminal_repeat_length": "Longest terminal repeat (bp)",
    "repeat_density_70bp": "High repeat-density 70 bp windows",
    "repeat_density_500bp": "High repeat-density 500 bp windows",
    "total_repeat_density": "Total repeat sequence coverage",
    "max_repeat_coverage": "Dominant single-repeat coverage",
    "repeat_9mer_metric": "9-mer repeat complexity score",
    "repeat_bin_8_10_count": "8–10 bp repeat count",
    "repeat_bin_11_15_count": "11–15 bp repeat count",
    "repeat_bin_16_20_count": "16–20 bp repeat count",
    "repeat_bin_21_30_count": "21–30 bp repeat count",
    "repeat_bin_31_50_count": "31–50 bp repeat count",
    "repeat_bin_50_plus_count": "50+ bp repeat count",
    "repeat_bin_8_10_ratio": "8–10 bp repeat normalized density",
    "repeat_bin_11_15_ratio": "11–15 bp repeat normalized density",
    "repeat_bin_16_20_ratio": "16–20 bp repeat normalized density",
    "repeat_bin_21_30_ratio": "21–30 bp repeat normalized density",
    "repeat_bin_31_50_ratio": "31–50 bp repeat normalized density",
    "repeat_bin_50_plus_ratio": "50+ bp repeat normalized density",
    "linguistic_complexity": "Global linguistic complexity",
    "kmer_linguistic_complexity": "Global 4-mer linguistic complexity",
    "shannon_entropy": "Global Shannon entropy (bits)",
    "lempel_ziv_complexity": "Lempel-Ziv complexity",
    "z_complexity": "Global Z-complexity",
    "base_frequency_variance": "Global base composition variance",
    "kmer_complexity_20bp_min": "Min 20 bp 4-mer complexity",
    "kmer_complexity_20bp_median": "Median 20 bp 4-mer complexity",
    "kmer_complexity_20bp_mad": "20 bp 4-mer complexity MAD",
    "shannon_20bp_min": "Min 20 bp Shannon entropy",
    "shannon_20bp_median": "Median 20 bp Shannon entropy",
    "shannon_20bp_mad": "20 bp Shannon entropy MAD",
    "low_complexity_fraction_20bp": "Fraction of low-complexity 20 bp windows",
    "kmer_complexity_100bp_min": "Min 100 bp 4-mer complexity",
    "kmer_complexity_100bp_median": "Median 100 bp 4-mer complexity",
    "kmer_complexity_100bp_mad": "100 bp 4-mer complexity MAD",
    "shannon_100bp_min": "Min 100 bp Shannon entropy",
    "shannon_100bp_median": "Median 100 bp Shannon entropy",
    "shannon_100bp_mad": "100 bp Shannon entropy MAD",
    "low_complexity_fraction_100bp": "Fraction of low-complexity 100 bp windows",
}


@dataclass(frozen=True)
class AnalysisArtifacts:
    """Intermediate analysis outputs shared between feature extraction and problem linting."""

    sequence: str
    features: dict[str, float]
    gc_20bp: WindowedData[float]
    gc_100bp: WindowedData[float]
    gc_swing_100bp: WindowedData[float]
    tm_20bp: WindowedData[float]
    tm_swing_100bp: WindowedData[float]
    hairpins: HairpinAnalysisResults
    motifs: MotifResults
    repeats: RepeatResults
    high_repeat_70bp: list[Location]
    high_repeat_500bp: list[Location]
    dominant_repeats: list[tuple[str, float]]
    low_complexity_100bp: list[tuple[Location, float]]


def _median_and_mad(values: list[float]) -> tuple[float, float, float, float]:
    """Return ``(min, max, median, mad)`` for a list of floats (zeros if empty)."""
    if not values:
        return 0.0, 0.0, 0.0, 0.0
    arr = np.asarray(values, dtype=np.float64)
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    return float(np.min(arr)), float(np.max(arr)), med, mad


def _rolling_kmer_complexity(seq: str, window: int, k: int = 4) -> list[float]:
    """O(N) rolling k-mer linguistic complexity over all windows of size ``window``."""
    n = len(seq)
    if n < window or window < k:
        return []
    max_possible = min(1 << (2 * k), window - k + 1)
    counts: dict[str, int] = {}
    unique = 0
    for i in range(window - k + 1):
        km = seq[i : i + k]
        c = counts.get(km, 0)
        counts[km] = c + 1
        if c == 0:
            unique += 1

    out: list[float] = [unique / max_possible]
    for start in range(1, n - window + 1):
        old_km = seq[start - 1 : start - 1 + k]
        c_old = counts[old_km]
        if c_old == 1:
            del counts[old_km]
            unique -= 1
        else:
            counts[old_km] = c_old - 1

        new_start = start + window - k
        new_km = seq[new_start : new_start + k]
        c_new = counts.get(new_km, 0)
        counts[new_km] = c_new + 1
        if c_new == 0:
            unique += 1
        out.append(unique / max_possible)
    return out


def _rolling_shannon_and_var(seq: str, window: int) -> tuple[list[float], list[float]]:
    """O(N) rolling Shannon entropy (bits) and normalized base-frequency variance."""
    n = len(seq)
    if n < window or window <= 0:
        return [], []

    counts = [0, 0, 0, 0]
    bmap = {"A": 0, "C": 1, "G": 2, "T": 3}
    for ch in seq[:window]:
        counts[bmap[ch]] += 1

    inv_w = 1.0 / window
    # Precompute -p * log2(p) for counts 0..window
    ent_lut = [0.0] + [-(c * inv_w) * math.log2(c * inv_w) for c in range(1, window + 1)]

    def _stats() -> tuple[float, float]:
        ent = ent_lut[counts[0]] + ent_lut[counts[1]] + ent_lut[counts[2]] + ent_lut[counts[3]]
        # Variance of 4 base frequencies around mean 0.25: sum((f - 0.25)^2) / 4
        p0 = counts[0] * inv_w - 0.25
        p1 = counts[1] * inv_w - 0.25
        p2 = counts[2] * inv_w - 0.25
        p3 = counts[3] * inv_w - 0.25
        var = 0.25 * (p0 * p0 + p1 * p1 + p2 * p2 + p3 * p3)
        return ent, var

    shannon_vals: list[float] = []
    var_vals: list[float] = []
    e0, v0 = _stats()
    shannon_vals.append(e0)
    var_vals.append(v0)

    for start in range(1, n - window + 1):
        counts[bmap[seq[start - 1]]] -= 1
        counts[bmap[seq[start + window - 1]]] += 1
        ei, vi = _stats()
        shannon_vals.append(ei)
        var_vals.append(vi)

    return shannon_vals, var_vals


def _compute_repeat_9mer_metric(
    seq_len: int,
    direct_repeats: list[DirectRepeat],
    inverted_repeats: list[InvertedRepeat],
    palindromes: list[Palindrome],
) -> float:
    """Halper et al. (2020) normalized 9-mer repeat score across all repeat classes."""
    if seq_len == 0:
        return 0.0
    total = 0
    for dr in direct_repeats:
        if dr.length >= 9:
            total += 9 * (dr.length - 8) * len(dr.locations)
    for ir in inverted_repeats:
        if ir.length >= 9:
            total += 9 * (ir.length - 8) * len(ir.location_pairs)
    for pal in palindromes:
        if pal.length >= 9:
            total += 9 * (pal.length - 8)
    return total / float(seq_len)


def _window_density_hits(
    mask: npt.NDArray[np.bool_], window_size: int, threshold: float
) -> tuple[float, list[Location]]:
    """Return ``(fraction_of_windows_above_threshold, hit_locations)`` for a boolean mask."""
    n = int(mask.shape[0])
    if n < window_size:
        return 0.0, []
    cumsum = np.empty(n + 1, dtype=np.int32)
    cumsum[0] = 0
    np.cumsum(mask, out=cumsum[1:])
    window_sums = cumsum[window_size:] - cumsum[:-window_size]
    hits = np.flatnonzero(window_sums >= threshold * window_size)
    total_windows = n - window_size + 1
    locs = [Location(start=int(i), end=int(i) + window_size) for i in hits]
    return float(len(hits)) / float(total_windows), locs


def _hairpin_mask_coverage(hairpins: list[HairpinMatch], seq_len: int) -> float:
    """Return fraction of sequence bases covered by ``hairpins``."""
    if not hairpins or seq_len <= 0:
        return 0.0
    mask = np.zeros(seq_len, dtype=bool)
    for hp in hairpins:
        start = max(0, hp.location.start)
        end = min(seq_len, hp.location.end)
        if end > start:
            mask[start:end] = True
    return float(np.sum(mask)) / float(seq_len)


def _hairpin_terminal_coverage(hairpins: list[HairpinMatch], seq_len: int, term_len: int) -> float:
    """Return fraction of 5' and 3' terminal regions covered by ``hairpins``."""
    if not hairpins or seq_len <= 0:
        return 0.0
    mask = np.zeros(seq_len, dtype=bool)
    for hp in hairpins:
        start = max(0, hp.location.start)
        end = min(seq_len, hp.location.end)
        if end > start:
            mask[start:end] = True
    if seq_len <= 2 * term_len:
        return float(np.sum(mask)) / float(seq_len)
    covered = int(np.sum(mask[:term_len])) + int(np.sum(mask[seq_len - term_len :]))
    return float(covered) / float(2 * term_len)


def _calculate_repeat_dominance(
    direct_repeats: list[DirectRepeat],
    inverted_repeats: list[InvertedRepeat],
    palindromes: list[Palindrome],
    seq_len: int,
    threshold: float,
) -> tuple[float, list[tuple[str, float]]]:
    """Return ``(max_single_pattern_coverage, dominant_patterns_above_threshold)``."""
    if seq_len <= 0:
        return 0.0, []
    pattern_locs: dict[str, list[Location]] = {}
    for dr in direct_repeats:
        pattern_locs.setdefault(dr.repeat_sequence, []).extend(dr.locations)
    for ir in inverted_repeats:
        bucket = pattern_locs.setdefault(ir.repeat_sequence, [])
        for loc1, loc2 in ir.location_pairs:
            bucket.append(loc1)
            bucket.append(loc2)
    for pal in palindromes:
        pattern_locs.setdefault(pal.palindrome_sequence, []).append(pal.location)

    if not pattern_locs:
        return 0.0, []

    max_cov = 0.0
    dominant: list[tuple[str, float]] = []
    for pat, locs in pattern_locs.items():
        merged = merge_overlapping_windows(locs)
        cov = sum(loc.end - loc.start for loc in merged) / float(seq_len)
        if cov > max_cov:
            max_cov = cov
        if cov >= threshold:
            dominant.append((pat, cov))
    dominant.sort(key=lambda item: item[1], reverse=True)
    return max_cov, dominant


def extract_analysis_artifacts(
    sequence: str,
    thresholds: SynthesisThresholds | None = None,
) -> AnalysisArtifacts:
    """Run all ``seqlint`` analyses once and return features + raw artifacts."""
    seq = normalize_sequence(sequence)
    thr = thresholds or DEFAULT_THRESHOLDS
    n = len(seq)
    seq_kb = n / 1000.0
    term_len = min(thr.terminal_region_length, n)

    features: dict[str, float] = {
        "construct_length": float(n),
        "log_construct_length": math.log1p(n),
    }

    # --- 1. GC Content ---
    overall_gc = float(gc_content(seq))
    gc_5p = float(gc_content(seq[:term_len]))
    gc_3p = float(gc_content(seq[n - term_len :]))
    w20 = min(20, n)
    w100 = min(100, n)
    gc_20bp = gc_content(seq, window=w20, step=1)
    gc_100bp = gc_content(seq, window=w100, step=1)
    if n >= 20:
        sub_w = max(4, int(w100 * 0.2))
        gc_swing_100bp = range_based_gc_swing(seq, parent_window=w100, subwindow=sub_w)
    else:
        gc_swing_100bp = WindowedData[float](items=[])

    vals_20 = [item.value for item in gc_20bp.items]
    vals_100 = [item.value for item in gc_100bp.items]
    min_gc_20, max_gc_20, med_gc_20, mad_gc_20 = _median_and_mad(vals_20)
    min_gc_100, max_gc_100, med_gc_100, mad_gc_100 = _median_and_mad(vals_100)

    n_win_20 = max(1, len(gc_20bp.items))
    n_win_100 = max(1, len(gc_100bp.items))
    high_gc_20 = sum(1 for item in gc_20bp.items if item.value > thr.very_high_gc_threshold)
    low_gc_20 = sum(1 for item in gc_20bp.items if item.value < thr.very_low_gc_threshold)
    high_gc_100 = sum(1 for item in gc_100bp.items if item.value > thr.high_gc_threshold)
    low_gc_100 = sum(1 for item in gc_100bp.items if item.value < thr.low_gc_threshold)

    term_gc_items = [
        item for item in gc_20bp.items if item.location.start < term_len or item.location.end > n - term_len
    ]
    n_term_gc = max(1, len(term_gc_items))
    high_gc_term = sum(1 for item in term_gc_items if item.value > thr.very_high_gc_threshold)
    low_gc_term = sum(1 for item in term_gc_items if item.value < thr.very_low_gc_threshold)

    swing_gc_vals = [abs(item.value) for item in gc_swing_100bp.items]
    max_gc_change_100 = max(swing_gc_vals, default=0.0)
    gc_changes_frac = (
        sum(1 for v in swing_gc_vals if v > thr.gc_swing_threshold) / float(len(swing_gc_vals))
        if swing_gc_vals
        else 0.0
    )

    features.update(
        {
            "overall_gc": overall_gc,
            "gc_distance_from_50": abs(overall_gc - 0.5),
            "gc_skew": float(gc_skew(seq)),
            "at_skew": float(at_skew(seq)),
            "gc_content_5prime": gc_5p,
            "gc_content_3prime": gc_3p,
            "gc_5p_3p_diff": gc_5p - gc_3p,
            "max_gc_20bp": max_gc_20,
            "min_gc_20bp": min_gc_20,
            "median_gc_20bp": med_gc_20,
            "mad_gc_20bp": mad_gc_20,
            "high_gc_fraction_20bp": high_gc_20 / float(n_win_20),
            "low_gc_fraction_20bp": low_gc_20 / float(n_win_20),
            "high_gc_terminal_fraction": high_gc_term / float(n_term_gc),
            "low_gc_terminal_fraction": low_gc_term / float(n_term_gc),
            "max_gc_100bp": max_gc_100,
            "min_gc_100bp": min_gc_100,
            "median_gc_100bp": med_gc_100,
            "mad_gc_100bp": mad_gc_100,
            "high_gc_fraction_100bp": high_gc_100 / float(n_win_100),
            "low_gc_fraction_100bp": low_gc_100 / float(n_win_100),
            "max_gc_change_100bp": max_gc_change_100,
            "gc_changes_fraction_100bp": gc_changes_frac,
        }
    )

    # --- 2. Melting Temperature (SantaLucia / Owczarzy) ---
    if n >= 2:
        overall_tm = float(calculate_tm(seq))
        tm_5p = float(calculate_tm(seq[: max(2, term_len)]))
        tm_3p = float(calculate_tm(seq[n - max(2, term_len) :]))
        tm_20bp = sliding_tm(seq, window=w20, step=1)
        if n >= 20:
            tm_sub_w = max(4, int(w100 * 0.2))
            tm_swing_100bp = range_based_tm_swing(seq, parent_window=w100, subwindow=tm_sub_w)
        else:
            tm_swing_100bp = WindowedData[float](items=[])
    else:
        overall_tm = 0.0
        tm_5p = 0.0
        tm_3p = 0.0
        tm_20bp = WindowedData[float](items=[])
        tm_swing_100bp = WindowedData[float](items=[])

    tm_vals = [item.value for item in tm_20bp.items]
    min_tm, max_tm, med_tm, _ = _median_and_mad(tm_vals)
    n_tm_win = max(1, len(tm_20bp.items))
    high_tm = sum(1 for item in tm_20bp.items if item.value > thr.max_allowed_tm)
    low_tm = sum(1 for item in tm_20bp.items if item.value < thr.min_allowed_tm)

    term_tm_items = [
        item for item in tm_20bp.items if item.location.start < term_len or item.location.end > n - term_len
    ]
    n_term_tm = max(1, len(term_tm_items))
    high_tm_term = sum(1 for item in term_tm_items if item.value > thr.max_allowed_tm)
    low_tm_term = sum(1 for item in term_tm_items if item.value < thr.min_allowed_tm)

    tm_swing_vals = [abs(item.value) for item in tm_swing_100bp.items]
    max_tm_change_100 = max(tm_swing_vals, default=0.0)
    tm_changes_frac = (
        sum(1 for v in tm_swing_vals if v > thr.max_tm_swing) / float(len(tm_swing_vals)) if tm_swing_vals else 0.0
    )

    features.update(
        {
            "overall_tm": overall_tm,
            "tm_5prime": tm_5p,
            "tm_3prime": tm_3p,
            "highest_tm_20bp": max_tm,
            "lowest_tm_20bp": min_tm,
            "tm_range_20bp": max_tm - min_tm,
            "median_tm_20bp": med_tm,
            "high_tm_fraction": high_tm / float(n_tm_win),
            "low_tm_fraction": low_tm / float(n_tm_win),
            "high_tm_terminal_fraction": high_tm_term / float(n_term_tm),
            "low_tm_terminal_fraction": low_tm_term / float(n_term_tm),
            "max_tm_change_100bp": max_tm_change_100,
            "tm_changes_fraction_100bp": tm_changes_frac,
        }
    )

    # --- 3. Thermodynamic Hairpins (SantaLucia / Hicks) ---
    hp_results = analyze_local_hairpins(
        seq,
        HairpinConfig(
            window_size=100,
            min_hairpin_length=10,
            min_stem_length=4,
            min_loop_length=3,
            max_loop_length=12,
            max_delta_g=0.0,
        ),
    )
    all_hps = hp_results.all_hairpins
    strong_hps = [hp for hp in all_hps if hp.delta_g <= thr.hairpin_warning_delta_g]
    severe_hps = [hp for hp in all_hps if hp.delta_g <= thr.hairpin_error_delta_g]
    long_stem_hps = [hp for hp in all_hps if hp.stem_length >= thr.hairpin_long_stem_bp]
    term_hps = [hp for hp in all_hps if hp.location.start < term_len or hp.location.end > n - term_len]
    mean_dg = sum(hp.delta_g for hp in all_hps) / float(len(all_hps)) if all_hps else 0.0
    min_dg_per_nt = min(
        (fold.energy / float(len(fold.sequence)) for fold in hp_results.local_folds if fold.sequence),
        default=0.0,
    )
    gc_richest = hp_results.gc_richest_hairpin

    features.update(
        {
            "hairpin_count": float(len(all_hps)),
            "hairpin_density": len(all_hps) / seq_kb,
            "longest_hairpin_stem": float(hp_results.longest_hairpin_stem),
            "min_hairpin_delta_g": float(hp_results.min_delta_g),
            "mean_hairpin_delta_g": float(mean_dg),
            "min_window_delta_g_per_nt": float(min_dg_per_nt),
            "strong_hairpin_count": float(len(strong_hps)),
            "severe_hairpin_count": float(len(severe_hps)),
            "strong_hairpin_density": len(strong_hps) / seq_kb,
            "gc_richest_hairpin_gc": float(gc_richest.gc_content) if gc_richest is not None else 0.0,
            "long_stem_hairpin_count": float(len(long_stem_hps)),
            "terminal_hairpin_count": float(len(term_hps)),
            "hairpin_coverage": _hairpin_mask_coverage(all_hps, n),
            "strong_hairpin_coverage": _hairpin_mask_coverage(strong_hps, n),
            "terminal_hairpin_coverage": _hairpin_terminal_coverage(term_hps, n, term_len),
        }
    )

    # --- 4. Motifs (G4, i-motifs, homopolymers, STRs) ---
    motif_results = analyze_motifs(
        seq,
        MotifConfig(min_homopolymer_length=thr.min_homopolymer_length, motif_length=2, min_repeats=3),
    )
    g4s = motif_results.g_quadruplexes or []
    imotifs = motif_results.i_motifs or []
    homos = motif_results.homopolymer_runs or {"A": [], "T": [], "C": [], "G": []}
    strs = motif_results.short_tandem_repeats or []
    all_homos = [m for runs in homos.values() for m in runs]

    def _motif_cov(matches: list[Location]) -> float:
        if not matches:
            return 0.0
        merged = merge_overlapping_windows(matches)
        return sum(loc.end - loc.start for loc in merged) / float(n)

    features.update(
        {
            "g_quadruplex_count": float(len(g4s)),
            "g_quadruplex_density": len(g4s) / seq_kb,
            "i_motif_count": float(len(imotifs)),
            "i_motif_density": len(imotifs) / seq_kb,
            "polyA_fraction": _motif_cov([m.location for m in homos.get("A", [])]),
            "polyT_fraction": _motif_cov([m.location for m in homos.get("T", [])]),
            "polyC_fraction": _motif_cov([m.location for m in homos.get("C", [])]),
            "polyG_fraction": _motif_cov([m.location for m in homos.get("G", [])]),
            "homopolymer_fraction": _motif_cov([m.location for m in all_homos]),
            "max_polyA_length": float(max((m.end - m.start for m in homos.get("A", [])), default=0)),
            "max_polyT_length": float(max((m.end - m.start for m in homos.get("T", [])), default=0)),
            "max_polyC_length": float(max((m.end - m.start for m in homos.get("C", [])), default=0)),
            "max_polyG_length": float(max((m.end - m.start for m in homos.get("G", [])), default=0)),
            "max_homopolymer_length": float(max((m.end - m.start for m in all_homos), default=0)),
            "short_tandem_repeat_fraction": _motif_cov([m.location for m in strs]),
            "max_str_length": float(max((m.end - m.start for m in strs), default=0)),
            "max_str_repeats": float(max((m.repeats for m in strs), default=0)),
        }
    )

    # --- 5. Repeats (direct, inverted, palindromic, tandem, terminal) ---
    rep_results = analyze_repeats(
        seq,
        RepeatConfig(
            min_repeat_length=thr.min_repeat_length,
            tandem_max_gap=5,
            terminal_length=thr.terminal_region_length,
            find_maximal=True,
        ),
    )
    direct_reps = rep_results.direct_repeats or []
    inverted_reps = rep_results.inverted_repeats or []
    palindromes = rep_results.palindromes or []
    tandem_reps = rep_results.tandem_repeats or []
    terminal_reps = rep_results.terminal_repeats or []

    max_dr = max((r.length for r in direct_reps), default=0)
    max_ir = max((r.length for r in inverted_reps), default=0)
    max_pal = max((p.length for p in palindromes), default=0)
    max_rep = max(max_dr, max_ir, max_pal)

    if direct_reps:
        most_abundant = max(direct_reps, key=lambda r: (len(r.locations), r.length))
        abundant_cnt = len(most_abundant.locations)
        abundant_len = most_abundant.length
    else:
        abundant_cnt = 0
        abundant_len = 0

    _, _, all_rep_locs = gather_unique_repeats_in_range(
        direct_reps, inverted_reps, palindromes, min_len=thr.min_repeat_length, max_len=n, seq_len=n
    )
    rep_mask = np.zeros(n, dtype=bool)
    for loc in all_rep_locs:
        s_i = max(0, loc.start)
        e_i = min(n, loc.end)
        if e_i > s_i:
            rep_mask[s_i:e_i] = True

    total_rep_density = float(np.sum(rep_mask)) / float(n)
    rep_dens_70, high_rep_70 = _window_density_hits(rep_mask, 70, thr.high_density_threshold_70bp)
    rep_dens_500, high_rep_500 = _window_density_hits(rep_mask, 500, thr.high_density_threshold_500bp)
    max_rep_cov, dominant_reps = _calculate_repeat_dominance(
        direct_reps, inverted_reps, palindromes, n, thr.dominant_repeat_threshold
    )

    pal_cov = _motif_cov([p.location for p in palindromes])
    tandem_cov = _motif_cov([loc for r in tandem_reps for loc in r.locations])
    term_rep_locs = [loc for r in terminal_reps for loc in r.locations]
    term_rep_mask = np.zeros(n, dtype=bool)
    for loc in term_rep_locs:
        term_rep_mask[max(0, loc.start) : min(n, loc.end)] = True
    term_denom = min(2 * term_len, n)
    if n <= 2 * term_len:
        term_rep_cov = float(np.sum(term_rep_mask)) / float(n)
    else:
        term_rep_cov = float(np.sum(term_rep_mask[:term_len]) + np.sum(term_rep_mask[n - term_len :])) / float(
            term_denom
        )

    bins = [
        ("8_10", 8, 10),
        ("11_15", 11, 15),
        ("16_20", 16, 20),
        ("21_30", 21, 30),
        ("31_50", 31, 50),
        ("50_plus", 51, max(51, n)),
    ]
    bin_feats: dict[str, float] = {}
    for label, b_min, b_max in bins:
        ratio, count, _ = gather_unique_repeats_in_range(
            direct_reps, inverted_reps, palindromes, min_len=b_min, max_len=b_max, seq_len=n
        )
        bin_feats[f"repeat_bin_{label}_count"] = float(count)
        bin_feats[f"repeat_bin_{label}_ratio"] = float(ratio)

    features.update(
        {
            "max_repeat_length": float(max_rep),
            "max_direct_repeat_length": float(max_dr),
            "max_inverted_repeat_length": float(max_ir),
            "max_palindrome_length": float(max_pal),
            "most_abundant_repeat_count": float(abundant_cnt),
            "most_abundant_repeat_length": float(abundant_len),
            "palindrome_count_per_kb": len(palindromes) / seq_kb,
            "palindrome_coverage": pal_cov,
            "tandem_repeat_count_per_kb": len(tandem_reps) / seq_kb,
            "tandem_repeat_coverage": tandem_cov,
            "max_tandem_repeat_length": float(max((r.length for r in tandem_reps), default=0)),
            "terminal_repeat_count": float(len(terminal_reps)),
            "terminal_repeat_coverage": term_rep_cov,
            "max_terminal_repeat_length": float(max((r.length for r in terminal_reps), default=0)),
            "repeat_density_70bp": rep_dens_70,
            "repeat_density_500bp": rep_dens_500,
            "total_repeat_density": total_rep_density,
            "max_repeat_coverage": max_rep_cov,
            "repeat_9mer_metric": _compute_repeat_9mer_metric(n, direct_reps, inverted_reps, palindromes),
            **bin_feats,
        }
    )

    # --- 6. Sequence Complexity ---
    comp_k = min(4, n)
    global_ling = float(calculate_linguistic_complexity(seq))
    global_kmer = float(calculate_kmer_linguistic_complexity(seq, k=comp_k))
    global_shannon = float(calculate_entropy(seq))
    global_lz = float(calculate_lempel_ziv_complexity(seq))
    global_z = float(calculate_z_complexity(seq))
    base_comp = base_composition(seq)
    global_freq_var = float(np.var([base_comp["A"], base_comp["C"], base_comp["G"], base_comp["T"]]))

    kmer_20 = _rolling_kmer_complexity(seq, w20, k=comp_k)
    shan_20, var_20 = _rolling_shannon_and_var(seq, w20)
    kmer_100 = _rolling_kmer_complexity(seq, w100, k=comp_k)
    shan_100, var_100 = _rolling_shannon_and_var(seq, w100)

    k20_min, _, k20_med, k20_mad = _median_and_mad(kmer_20)
    s20_min, _, s20_med, s20_mad = _median_and_mad(shan_20)
    k100_min, _, k100_med, k100_mad = _median_and_mad(kmer_100)
    s100_min, _, s100_med, s100_mad = _median_and_mad(shan_100)

    low_comp_20_hits = sum(
        1
        for kc, fv in zip(kmer_20, var_20, strict=True)
        if kc < thr.low_complexity_threshold or fv > thr.frequency_variance_threshold
    )
    low_comp_100_regions: list[tuple[Location, float]] = []
    for idx, (kc, fv) in enumerate(zip(kmer_100, var_100, strict=True)):
        if kc < thr.low_complexity_threshold or fv > thr.frequency_variance_threshold:
            low_comp_100_regions.append((Location(start=idx, end=idx + w100), kc))

    features.update(
        {
            "linguistic_complexity": global_ling,
            "kmer_linguistic_complexity": global_kmer,
            "shannon_entropy": global_shannon,
            "lempel_ziv_complexity": global_lz,
            "z_complexity": global_z,
            "base_frequency_variance": global_freq_var,
            "kmer_complexity_20bp_min": k20_min,
            "kmer_complexity_20bp_median": k20_med,
            "kmer_complexity_20bp_mad": k20_mad,
            "shannon_20bp_min": s20_min,
            "shannon_20bp_median": s20_med,
            "shannon_20bp_mad": s20_mad,
            "low_complexity_fraction_20bp": low_comp_20_hits / float(max(1, len(kmer_20))),
            "kmer_complexity_100bp_min": k100_min,
            "kmer_complexity_100bp_median": k100_med,
            "kmer_complexity_100bp_mad": k100_mad,
            "shannon_100bp_min": s100_min,
            "shannon_100bp_median": s100_med,
            "shannon_100bp_mad": s100_mad,
            "low_complexity_fraction_100bp": len(low_comp_100_regions) / float(max(1, len(kmer_100))),
        }
    )

    return AnalysisArtifacts(
        sequence=seq,
        features=features,
        gc_20bp=gc_20bp,
        gc_100bp=gc_100bp,
        gc_swing_100bp=gc_swing_100bp,
        tm_20bp=tm_20bp,
        tm_swing_100bp=tm_swing_100bp,
        hairpins=hp_results,
        motifs=motif_results,
        repeats=rep_results,
        high_repeat_70bp=high_rep_70,
        high_repeat_500bp=high_rep_500,
        dominant_repeats=dominant_reps,
        low_complexity_100bp=low_comp_100_regions,
    )


def extract_features(
    sequence: str,
    thresholds: SynthesisThresholds | None = None,
) -> dict[str, float]:
    """Extract the full dictionary of numeric synthesis features for ``sequence``."""
    return extract_analysis_artifacts(sequence, thresholds).features
