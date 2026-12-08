"""Heuristic DNA synthesis problem analyzer (``analyze_sequence``).

Flags localized and global synthesis risk regions across GC content, GC swings,
melting temperature, homopolymers, G-quadruplexes, i-motifs, short tandem repeats,
long/dense/dominant repeats, stable hairpins, and low-complexity stretches.
"""

from __future__ import annotations

from collections import Counter

from seqlint.datatypes import Location, WindowedValue

from seqsynth.config import DEFAULT_THRESHOLDS, SynthesisThresholds
from seqsynth.datamodel import ProblemCategory, ProblemRegion, SequenceProblemReport, Severity
from seqsynth.features import AnalysisArtifacts, extract_analysis_artifacts


def _merge_flagged_windows(
    items: list[WindowedValue[float]],
    take_max: bool = True,
) -> list[tuple[int, int, float]]:
    """Merge overlapping/adjacent flagged windows into contiguous ``(start, end, extreme_val)`` spans."""
    if not items:
        return []
    ordered = sorted(items, key=lambda w: (w.location.start, w.location.end))
    merged: list[tuple[int, int, float]] = []
    cur_start = ordered[0].location.start
    cur_end = ordered[0].location.end
    cur_val = ordered[0].value
    for item in ordered[1:]:
        if item.location.start <= cur_end:
            cur_end = max(cur_end, item.location.end)
            cur_val = max(cur_val, item.value) if take_max else min(cur_val, item.value)
        else:
            merged.append((cur_start, cur_end, cur_val))
            cur_start = item.location.start
            cur_end = item.location.end
            cur_val = item.value
    merged.append((cur_start, cur_end, cur_val))
    return merged


def _merge_locations(locations: list[Location]) -> list[tuple[int, int]]:
    """Merge overlapping/adjacent ``Location`` intervals into contiguous spans."""
    if not locations:
        return []
    ordered = sorted(locations, key=lambda loc: (loc.start, loc.end))
    merged: list[tuple[int, int]] = []
    cur_s, cur_e = ordered[0].start, ordered[0].end
    for loc in ordered[1:]:
        if loc.start <= cur_e:
            cur_e = max(cur_e, loc.end)
        else:
            merged.append((cur_s, cur_e))
            cur_s, cur_e = loc.start, loc.end
    merged.append((cur_s, cur_e))
    return merged


def build_problem_report(
    artifacts: AnalysisArtifacts,
    thresholds: SynthesisThresholds | None = None,
) -> SequenceProblemReport:
    """Construct a structured ``SequenceProblemReport`` from precomputed ``AnalysisArtifacts``."""
    thr = thresholds or DEFAULT_THRESHOLDS
    n = len(artifacts.sequence)
    f = artifacts.features
    problems: list[ProblemRegion] = []

    def add(
        category: ProblemCategory,
        code: str,
        severity: Severity,
        start: int,
        end: int,
        value: float | None,
        message: str,
    ) -> None:
        problems.append(
            ProblemRegion(
                category=category,
                code=code,
                severity=severity,
                start=max(0, start),
                end=min(n, max(start, end)),
                value=round(value, 4) if value is not None else None,
                message=message,
            )
        )

    # --- 1. GC Content & Swings ---
    overall_gc = f["overall_gc"]
    if overall_gc > thr.high_gc_threshold:
        sev: Severity = "error" if overall_gc >= thr.very_high_gc_threshold else "warning"
        add(
            "gc",
            "overall_high_gc",
            sev,
            0,
            n,
            overall_gc,
            f"Overall GC content is {overall_gc:.1%} (above {thr.high_gc_threshold:.0%} threshold).",
        )
    elif overall_gc < thr.low_gc_threshold:
        sev = "error" if overall_gc <= thr.very_low_gc_threshold else "warning"
        add(
            "gc",
            "overall_low_gc",
            sev,
            0,
            n,
            overall_gc,
            f"Overall GC content is {overall_gc:.1%} (below {thr.low_gc_threshold:.0%} threshold).",
        )

    high_gc_100 = [w for w in artifacts.gc_100bp.items if w.value > thr.high_gc_threshold]
    for s, e, val in _merge_flagged_windows(high_gc_100, take_max=True):
        sev = "error" if val >= thr.very_high_gc_threshold else "warning"
        add(
            "gc",
            "high_gc_region",
            sev,
            s,
            e,
            val,
            f"High GC region ({s}–{e} bp): peak 100 bp GC content {val:.1%} exceeds {thr.high_gc_threshold:.0%}.",
        )

    low_gc_100 = [w for w in artifacts.gc_100bp.items if w.value < thr.low_gc_threshold]
    for s, e, val in _merge_flagged_windows(low_gc_100, take_max=False):
        sev = "error" if val <= thr.very_low_gc_threshold else "warning"
        add(
            "gc",
            "low_gc_region",
            sev,
            s,
            e,
            val,
            f"Low GC region ({s}–{e} bp): minimum 100 bp GC content {val:.1%} is below {thr.low_gc_threshold:.0%}.",
        )

    high_gc_20 = [w for w in artifacts.gc_20bp.items if w.value > thr.very_high_gc_threshold]
    for s, e, val in _merge_flagged_windows(high_gc_20, take_max=True):
        add(
            "gc",
            "extreme_high_gc_20bp",
            "warning",
            s,
            e,
            val,
            f"Extreme local GC spike ({s}–{e} bp): 20 bp GC reaches {val:.1%}.",
        )

    low_gc_20 = [w for w in artifacts.gc_20bp.items if w.value < thr.very_low_gc_threshold]
    for s, e, val in _merge_flagged_windows(low_gc_20, take_max=False):
        add(
            "gc",
            "extreme_low_gc_20bp",
            "warning",
            s,
            e,
            val,
            f"Extreme local AT-rich stretch ({s}–{e} bp): 20 bp GC drops to {val:.1%}.",
        )

    gc_swings = [w for w in artifacts.gc_swing_100bp.items if abs(w.value) > thr.gc_swing_threshold]
    for s, e, val in _merge_flagged_windows(gc_swings, take_max=True):
        add(
            "gc",
            "gc_swing",
            "warning",
            s,
            e,
            val,
            f"Abrupt GC content swing ({s}–{e} bp): {val:.1%} change across adjacent 20 bp subwindows.",
        )

    # --- 2. Melting Temperature ---
    high_tm = [w for w in artifacts.tm_20bp.items if w.value > thr.max_allowed_tm]
    for s, e, val in _merge_flagged_windows(high_tm, take_max=True):
        sev = "error" if val > thr.max_allowed_tm + 10.0 else "warning"
        add(
            "tm",
            "high_tm_region",
            sev,
            s,
            e,
            val,
            f"High melting temperature region ({s}–{e} bp): 20 bp Tm reaches {val:.1f} °C (max {thr.max_allowed_tm:.0f} °C).",
        )

    low_tm = [w for w in artifacts.tm_20bp.items if w.value < thr.min_allowed_tm]
    for s, e, val in _merge_flagged_windows(low_tm, take_max=False):
        sev = "error" if val < thr.min_allowed_tm - 10.0 else "warning"
        add(
            "tm",
            "low_tm_region",
            sev,
            s,
            e,
            val,
            f"Low melting temperature region ({s}–{e} bp): 20 bp Tm drops to {val:.1f} °C (min {thr.min_allowed_tm:.0f} °C).",
        )

    tm_swings = [w for w in artifacts.tm_swing_100bp.items if abs(w.value) > thr.max_tm_swing]
    for s, e, val in _merge_flagged_windows(tm_swings, take_max=True):
        add(
            "tm",
            "tm_swing",
            "warning",
            s,
            e,
            val,
            f"Sharp Tm transition ({s}–{e} bp): {val:.1f} °C swing exceeds {thr.max_tm_swing:.0f} °C threshold.",
        )

    # --- 3. Stable Hairpins ---
    strong_hps = [
        hp
        for hp in artifacts.hairpins.all_hairpins
        if hp.delta_g <= thr.hairpin_warning_delta_g or hp.stem_length >= thr.hairpin_long_stem_bp
    ]
    # Keep non-redundant strongest hairpins sorted by ΔG
    strong_hps.sort(key=lambda h: (h.delta_g, -h.stem_length, h.location.start))
    seen_hp_spans: list[tuple[int, int]] = []
    for hp in strong_hps:
        s, e = hp.location.start, hp.location.end
        # Skip nested/heavily overlapping weaker hairpins already reported
        if any(s >= prev_s and e <= prev_e for prev_s, prev_e in seen_hp_spans):
            continue
        seen_hp_spans.append((s, e))
        sev = "error" if hp.delta_g <= thr.hairpin_error_delta_g else "warning"
        add(
            "hairpin",
            "stable_hairpin",
            sev,
            s,
            e,
            hp.delta_g,
            f"Stable DNA hairpin ({s}–{e} bp): {hp.stem_length} bp stem, {hp.loop_length} nt loop, ΔG = {hp.delta_g:.2f} kcal/mol.",
        )

    # --- 4. Motifs (Homopolymers, G4, i-motifs, STRs) ---
    homos = artifacts.motifs.homopolymer_runs or {}
    for base, runs in homos.items():
        for run in runs:
            run_len = run.end - run.start
            if run_len >= thr.homopolymer_warning_length:
                sev = "error" if run_len >= thr.homopolymer_error_length else "warning"
                add(
                    "motif",
                    "homopolymer",
                    sev,
                    run.start,
                    run.end,
                    float(run_len),
                    f"Poly-{base} homopolymer run ({run.start}–{run.end} bp): {run_len} consecutive {base} bases.",
                )

    for g4 in artifacts.motifs.g_quadruplexes or []:
        add(
            "motif",
            "g_quadruplex",
            "error",
            g4.start,
            g4.end,
            float(g4.end - g4.start),
            f"G-quadruplex motif ({g4.start}–{g4.end} bp, {g4.end - g4.start} bp): prone to polymerase stalling.",
        )

    for im in artifacts.motifs.i_motifs or []:
        add(
            "motif",
            "i_motif",
            "warning",
            im.start,
            im.end,
            float(im.end - im.start),
            f"C-rich i-motif ({im.start}–{im.end} bp, {im.end - im.start} bp): secondary structure risk.",
        )

    for str_match in artifacts.motifs.short_tandem_repeats or []:
        str_len = str_match.end - str_match.start
        if str_len >= 12 or str_match.repeats >= 5:
            sev = "error" if str_len >= 20 else "warning"
            add(
                "motif",
                "short_tandem_repeat",
                sev,
                str_match.start,
                str_match.end,
                float(str_len),
                f"Short tandem repeat ({str_match.start}–{str_match.end} bp): {str_match.repeats}x '{str_match.motif}' ({str_len} bp).",
            )

    # --- 5. Repeats ---
    if f["total_repeat_density"] >= thr.total_repeat_density_threshold:
        add(
            "repeat",
            "high_total_repeat_density",
            "error",
            0,
            n,
            f["total_repeat_density"],
            f"Total repeat coverage is {f['total_repeat_density']:.1%} (exceeds {thr.total_repeat_density_threshold:.0%} synthesis limit).",
        )

    for pat, cov in artifacts.dominant_repeats[:3]:
        add(
            "repeat",
            "dominant_repeat",
            "error",
            0,
            n,
            cov,
            f"Dominant repeat pattern ('{pat[:24]}{'...' if len(pat) > 24 else ''}') covers {cov:.1%} of the construct.",
        )

    for s, e in _merge_locations(artifacts.high_repeat_70bp):
        add(
            "repeat",
            "high_repeat_density_70bp",
            "warning",
            s,
            e,
            thr.high_density_threshold_70bp,
            f"Dense local repeat cluster ({s}–{e} bp): >= {thr.high_density_threshold_70bp:.0%} repeat coverage across 70 bp.",
        )

    for s, e in _merge_locations(artifacts.high_repeat_500bp):
        add(
            "repeat",
            "high_repeat_density_500bp",
            "error",
            s,
            e,
            thr.high_density_threshold_500bp,
            f"Dense regional repeat cluster ({s}–{e} bp): >= {thr.high_density_threshold_500bp:.0%} repeat coverage across 500 bp.",
        )

    for dr in artifacts.repeats.direct_repeats or []:
        if dr.length >= thr.max_repeat_length_warning:
            sev = "error" if dr.length >= thr.max_repeat_length_error else "warning"
            first_loc = dr.locations[0]
            add(
                "repeat",
                "long_direct_repeat",
                sev,
                first_loc.start,
                first_loc.end,
                float(dr.length),
                f"Long direct repeat ({dr.length} bp, {len(dr.locations)} copies; first at {first_loc.start}–{first_loc.end} bp).",
            )

    for ir in artifacts.repeats.inverted_repeats or []:
        if ir.length >= thr.max_repeat_length_warning:
            sev = "error" if ir.length >= thr.max_repeat_length_error else "warning"
            first_loc = ir.location_pairs[0][0]
            add(
                "repeat",
                "long_inverted_repeat",
                sev,
                first_loc.start,
                first_loc.end,
                float(ir.length),
                f"Long inverted repeat ({ir.length} bp, {len(ir.location_pairs)} pair(s); first arm at {first_loc.start}–{first_loc.end} bp).",
            )

    # --- 6. Low Complexity ---
    if artifacts.low_complexity_100bp:
        lc_windows = [WindowedValue(location=loc, value=val) for loc, val in artifacts.low_complexity_100bp]
        for s, e, val in _merge_flagged_windows(lc_windows, take_max=False):
            sev = "error" if val < 0.35 else "warning"
            add(
                "complexity",
                "low_complexity_region",
                sev,
                s,
                e,
                val,
                f"Low sequence complexity region ({s}–{e} bp): 4-mer linguistic complexity drops to {val:.2f}.",
            )

    # Sort deterministically: errors first, then warnings, then by coordinate
    sev_order = {"error": 0, "warning": 1, "info": 2}
    problems.sort(key=lambda p: (sev_order[p.severity], p.start, p.end, p.code))

    counts = Counter(p.category for p in problems)
    error_count = sum(1 for p in problems if p.severity == "error")
    warning_count = sum(1 for p in problems if p.severity == "warning")

    return SequenceProblemReport(
        sequence_length=n,
        problems=problems,
        error_count=error_count,
        warning_count=warning_count,
        has_problems=len(problems) > 0,
        summary_by_category=dict(sorted(counts.items())),
        features=f,
    )


def analyze_sequence(
    sequence: str,
    thresholds: SynthesisThresholds | None = None,
) -> SequenceProblemReport:
    """Analyze a DNA/RNA sequence for heuristic synthesis problems and return a structured report."""
    artifacts = extract_analysis_artifacts(sequence, thresholds)
    return build_problem_report(artifacts, thresholds)
