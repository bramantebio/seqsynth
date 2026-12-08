"""Unit tests for heuristic DNA synthesis problem linting (analyze_sequence)."""

from __future__ import annotations

from seqlint.datatypes import Location

from seqsynth import SynthesisThresholds, analyze_sequence
from seqsynth.analyzer import _merge_locations


def test_clean_sequence_has_no_errors() -> None:
    egfp = (
        "ATGAGCAAAGGTGAAGAACTGTTCACCGGTGTTGTGCCGATCCTGGTTGAACTGGATGGTGACGTTAACGGCCACAAATTCAGCGTTTCT"
        "GGCGAAGGTGAAGGCGATGCGACCTACGGTAAACTGACCCTGAAATTCATCTGCACCACCGGTAAACTGCCGGTTCCGTGGCCGACCCTG"
        "GTTACCACCCTGACCTACGGTGTTCAGTGCTTCAGCCGTTACCCGGACCACATGAAACAGCATGACTTCTTCAAAAGCGCAATGCCGGAA"
        "GGTTACGTTCAGGAACGTACCATCTTCTTCAAAGATGACGGTAACTACAAAACCCGTGCTGAAGTTAAATTCGAAGGTGACACCCTGGTT"
        "AACCGTATCGAACTGAAAGGTATCGACTTCAAAGAAGATGGTAACATCCTGGGCCACAAACTGGAATACAACTACAACAGCCACAACGTT"
    )
    report = analyze_sequence(egfp)
    assert report.sequence_length == len(egfp)
    assert report.error_count == 0


def test_gc_and_gc_swing_problems() -> None:
    # 60 bp AT-rich immediately followed by 60 bp GC-rich -> > 50% GC swing
    seq = ("ATATATATAT" * 6) + ("GCGCGCGCGC" * 6)
    report = analyze_sequence(seq)
    codes = {p.code for p in report.problems}
    assert "gc_swing" in codes
    assert "extreme_low_gc_20bp" in codes
    assert "extreme_high_gc_20bp" in codes

    # Uniform extreme high GC
    high_gc_report = analyze_sequence("GCGCGGCGCG" * 15)
    high_codes = {p.code for p in high_gc_report.problems}
    assert "overall_high_gc" in high_codes
    assert "high_gc_region" in high_codes
    assert "high_tm_region" in high_codes


def test_tm_problems() -> None:
    # Very AT-rich 120 bp region -> low Tm
    low_tm_report = analyze_sequence("AATATTAATT" * 12)
    codes = {p.code for p in low_tm_report.problems}
    assert "low_tm_region" in codes
    assert low_tm_report.error_count > 0


def test_motif_problems_with_coordinates() -> None:
    prefix = "ACGTTGCATGCG" * 4  # 48 bp, ends with G so poly-A starts cleanly at 48
    poly_a = "A" * 12  # [48, 60)
    middle = "TGCATGCT" * 3  # 24 bp, ends with T so G4 starts cleanly at 84
    g4 = "GGGGAGGGAGGGAGGG"  # [84, 100)
    imotif = "CCCCACCCACCCACCC"  # [100, 116)
    suffix = "CTGACTGACTGA" * 4
    seq = prefix + poly_a + middle + g4 + imotif + suffix

    report = analyze_sequence(seq)
    homos = [p for p in report.problems if p.code == "homopolymer"]
    assert len(homos) >= 1
    assert any(p.start == 48 and p.end == 60 and p.severity == "error" for p in homos)

    g4s = [p for p in report.problems if p.code == "g_quadruplex"]
    assert len(g4s) >= 1
    assert any(p.start == 84 and p.severity == "error" for p in g4s)

    imotifs = [p for p in report.problems if p.code == "i_motif"]
    assert len(imotifs) >= 1
    assert any(p.start >= 100 for p in imotifs)


def test_hairpin_and_repeat_problems() -> None:
    flank1 = "ATGCTAGTCAGTCAGTCATGCTAGTCAGTCAGTCA"
    hairpin = "GCGCGCGCGCGCGC" + "AAAA" + "GCGCGCGCGCGCGC"  # 14 bp GC stem + 4 nt loop
    flank2 = "CTGACTGACTGACTGATCGATCGATCGATCGATCG"
    hp_report = analyze_sequence(flank1 + hairpin + flank2)
    hps = [p for p in hp_report.problems if p.code == "stable_hairpin"]
    assert len(hps) >= 1
    assert any(p.severity == "error" and (p.value or 0.0) <= -10.0 for p in hps)

    rep_report = analyze_sequence("ACGTTGCATGCAACTGGCCAGTCAT" * 10)
    rep_codes = {p.code for p in rep_report.problems}
    assert "high_total_repeat_density" in rep_codes
    assert "long_direct_repeat" in rep_codes


def test_custom_thresholds_respected() -> None:
    seq = "ACGT" * 20 + "A" * 7 + "TGCA" * 20
    default_report = analyze_sequence(seq)
    strict_report = analyze_sequence(seq, thresholds=SynthesisThresholds(homopolymer_warning_length=6))

    assert not any(p.code == "homopolymer" for p in default_report.problems)
    assert any(p.code == "homopolymer" for p in strict_report.problems)


def test_merge_locations_and_disjoint_repeat_clusters() -> None:
    assert _merge_locations([]) == []
    merged = _merge_locations(
        [
            Location(start=50, end=80),
            Location(start=0, end=20),
            Location(start=15, end=30),
            Location(start=60, end=90),
        ]
    )
    assert merged == [(0, 30), (50, 90)]

    # Two separated dense repeat clusters around a high-complexity spacer produce >=2
    # disjoint high_repeat_density_70bp spans in analyze_sequence.
    cluster1 = "ACGTTGCATGCAACTGGCCA" * 5  # 100 bp
    spacer = (
        "ATGAGCAAAGGTGAAGAACTGTTCACCGGTGTTGTGCCGATCCTGGTTGAACTGGATGGTGACGTTAACGGCCACAAATTCAGCGTTTCT"
        "GGCGAAGGTGAAGGCGATGCGACCTACGGTAAACTGACCCTGAAATTCATCTGCACCACCGGTAAACTGCCGGTTCCGTGGCCGACCCTG"
    )
    cluster2 = "TGCACGTAGCTAGTCAGATC" * 5  # 100 bp
    report = analyze_sequence(cluster1 + spacer + cluster2)
    rep70 = [p for p in report.problems if p.code == "high_repeat_density_70bp"]
    assert len(rep70) >= 2
    assert rep70[0].end < rep70[-1].start


def test_gc_warning_str_and_inverted_repeat_severities() -> None:
    # 75% overall GC -> overall_high_gc with "warning" (between 0.70 and 0.80)
    mod_high = analyze_sequence("GCGCGCAT" * 15)
    high_gc = [p for p in mod_high.problems if p.code == "overall_high_gc"]
    assert len(high_gc) == 1
    assert high_gc[0].severity == "warning"

    # Exact 80% overall GC -> both overall_high_gc and high_gc_region get "error" (>= 0.80)
    exact_high = analyze_sequence("GCGCGCGCAT" * 12)
    assert [p.severity for p in exact_high.problems if p.code == "overall_high_gc"] == ["error"]
    assert [p.severity for p in exact_high.problems if p.code == "high_gc_region"] == ["error"]

    # 25% overall GC -> overall_low_gc with "warning" (between 0.20 and 0.30)
    mod_low = analyze_sequence("ATATATGC" * 15)
    low_gc = [p for p in mod_low.problems if p.code == "overall_low_gc"]
    assert len(low_gc) == 1
    assert low_gc[0].severity == "warning"

    # Exact 20% overall GC -> both overall_low_gc and low_gc_region get "error" (<= 0.20)
    exact_low = analyze_sequence("ATATATATGC" * 12)
    assert [p.severity for p in exact_low.problems if p.code == "overall_low_gc"] == ["error"]
    assert [p.severity for p in exact_low.problems if p.code == "low_gc_region"] == ["error"]

    # Short tandem repeat (warning 14 bp, error 24 bp)
    spacer = "ATGAGCAAAGGTGAAGAACTGTTCACCGGTGTTGTGCCGATCCTGGTTGAACTGGATGGTGACGTTAA"
    str_seq = spacer + ("AT" * 7) + spacer + ("CA" * 12) + spacer
    str_report = analyze_sequence(str_seq)
    strs = [p for p in str_report.problems if p.code == "short_tandem_repeat"]
    assert any(p.severity == "warning" for p in strs)
    assert any(p.severity == "error" for p in strs)

    # Long inverted repeat (25 bp arm -> warning; 55 bp arm -> error)
    arm_warn = "ACGTTGCATGCAACTGGCCAGTCAT"  # 25 bp
    arm_warn_rc = "ATGACTGGCCAGTTGCATGCAACGT"
    inv_warn_report = analyze_sequence(spacer + arm_warn + spacer + arm_warn_rc + spacer)
    inv_warns = [p for p in inv_warn_report.problems if p.code == "long_inverted_repeat"]
    assert any(p.severity == "warning" for p in inv_warns)

    arm_err = "ACGTTGCATGCAACTGGCCAGTCATGCTAGTCAGATCGAACGTAGCTGACTAAGG"  # 55 bp
    comp = str.maketrans("ACGT", "TGCA")
    arm_err_rc = arm_err.translate(comp)[::-1]
    inv_err_report = analyze_sequence(spacer + arm_err + spacer + arm_err_rc + spacer)
    inv_errs = [p for p in inv_err_report.problems if p.code == "long_inverted_repeat"]
    assert any(p.severity == "error" for p in inv_errs)
