"""Configuration models and sequence normalization for seqsynth."""

from __future__ import annotations

from pydantic import BaseModel, Field

_VALID_DNA_BASES = frozenset("ACGT")


class SynthesisThresholds(BaseModel):
    """Domain thresholds for DNA synthesis problem detection and feature extraction."""

    # GC content thresholds (fractions in [0.0, 1.0])
    low_gc_threshold: float = Field(default=0.30, description="Low GC cutoff for 100 bp windows")
    high_gc_threshold: float = Field(default=0.70, description="High GC cutoff for 100 bp windows")
    very_low_gc_threshold: float = Field(default=0.20, description="Extreme low GC cutoff for 20 bp windows")
    very_high_gc_threshold: float = Field(default=0.80, description="Extreme high GC cutoff for 20 bp windows")
    gc_swing_threshold: float = Field(default=0.50, description="Maximum allowed GC swing across a 100 bp window")

    # Melting temperature thresholds (°C)
    min_allowed_tm: float = Field(default=40.0, description="Minimum allowed 20 bp window Tm (°C)")
    max_allowed_tm: float = Field(default=70.0, description="Maximum allowed 20 bp window Tm (°C)")
    max_tm_swing: float = Field(default=30.0, description="Maximum allowed Tm swing across a 100 bp window (°C)")

    # Hairpin stability thresholds (SantaLucia/Hicks ΔG, kcal/mol)
    hairpin_warning_delta_g: float = Field(default=-6.0, description="ΔG (kcal/mol) below which a hairpin is strong")
    hairpin_error_delta_g: float = Field(default=-10.0, description="ΔG (kcal/mol) below which a hairpin is severe")
    hairpin_gc_threshold: float = Field(default=0.75, description="GC fraction cutoff for GC-rich hairpins")
    hairpin_long_stem_bp: int = Field(default=10, description="Stem length (bp) threshold for long-stem hairpins")

    # Repeat thresholds
    min_repeat_length: int = Field(default=8, description="Minimum repeat length (bp) for repeat analysis")
    high_density_threshold_70bp: float = Field(default=0.90, description="Repeat coverage threshold in 70 bp windows")
    high_density_threshold_500bp: float = Field(default=0.60, description="Repeat coverage threshold in 500 bp windows")
    dominant_repeat_threshold: float = Field(default=0.40, description="Single repeat pattern dominance threshold")
    total_repeat_density_threshold: float = Field(default=0.69, description="Total repeat coverage threshold")
    max_repeat_length_warning: int = Field(default=20, description="Repeat length (bp) triggering a warning")
    max_repeat_length_error: int = Field(default=40, description="Repeat length (bp) triggering an error")

    # Motif / homopolymer thresholds
    min_homopolymer_length: int = Field(default=5, description="Minimum homopolymer run length for feature tracking")
    homopolymer_warning_length: int = Field(default=8, description="Homopolymer length triggering a warning")
    homopolymer_error_length: int = Field(default=10, description="Homopolymer length triggering an error")
    terminal_region_length: int = Field(default=60, description="Length (bp) of 5' and 3' terminal regions")

    # Complexity thresholds
    low_complexity_threshold: float = Field(
        default=0.60, description="Window k-mer linguistic complexity below which a region is low complexity"
    )
    frequency_variance_threshold: float = Field(
        default=0.12, description="Base-frequency variance above which a region is compositionally biased"
    )


DEFAULT_THRESHOLDS = SynthesisThresholds()


def normalize_sequence(sequence: str) -> str:
    """Normalize a DNA/RNA sequence to uppercase A/C/G/T.

    Strips whitespace, converts RNA ``U`` to DNA ``T``, and validates that the
    resulting sequence is non-empty and contains only standard A/C/G/T bases.
    """
    if not isinstance(sequence, str):
        raise TypeError("sequence must be a string")
    cleaned = "".join(sequence.split()).upper().replace("U", "T")
    if not cleaned:
        raise ValueError("sequence cannot be empty")
    invalid = sorted(set(cleaned) - _VALID_DNA_BASES)
    if invalid:
        raise ValueError(f"sequence contains unsupported bases: {', '.join(invalid)}")
    return cleaned
