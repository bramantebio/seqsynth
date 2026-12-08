# seqsynth

**Lightweight, pure-Python DNA synthesis difficulty prediction and sequence problem linting — built on [`seqlint`](https://github.com/bramantebio/seqlint).**

Part of the Bramante `seq` suite — built by [Bramante Biologics](https://bramantebio.com). Try it live in our browser-based [Codon Optimizer & Synthesis Screener](https://bramantebio.com/tools/codon-optimizer).

## Why `seqsynth`

- **Local, offline synthesis screening:** Score DNA constructs for gene-synthesis risk directly in Python pipelines, notebooks, or CI—no web logins, no sequence uploads, and no opaque portal verdicts.
- **Zero heavy ML runtime dependencies:** `pip install seqsynth` requires only `seqlint`, `numpy`, and `pydantic`. Ships a compact, human-inspectable 121 KB JSON tree ensemble (`default_model.json`, 160 trees, 121 `seqlint` features) that matches native XGBoost `predict_proba` to `2.66e-7` and runs identically in browser/TypeScript environments.
- **Explainable down to the base pair:** Combines exact additive TreePath/Saabas log-odds feature attributions (`base_log_odds + sum(contributions) == raw_log_odds` to machine precision) with a coordinate-level problem linter (`analyze_sequence`) that pinpoints exact 0-based regions causing extreme GC, GC swings, extreme $T_m$, homopolymers, G-quadruplexes, i-motifs, repeats, stable hairpins, or low complexity.
- **Leak-free, reproducible benchmarks:** Trained on 2,174 deduplicated public gene-synthesis sequences using an 80/20 stratified hold-out split with 5-fold stratified CV on the training split (**0.9425 CV / 0.9335 hold-out ROC-AUC**), backed by reproducible fetch and training scripts.

## Installation

```bash
pip install seqsynth
```

To also install optional training dependencies (`xgboost`, `scikit-learn`, `scipy`) for retraining from public datasets:

```bash
pip install "seqsynth[train]"
```

## Quickstart

### Predict synthesis success & inspect key drivers

```python
from seqsynth import predict_synthesis_success

egfp_cds = (
    "ATGAGCAAAGGTGAAGAACTGTTCACCGGTGTTGTGCCGATCCTGGTTGAACTGGATGGTGACGTTAACGGCCACAAATTCAGCGTTTCT"
    "GGCGAAGGTGAAGGCGATGCGACCTACGGTAAACTGACCCTGAAATTCATCTGCACCACCGGTAAACTGCCGGTTCCGTGGCCGACCCTG"
    "GTTACCACCCTGACCTACGGTGTTCAGTGCTTCAGCCGTTACCCGGACCACATGAAACAGCATGACTTCTTCAAAAGCGCAATGCCGGAA"
    "GGTTACGTTCAGGAACGTACCATCTTCTTCAAAGATGACGGTAACTACAAAACCCGTGCTGAAGTTAAATTCGAAGGTGACACCCTGGTT"
    "AACCGTATCGAACTGAAAGGTATCGACTTCAAAGAAGATGGTAACATCCTGGGCCACAAACTGGAATACAACTACAACAGCCACAACGTT"
    "TACATCACCGCAGACAAACAGAAAAACGGTATCAAAGCTAACTTCAAAATCCGCCACAACATCGAAGATGGTAGCGTTCAGCTGGCGGAC"
    "CACTACCAGCAGAACACCCCGATCGGTGACGGTCCGGTTCTGCTGCCGGACAACCACTACCTGAGCACCCAGAGCGCTCTGAGCAAAGAC"
    "CCGAACGAAAAACGTGACCACATGGTTCTGCTGGAATTCGTTACCGCTGCTGGTATCACCCACGGTATGGATGAACTGTACAAATAA"
)

result = predict_synthesis_success(egfp_cds)
print(f"Success probability: {result.probability:.3f} (risk: {result.risk_tier}, confidence: {result.confidence:.3f})")
for factor in result.key_factors[:5]:
    print(f"  {factor.label:36s} value={factor.value:.3f}  log-odds={factor.contribution:+.3f} ({factor.direction})")
```

### Lint sequence synthesis problems directly

```python
from seqsynth import analyze_sequence

report = analyze_sequence("ATGGCTAGC" + "A" * 14 + "GGGGAGGGAGGGAGGG" + "GCTAGCATG" * 5)
print(f"Errors: {report.error_count}, Warnings: {report.warning_count}")
for issue in report.problems:
    print(f"[{issue.severity.upper()}] {issue.category}:{issue.code} ({issue.start}-{issue.end}) — {issue.message}")
```

### Batch prediction

```python
from seqsynth import predict_batch

sequences = [
    "ATGAGCAAAGGTGAAGAACTGTTCACCGGTGTTGTGCCGATCCTGGTTGAACTGGATGGTGACGTTAACGGCCACAAATTCAGCGTTTCT"
    "GGCGAAGGTGAAGGCGATGCGACCTACGGTAAACTGACCCTGAAATTCATCTGCACCACCGGTAAACTGCCGGTTCCGTGGCCGACCCTG",
    "GCGCGCGCGC" * 30,
]
results = predict_batch(sequences)
for idx, res in enumerate(results):
    print(idx, f"{res.probability:.3f}", res.risk_tier, res.problems.error_count)
```

## Benchmarks

The default model (`src/seqsynth/models/default_model.json`, **120.6 KB**, 121 `seqlint` features, 160 depth-4 trees) was trained on 2,174 deduplicated public gene-synthesis sequences (1,585 successes, 589 failures) with strict leak-free evaluation:

1. An **80% train (n = 1,739) / 20% stratified hold-out (n = 435)** split (`random_state=42`) is performed **first** before any feature selection or hyperparameter tuning.
2. Feature selection (top-K gain ranking) and hyperparameter selection run strictly inside **5-fold stratified cross-validation** on the 80% training split only (feature ranking is recomputed inside each fold).
3. The selected pipeline is fit once on the 80% training split and evaluated **once** on the untouched 20% hold-out split.

| Evaluation Split | Sequences | ROC-AUC | PR-AUC | F1 | Accuracy | Brier Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5-fold Stratified CV (train split) | 1,739 | **0.9425** | **0.9740** | **0.9344** | **0.9017** | **0.0744** |
| Untouched 20% Hold-out (evaluated once) | 435 | **0.9335** | **0.9701** | **0.9210** | **0.8805** | **0.0849** |

- **JSON vs. native XGBoost parity (435 hold-out sequences):** max `|p_json - p_xgb| = 2.66e-7`
- **TreePath attribution additivity:** max `|(base_log_odds + sum(contribs)) - raw_log_odds| = 4.00e-15`

## Data Provenance & Reproducing Training

Raw academic datasets are not committed to this repository. You can download the two published benchmarks directly from their official sources and retrain the model locally:

```bash
# 1. Download and deduplicate the 2,174 public sequences into gitignored data/
python scripts/fetch_training_data.py

# 2. Extract seqlint features, run leak-free CV + hold-out eval, and export JSON
python scripts/train_model.py
```

### Dataset Citations

1. **Halper, S. M., Hossain, A., & Salis, H. M. (2020).** Synthesis Success Calculator: Predicting the Rapid Synthesis of DNA Fragments with Machine Learning. *ACS Synthetic Biology*, 9(7), 1563–1571. (`sb9b00460_si_002.xlsx`, 1,073 clean deduplicated sequences >= 100 bp)
2. **Zheng, Y., Yuan, D., et al. (2023).** S-index: A quantitative metric for DNA synthesis difficulty. *Science China Life Sciences*, 66(7), 1615–1625. (`1101 dataset.xlsx`, 1,101 sequences)

## License

MIT License — Copyright (c) 2026 Bramante Biologics Corporation. See [LICENSE](LICENSE).
