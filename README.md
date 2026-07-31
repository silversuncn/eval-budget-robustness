# Evaluation-Budget Robustness in Low-Resource Text Classification

> **Evaluation-Budget Robustness in Low-Resource Text Classification**  
> Yaowen Sun

## Overview

This repository contains a sanitized reproduction bundle for a low-resource text-classification study on how evaluation sample size affects empirical method ranking and false winner selection. Repository URL: <https://github.com/silversuncn/eval-budget-robustness>. The bundle includes the formal result matrix, analysis script, cached summary files, paper figures, lightweight tests, and dependency notes needed to reproduce the reported decision-risk summaries.

The formal matrix contains 6480 raw rows and the analysis pipeline produces 360 aggregated rows. The experiment covers five datasets, three probe methods, four training budgets, three training seeds, five numeric evaluation budgets, and deterministic full-anchor evidence. Primary paired inference is performed over decision cells keyed by dataset, training budget, training seed, and evaluation seed; each dataset/train-budget stratum has 21 primary paired decision cells.

## Repository Structure

```text
.
├── README.md                         # Repository guide and reproduction notes
├── CITATION.cff                      # Minimal citation metadata
├── LICENSE                           # License text
├── requirements.txt                  # Minimal dependencies for analysis and tests
├── data/
│   ├── README.md                     # Data-file notes
│   ├── formal_matrix_raw_results_20260726.csv
│   │                                 # 6480-row formal result matrix
│   ├── results_aggregated.csv        # 360-row aggregated analysis output
│   ├── phase4_analysis_20260726.json # Machine-readable summary and checks
│   └── class_count_validation_20260727.json
│                                     # Class-count validation summary
├── figures/
│   ├── false_selection_by_budget.png # False-selection figure
│   ├── false_selection_by_budget.pdf # PDF version of false-selection figure
│   ├── rank_stability_by_budget.png  # Rank-stability figure
│   ├── rank_stability_by_budget.pdf  # PDF version of rank-stability figure
│   ├── progressive_budget_trend.png  # Progressive-budget trend figure
│   └── progressive_budget_trend.pdf  # PDF version of progressive-budget trend figure
├── src/
│   └── analyze_evaluation_budget.py  # Analysis, aggregation, tables, and figures
└── tests/
    └── test_phase4_analysis.py       # Lightweight regression tests
```

## Experimental Setup

| Dimension | Values | Count |
|---|---|---:|
| Datasets | `ag_news`, `dbpedia_14`, `emotion`, `trec`, `yelp_polarity` | 5 |
| Methods | `tfidf_lr`, `minilm_lr`, `distilbert_ft` | 3 |
| Training budgets | 16, 32, 64, 128 examples per class | 4 |
| Training seeds | 13, 29, 53 | 3 |
| Numeric evaluation budgets | 32, 64, 128, 256, 512 examples | 5 |
| Evaluation seeds | 101, 211, 307, 419, 521, 631, 743 | 7 |
| Full-anchor evidence | deterministic full-anchor row per dataset/method/training-budget/training-seed cell | 1 |

Raw-row check:

```text
5 datasets × 3 methods × 4 train budgets × 3 train seeds ×
(5 numeric evaluation budgets × 7 evaluation seeds + 1 full-anchor row) = 6480 rows
```

Aggregated-row check:

```text
5 datasets × 3 methods × 4 train budgets × 6 evaluation-budget categories = 360 rows
```

Primary paired unit:

```text
decision cell = (dataset, train_budget, train_seed, eval_seed)
```

Each dataset/train-budget stratum has `3 train seeds × 7 evaluation seeds = 21` primary paired decision cells.

## Hardware & Environment

| Component | Specification |
|---|---|
| CPU | Intel Core i9-12900K (16C/24T) |
| RAM | 128 GB DDR5 |
| GPU | NVIDIA RTX PRO 6000 Blackwell (96 GB VRAM) |
| OS | Ubuntu 22.04 (WSL2) |

### Software Versions

| Package | Version |
|---|---|
| Python | 3.11.15 |
| PyTorch | 2.11.0+cu128 |
| CUDA | 12.8 |
| Transformers | 5.4.0 |
| Datasets | 4.8.4 |
| scikit-learn | 1.8.0 |

## Key Results

- Budget-32 evaluation has nonzero false-selection rates in all 20 dataset/train-budget strata when compared with the deterministic full-anchor cap.
- Increasing from budget 32 to the full-anchor cap lowers false-selection risk by 0.048 to 0.476 across strata.
- The same increase raises rank-to-full agreement by 0.071 to 0.524 across strata.
- Decision-cell paired tests show positive mean rank gain in all 20 strata, with 18 strata significant after Benjamini-Hochberg correction.
- Mean false-selection reduction is positive in all 20 strata and significant in 8 strata after Benjamini-Hochberg correction.

## Requirements

Install the minimal dependencies for reproducing the cached analysis and tests:

```bash
python -m pip install -r requirements.txt
```

`requirements.txt` contains:

```text
matplotlib==3.9.4
pytest==8.4.2
```

Run the analysis in an output directory outside the tracked source files:

```bash
python src/analyze_evaluation_budget.py \
  --raw-csv data/formal_matrix_raw_results_20260726.csv \
  --output-dir build/analysis \
  --review-dir build/review \
  --figures-dir build/figures \
  --tables-dir build/tables \
  --tag 20260726
```

Run tests:

```bash
PYTHONPATH=src python -m pytest tests -q
```

Expected high-level checks:

- Raw rows: 6480.
- Aggregated rows: 360.
- Primary paired unit: decision cell `(dataset, train_budget, train_seed, eval_seed)`.
- Each dataset/train-budget stratum has 21 primary paired cells.

The formal CSV contains derived numeric outputs and sampling hashes, not raw text examples. `eval_class_counts` stores only classes sampled at least once; omitted class IDs represent zero-count classes. See `data/class_count_validation_20260727.json` for the validation summary.

## Citation

```bibtex
@article{sun2026evaluationbudgetrobustness,
  title = {Evaluation-Budget Robustness in Low-Resource Text Classification},
  author = {Sun, Yaowen},
  year = {2026}
}
```
