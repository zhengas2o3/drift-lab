# drift-lab

[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Dependencies](https://img.shields.io/badge/dependencies-none-brightgreen.svg)](#installation)

A zero-dependency command-line tool for detecting **distribution drift**
between a reference dataset and a current dataset — the kind of check you run
before trusting a model on new data, or when monitoring inputs in production.

It compares numeric columns with the Population Stability Index (PSI),
two-sample Kolmogorov–Smirnov statistic (with asymptotic p-value),
Jensen–Shannon divergence, exact empirical 1-Wasserstein distance,
standardized mean difference and variance ratio; and categorical columns with
total variation distance, PSI, Jensen–Shannon divergence and a chi-square
homogeneity statistic, including new/missing category detection.

## Features

- **Numeric drift**: PSI (reference-quantile bins, conventional
  stable / moderate / significant labels), KS statistic + p-value,
  Jensen–Shannon divergence, exact Wasserstein-1, SMD, variance ratio
- **Categorical drift**: per-category proportions, total variation, PSI,
  Jensen–Shannon, chi-square homogeneity, new/missing categories
- Plain text (one value per line) or CSV with `--column`; stdin via `-`
- `--json` output for pipelines and monitoring jobs
- Seeded synthetic data generation (`generate`) and a built-in `demo`
- Pure Python standard library — no numpy, no scipy, nothing to install

## Installation

```bash
git clone https://github.com/zhengas2o3/drift-lab.git
cd drift-lab
python3 -m drift_lab demo          # run in place, no install needed
# or install the console script:
pip install .
drift-lab demo
```

Requires Python 3.9+.

## Quickstart

```bash
# Built-in seeded demo: reference ~ N(0, 1), current ~ N(0.5, 1.1)
python3 -m drift_lab demo

# Compare two numeric CSV columns
python3 -m drift_lab numeric examples/reference.csv examples/current.csv --column value

# Compare two categorical label files
python3 -m drift_lab categorical ref_labels.txt cur_labels.txt

# Machine-readable output
python3 -m drift_lab --json numeric reference.csv current.csv --column score
```

Example output (`python3 -m drift_lab demo`, seed 42, n = 1000 per side):

```text
Synthetic demo: n=1000 per side, current ~ N(0.5, 1.1), seed=42
reference:
  n: 1000
  mean: -0.0182693
  std: 1.01909
  ...
current:
  n: 1000
  mean: 0.479539
  std: 1.08998
  ...
mean_shift: 0.497808
standardized_mean_difference: 0.471797
variance_ratio: 1.14395
ks_statistic: 0.197
ks_pvalue: 1.80989e-17
psi: 0.23403
psi_label: moderate shift
jensen_shannon: 0.030488
wasserstein1: 0.497874
```

Reading the result: a half-sigma mean shift shows up consistently across
metrics — PSI lands in the "moderate shift" band (0.1–0.25), the KS test
rejects equality decisively, and Wasserstein-1 recovers the shift magnitude
(≈ 0.50) in the original units.

## Project structure

```text
drift-lab/
├── drift_lab/
│   ├── __init__.py     # public API
│   ├── __main__.py     # python -m drift_lab
│   ├── core.py         # PSI / KS / JS / Wasserstein / categorical stats
│   └── cli.py          # demo / numeric / categorical / generate
├── examples/           # small reference/current CSVs
├── tests/              # unittest suite (28 tests)
├── pyproject.toml
└── LICENSE
```

## Roadmap

- Per-column drift report for whole CSV files (rank columns by PSI)
- Multivariate drift via a domain-classifier AUC
- Alert thresholds and exit codes for CI/monitoring integration
- HTML summary report

## License

MIT — see [LICENSE](LICENSE). Copyright (c) 2026 Ruizhao Zheng.
