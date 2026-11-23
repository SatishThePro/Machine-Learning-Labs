# Lab 04: Data pipeline and quality

Raw shape: (48842, 15). See results/validation_report.yaml for schema, missing values, ranges and duplicate counts.

Stratified 70/30 split, seed 42. Training rows before cleaning: 34189; removed exact duplicates: 23; final training rows: 34166; test rows retained: 14653.

Median/mode imputation and 1st/99th percentile clipping fitted only on training. Scaling and encoding also fitted only on training.

| Model | Accuracy | F1 |
|---|---:|---:|
| Baseline | 0.851771 | 0.656980 |
| Engineered | 0.854569 | 0.664990 |

Accuracy change: +0.002798; F1 change: +0.008009.

Derived features: capital_net = capital-gain minus capital-loss; hours_per_age = hours-per-week divided by (age minus 16).

Sample audit: see completed audit results below.

The prescribed random split can retain identical feature rows across train and test; this is a limitation of the required train-only deduplication policy.

SHA256: e9caed4fbf58afd343cc93920e2eea184064bfc92497f582d43a519ccce5133c

Run: python pipeline.py

## Dataset acquisition note
The OpenML API returned a JSONDecodeError. Therefore, the original Adult dataset was downloaded directly from the official UCI repository. The expected dimensions of 48,842 rows and 15 columns were verified.


## Completed sample audit

An AI-assisted inspection of 50 randomly selected rows was performed against the specified schema and data dictionary.

- Rows reviewed: 50
- Type violations: 0
- Range violations: 0
- Category violations: 0
- Exact duplicates: 0
- Missing workclass values: 2
- Missing occupation values: 2
- Missing income labels: 0
- Impossible values identified: 0

Missing values in rows 36230 and 2372 are represented by the permitted question-mark marker. No sampled rows were removed.

The sample passed the data-quality checks.

Student confirmed the AI-assisted review findings for the 50 sampled records. No impossible values were identified.
