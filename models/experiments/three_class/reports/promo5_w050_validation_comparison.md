# Validation comparison: approved Arabic promotional spam (weight 0.5)

- Baseline: production model `ham_spam_phishing_B_langref_emailidf_tw002_20261027.joblib` (unchanged).
- Candidate: `models/experiments/three_class/ham_spam_phishing_B_langref_emailidf_tw002_promo5_w050_20261028.joblib` (production settings + `--promo-weight 0.5`; 5 approved synthetic rows, train only).
- Data: frozen validation split only. The test split was not evaluated. Validation has 0 Arabic spam emails, so Arabic spam is not measurable.

## Arabic (n=44)

| Model | Macro F1 | Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|---|---|
| baseline (production) | 0.9309 | ham | 1.000 | 0.857 | 0.923 | 21 |
|  | 0.9309 | phishing | 0.885 | 1.000 | 0.939 | 23 |
| candidate (+5 promo, weight 0.5) | 0.9309 | ham | 1.000 | 0.857 | 0.923 | 21 |
|  | 0.9309 | phishing | 0.885 | 1.000 | 0.939 | 23 |

Confusion [ham, spam, phishing] (rows actual):

- baseline (production): [[18, 0, 3], [0, 0, 0], [0, 0, 23]]
- candidate (+5 promo, weight 0.5): [[18, 0, 3], [0, 0, 0], [0, 0, 23]]

## English (n=658)

| Model | Macro F1 | Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|---|---|
| baseline (production) | 0.8928 | ham | 0.995 | 0.960 | 0.977 | 448 |
|  | 0.8928 | spam | 0.894 | 0.989 | 0.939 | 187 |
|  | 0.8928 | phishing | 0.842 | 0.696 | 0.762 | 23 |
| candidate (+5 promo, weight 0.5) | 0.8928 | ham | 0.995 | 0.960 | 0.977 | 448 |
|  | 0.8928 | spam | 0.894 | 0.989 | 0.939 | 187 |
|  | 0.8928 | phishing | 0.842 | 0.696 | 0.762 | 23 |

Confusion [ham, spam, phishing] (rows actual):

- baseline (production): [[430, 16, 2], [1, 185, 1], [1, 6, 16]]
- candidate (+5 promo, weight 0.5): [[430, 16, 2], [1, 185, 1], [1, 6, 16]]

## All (n=702)

| Model | Macro F1 | Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|---|---|
| baseline (production) | 0.9237 | ham | 0.996 | 0.955 | 0.975 | 469 |
|  | 0.9237 | spam | 0.894 | 0.989 | 0.939 | 187 |
|  | 0.9237 | phishing | 0.867 | 0.848 | 0.857 | 46 |
| candidate (+5 promo, weight 0.5) | 0.9237 | ham | 0.996 | 0.955 | 0.975 | 469 |
|  | 0.9237 | spam | 0.894 | 0.989 | 0.939 | 187 |
|  | 0.9237 | phishing | 0.867 | 0.848 | 0.857 | 46 |

Confusion [ham, spam, phishing] (rows actual):

- baseline (production): [[448, 16, 5], [1, 185, 1], [1, 6, 39]]
- candidate (+5 promo, weight 0.5): [[448, 16, 5], [1, 185, 1], [1, 6, 39]]

## Changed validation predictions

- none

## Regressions

- none

## Limitations

- 0 real Arabic spam emails in validation/test: Arabic spam detection cannot be measured.
- The 5 added rows are synthetic (4 written by the assistant) and very few; differences of one email are within noise.
- Validation only; the candidate is not promoted and production is unchanged.
