# Local model evaluation on the bilingual experiment dataset

Generated 2026-10-26 by `scripts/evaluate_bilingual.py` (since removed from the project, with the retired two-class workflow).

**This is a small preliminary evaluation, not proof of production readiness.**

- Model: `models/email_classifier.joblib` (loaded only; not retrained or saved)
- Data: `datasets/bilingual_experiment.csv` (590 records)
- The model predicts `ham` or `suspicious`; for this evaluation only, `suspicious` is compared as `phishing`. The model was trained on English data in which `suspicious` mixes spam and phishing.
- English and Arabic records are translations of the same examples, evaluated separately.

## English (`en`)

- Records: 295 | evaluated: 295 | prediction errors: 0
- Accuracy: 0.8034 | Macro F1: 0.8020
- Predicted labels: ham 125, phishing 170

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| ham | 0.8480 | 0.7310 | 0.7852 | 145 |
| phishing | 0.7706 | 0.8733 | 0.8187 | 150 |

Confusion matrix (rows = actual, columns = predicted):

| | predicted ham | predicted phishing |
|---|---|---|
| **actual ham** | 106 | 39 |
| **actual phishing** | 19 | 131 |

Misclassified pair IDs (58): `ham-004`, `ham-006`, `ham-007`, `ham-009`, `ham-010`, `ham-020`, `ham-024`, `ham-036`, `ham-042`, `ham-045`, `ham-046`, `ham-050`, `ham-059`, `ham-061`, `ham-065`, `ham-067`, `ham-068`, `ham-074`, `ham-075`, `ham-076`, `ham-085`, `ham-087`, `ham-096`, `ham-097`, `ham-100`, `ham-101`, `ham-105`, `ham-106`, `ham-108`, `ham-110`, `ham-115`, `ham-120`, `ham-125`, `ham-131`, `ham-135`, `ham-140`, `ham-141`, `ham-143`, `ham-146`, `phishing-006`, `phishing-015`, `phishing-026`, `phishing-049`, `phishing-059`, `phishing-064`, `phishing-066`, `phishing-069`, `phishing-070`, `phishing-071`, `phishing-075`, `phishing-092`, `phishing-094`, `phishing-099`, `phishing-102`, `phishing-107`, `phishing-116`, `phishing-137`, `phishing-140`

## Arabic (`ar`)

- Records: 295 | evaluated: 295 | prediction errors: 0
- Accuracy: 0.5288 | Macro F1: 0.5149
- Predicted labels: ham 100, phishing 195

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| ham | 0.5300 | 0.3655 | 0.4327 | 145 |
| phishing | 0.5282 | 0.6867 | 0.5971 | 150 |

Confusion matrix (rows = actual, columns = predicted):

| | predicted ham | predicted phishing |
|---|---|---|
| **actual ham** | 53 | 92 |
| **actual phishing** | 47 | 103 |

Misclassified pair IDs (139): `ham-000`, `ham-005`, `ham-006`, `ham-007`, `ham-009`, `ham-010`, `ham-011`, `ham-013`, `ham-014`, `ham-017`, `ham-018`, `ham-020`, `ham-021`, `ham-022`, `ham-024`, `ham-025`, `ham-028`, `ham-030`, `ham-031`, `ham-032`, `ham-036`, `ham-040`, `ham-041`, `ham-042`, `ham-045`, `ham-046`, `ham-047`, `ham-049`, `ham-050`, `ham-051`, `ham-052`, `ham-053`, `ham-054`, `ham-055`, `ham-057`, `ham-058`, `ham-060`, `ham-061`, `ham-062`, `ham-063`, `ham-067`, `ham-068`, `ham-069`, `ham-071`, `ham-072`, `ham-073`, `ham-075`, `ham-076`, `ham-077`, `ham-078`, `ham-079`, `ham-084`, `ham-085`, `ham-086`, `ham-087`, `ham-088`, `ham-089`, `ham-090`, `ham-092`, `ham-095`, `ham-097`, `ham-100`, `ham-101`, `ham-102`, `ham-103`, `ham-106`, `ham-107`, `ham-108`, `ham-109`, `ham-110`, `ham-114`, `ham-115`, `ham-118`, `ham-119`, `ham-120`, `ham-122`, `ham-123`, `ham-124`, `ham-125`, `ham-127`, `ham-128`, `ham-129`, `ham-131`, `ham-136`, `ham-137`, `ham-139`, `ham-140`, `ham-141`, `ham-143`, `ham-144`, `ham-146`, `ham-149`, `phishing-000`, `phishing-002`, `phishing-006`, `phishing-010`, `phishing-011`, `phishing-018`, `phishing-022`, `phishing-023`, `phishing-026`, `phishing-029`, `phishing-034`, `phishing-038`, `phishing-039`, `phishing-042`, `phishing-043`, `phishing-045`, `phishing-046`, `phishing-047`, `phishing-051`, `phishing-052`, `phishing-053`, `phishing-056`, `phishing-063`, `phishing-064`, `phishing-066`, `phishing-071`, `phishing-072`, `phishing-074`, `phishing-075`, `phishing-077`, `phishing-083`, `phishing-094`, `phishing-096`, `phishing-097`, `phishing-099`, `phishing-102`, `phishing-107`, `phishing-109`, `phishing-110`, `phishing-113`, `phishing-116`, `phishing-122`, `phishing-123`, `phishing-127`, `phishing-135`, `phishing-137`, `phishing-143`
