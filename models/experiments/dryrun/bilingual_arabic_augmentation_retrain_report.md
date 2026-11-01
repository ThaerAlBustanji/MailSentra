# Bilingual retrain of the app's local model

Run 20261026T134829Z with `scripts/train_bilingual_model.py` (since removed from the project, with the retired two-class workflow). The model at `models/experiments/dryrun/ham_spam_B_no_dates.joblib` was replaced in place; the previous file is backed up at `models/experiments/dryrun/backups/ham_spam_B_no_dates.20261026T134829Z.joblib` (SHA-256 verified). `models/email_classifier.joblib` was not touched.

## Data

- English: `datasets/final_email_train.csv` (2,860 rows) for training; `datasets/final_email_test.csv` (614) for testing.
- Bilingual: `datasets/normalized_bilingual_source_review_deduplicated.csv` (596 rows, 298 pairs); `phishing` mapped to `spam`. Pairs excluded for overlapping `final_email_*`: 0. Grouped into 298 groups; split by pair, stratified by label, seed 42: 238 train pairs, 60 test pairs.
- Arabic augmentation: `datasets/arabic_email_augmentation_200.csv` (200 rows), `ham`/`spam` kept, training only (not in any evaluation set).
- Counts: {'bilingual train': {'en/ham': 118, 'ar/ham': 118, 'en/spam': 120, 'ar/spam': 120}, 'bilingual test': {'en/ham': 30, 'ar/ham': 30, 'en/spam': 30, 'ar/spam': 30}}
- Training data: {'English final_email_train.csv': {'ham': 1990, 'spam': 870}, 'bilingual train pairs': {'ham': 236, 'spam': 240}, 'Arabic augmentation': {'ham': 100, 'spam': 100}, 'combined training data': {'ham': 2326, 'spam': 1210}}
- Checks before training: no translation pair crosses the split; no test record shares normalized text with training data (including the augmentation).

## Results (default 0.5 threshold; current model = the file before replacement)

### English final_email_test.csv

| Model | n | spam P | spam R | spam F1 | ham P | ham R | macro F1 | confusion [[hh, hs], [sh, ss]] |
|---|---|---|---|---|---|---|---|---|
| current model (before) | 614 | 0.9167 | 1.0000 | 0.9565 | 1.0000 | 0.9602 | 0.9681 | [[410, 17], [0, 187]] |
| retrained model | 614 | 0.9212 | 1.0000 | 0.9590 | 1.0000 | 0.9625 | 0.9699 | [[411, 16], [0, 187]] |

### bilingual test, English

| Model | n | spam P | spam R | spam F1 | ham P | ham R | macro F1 | confusion [[hh, hs], [sh, ss]] |
|---|---|---|---|---|---|---|---|---|
| current model (before) | 60 | 0.7692 | 1.0000 | 0.8696 | 1.0000 | 0.7000 | 0.8465 | [[21, 9], [0, 30]] |
| retrained model | 60 | 0.8108 | 1.0000 | 0.8955 | 1.0000 | 0.7667 | 0.8817 | [[23, 7], [0, 30]] |

### bilingual test, Arabic

| Model | n | spam P | spam R | spam F1 | ham P | ham R | macro F1 | confusion [[hh, hs], [sh, ss]] |
|---|---|---|---|---|---|---|---|---|
| current model (before) | 60 | 0.7500 | 1.0000 | 0.8571 | 1.0000 | 0.6667 | 0.8286 | [[20, 10], [0, 30]] |
| retrained model | 60 | 0.8108 | 1.0000 | 0.8955 | 1.0000 | 0.7667 | 0.8817 | [[23, 7], [0, 30]] |

## Limitations

- The bilingual Arabic data is translated from English (likely machine translation), with no subjects; it is not natively written Arabic email.
- The Arabic augmentation is hand-written synthetic email (fictional names and domains), not real email; it is not evaluated here, so these metrics do not show its effect on real Arabic email.
- The bilingual positive class is phishing, mapped to spam as requested: the `spam` label now mixes spam and phishing.
- The bilingual test set is small (about 60 pairs); English and Arabic test records are translations of the same examples, so they are not independent.
- English data is still one corpus (Enron-Spam style). Provenance and licenses of both sources are unverified.
