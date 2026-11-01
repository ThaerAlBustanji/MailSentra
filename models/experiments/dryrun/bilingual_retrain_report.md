# Bilingual retrain of the app's local model

Model retrained 20261026T132332Z with `scripts/train_bilingual_model.py` (since removed from the project, with the retired two-class workflow). The model at `models/experiments/dryrun/ham_spam_B_no_dates.joblib` was replaced in place; the previous file is backed up at `models/experiments/dryrun/backups/ham_spam_B_no_dates.20261026T132332Z.joblib` (SHA-256 verified). `models/email_classifier.joblib` was not touched.

The training run stopped while writing this report (a JSON serialization bug, since fixed in the script), after the model had been saved. This report was then produced without retraining: the same deterministic split was rebuilt and the backup (before) and the saved model (after) were evaluated.

## Data

- English: `datasets/final_email_train.csv` (2,860 rows) for training; `datasets/final_email_test.csv` (614) for testing.
- Bilingual: `datasets/normalized_bilingual_source_review_deduplicated.csv` (596 rows, 298 pairs); `phishing` mapped to `spam`. Pairs excluded for overlapping `final_email_*`: 0. Grouped into 298 groups; split by pair, stratified by label, seed 42: 238 train pairs, 60 test pairs.
- Counts: {'bilingual train': {'en/ham': 118, 'ar/ham': 118, 'en/spam': 120, 'ar/spam': 120}, 'bilingual test': {'en/ham': 30, 'ar/ham': 30, 'en/spam': 30, 'ar/spam': 30}}
- Checks before training: no translation pair crosses the split; no test record shares normalized text with training data.

## Results (default 0.5 threshold; before = previous model B, after = retrained model)

### English final_email_test.csv

| Model | n | spam P | spam R | spam F1 | ham P | ham R | macro F1 | confusion [[hh, hs], [sh, ss]] |
|---|---|---|---|---|---|---|---|---|
| before (previous model) | 614 | 0.9167 | 1.0000 | 0.9565 | 1.0000 | 0.9602 | 0.9681 | [[410, 17], [0, 187]] |
| after (retrained) | 614 | 0.9167 | 1.0000 | 0.9565 | 1.0000 | 0.9602 | 0.9681 | [[410, 17], [0, 187]] |

### bilingual test, English

| Model | n | spam P | spam R | spam F1 | ham P | ham R | macro F1 | confusion [[hh, hs], [sh, ss]] |
|---|---|---|---|---|---|---|---|---|
| before (previous model) | 60 | 0.6829 | 0.9333 | 0.7887 | 0.8947 | 0.5667 | 0.7413 | [[17, 13], [2, 28]] |
| after (retrained) | 60 | 0.7692 | 1.0000 | 0.8696 | 1.0000 | 0.7000 | 0.8465 | [[21, 9], [0, 30]] |

### bilingual test, Arabic

| Model | n | spam P | spam R | spam F1 | ham P | ham R | macro F1 | confusion [[hh, hs], [sh, ss]] |
|---|---|---|---|---|---|---|---|---|
| before (previous model) | 60 | 0.4915 | 0.9667 | 0.6517 | 0.0000 | 0.0000 | 0.3258 | [[0, 30], [1, 29]] |
| after (retrained) | 60 | 0.7500 | 1.0000 | 0.8571 | 1.0000 | 0.6667 | 0.8286 | [[20, 10], [0, 30]] |

## Limitations

- The Arabic data is translated from English (likely machine translation), with no subjects; it is not natively written Arabic email.
- The bilingual positive class is phishing, mapped to spam as requested: the `spam` label now mixes spam and phishing.
- The bilingual test set is small; English and Arabic test records are translations of the same examples, so they are not independent.
- English data is still one corpus (Enron-Spam style). Provenance and licenses of both sources are unverified.
