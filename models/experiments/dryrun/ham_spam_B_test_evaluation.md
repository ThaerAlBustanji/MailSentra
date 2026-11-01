# Test evaluation: saved model B (no dates)

Run 2026-10-26 with `scripts/evaluate_saved_spam_model.py` (since removed from the project, with the retired two-class workflow). No training; `models/experiments/dryrun/ham_spam_B_no_dates.joblib` was loaded and evaluated once on `datasets/final_email_test.csv`. Experimental only: this report concerns the retired two-class (ham/spam) experiment. When it was run, the application used `models/email_classifier.joblib`, which is what "current model" means below. The application now uses the configured three-class production model (`MODEL_PATH` in `emails/local_model.py`).

- Model metadata: variant B, trained on `datasets/final_email_train.csv`, seed 42, scikit-learn 1.9.1.
- Input: Variant A's input, then numeric dates (d/m/y with / . or -) and 4-digit numbers 1900-2099 (years, and any quantities in that range) replaced by a space. Other numbers are kept.
- Test file SHA-256 matches the training metadata: `41d5556eccae9a55…`
- Test records: 614. Excluded from the current-model comparison because the current model was trained on them (`in_legacy_train` = yes): **175**; compared: 439.

| Model | n | spam P | spam R | spam F1 | ham P | ham R | macro F1 | confusion [[hh, hs], [sh, ss]] |
|---|---|---|---|---|---|---|---|---|
| B, full test | 614 | 0.9167 | 1.0000 | 0.9565 | 1.0000 | 0.9602 | 0.9681 | [[410, 17], [0, 187]] |
| B, unseen by current model | 439 | 0.9324 | 1.0000 | 0.9650 | 1.0000 | 0.9668 | 0.9741 | [[291, 10], [0, 138]] |
| current model (suspicious read as spam), unseen | 439 | 0.9621 | 0.9203 | 0.9407 | 0.9642 | 0.9834 | 0.9572 | [[296, 5], [11, 127]] |

Confusion rows are actual [ham, spam], columns predicted [ham, spam]. The current model predicts `ham`/`suspicious`; `suspicious` was read as spam, which is approximate because it also covers phishing.

## Limitations

- Single source (`Spam Email.csv`, Enron-Spam style): this measures separation within one corpus, not real-world performance.
- URLs appear in 35% of spam but 5% of ham (spaced form; see `datasets/url_pattern_audit.md`), and link tokens are strong spam features. Legitimate mail with links may be over-flagged.
- One evaluation, default threshold 0.5, no confidence intervals; about 187 spam test records.
