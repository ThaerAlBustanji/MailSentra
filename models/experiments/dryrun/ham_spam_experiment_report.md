# Ham/spam training experiment: A (baseline) vs B (no dates)

Run 2026-10-26 with `scripts/train_spam_experiment.py`. Experimental only; the application still uses `models/email_classifier.joblib`, which was not changed.

## Setup

- Training: `datasets/final_email_train.csv` (2,860 rows). Validation: `datasets/final_email_validation.csv` (614). Test: `datasets/final_email_test.csv` (not used: dry run).
- Data SHA-256: train `359c46a09b6777ff…`, validation `df4c171a4e204530…`, test `41d5556eccae9a55…`
- Vectorizer and classifier fitted on the training split only.
- Model: TF-IDF (lowercase, strip_accents=unicode, word 1-2 grams, min_df=2, max_df=0.95, sublinear_tf) + LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42); decision threshold 0.5.
- **Variant A**: email_preprocessing.model_input_from_raw(text): subject + newline + body; NFKC; line endings unified; spaces collapsed; URLs, addresses, numbers, and names kept.
- **Variant B**: Variant A's input, then numeric dates (d/m/y with / . or -) and 4-digit numbers 1900-2099 (years, and any quantities in that range) replaced by a space. Other numbers are kept.
- Selection rule (fixed before running): higher validation macro F1; within 0.01, prefer B.

## Validation (all records)

| Model | n | spam P | spam R | spam F1 | ham P | ham R | macro F1 | confusion [[hh, hs], [sh, ss]] |
|---|---|---|---|---|---|---|---|---|
| A (ham_spam_A_baseline) | 614 | 0.9208 | 0.9947 | 0.9563 | 0.9976 | 0.9625 | 0.9680 | [[411, 16], [1, 186]] |
| B (ham_spam_B_no_dates) | 614 | 0.9208 | 0.9947 | 0.9563 | 0.9976 | 0.9625 | 0.9680 | [[411, 16], [1, 186]] |

**Selected: B.** B chosen: validation macro F1 0.9680 vs A 0.9680 (B within 0.01 of A or better; B relies less on date artifacts).

## Validation, records unseen by the current model (`in_legacy_train` = no)

| Model | n | spam P | spam R | spam F1 | ham P | ham R | macro F1 | confusion [[hh, hs], [sh, ss]] |
|---|---|---|---|---|---|---|---|---|
| A | 436 | 0.9380 | 0.9918 | 0.9641 | 0.9967 | 0.9745 | 0.9748 | [[306, 8], [1, 121]] |
| B | 436 | 0.9380 | 0.9918 | 0.9641 | 0.9967 | 0.9745 | 0.9748 | [[306, 8], [1, 121]] |
| current model (suspicious read as spam) | 436 | 0.9500 | 0.9344 | 0.9421 | 0.9747 | 0.9809 | 0.9600 | [[308, 6], [8, 114]] |

The current model predicts `ham`/`suspicious`; `suspicious` was read as spam. That is approximate, because `suspicious` also covers phishing.

## Strongest features

- A, towards spam: `http` (+2.62), `here` (+2.24), `your` (+2.21), `more` (+1.94), `no` (+1.90), `2004` (+1.60), `www` (+1.42), `click here` (+1.36), `best` (+1.34), `our` (+1.31), `online` (+1.30), `money` (+1.26), `info` (+1.21), `meds` (+1.21), `click` (+1.15)
- A, towards ham: `enron` (-3.22), `2000` (-2.81), `meter` (-2.76), `deal` (-2.68), `the` (-2.52), `thanks` (-2.45), `gas` (-2.37), `hpl` (-2.33), `daren` (-2.28), `attached` (-2.26), `2001` (-2.01), `please` (-1.97), `xls` (-1.86), `will` (-1.84), `on` (-1.78)
- B, towards spam: `http` (+2.66), `here` (+2.27), `your` (+2.26), `more` (+1.96), `no` (+1.89), `www` (+1.45), `click here` (+1.37), `best` (+1.36), `our` (+1.34), `online` (+1.31), `money` (+1.26), `info` (+1.23), `meds` (+1.22), `pain` (+1.17), `click` (+1.16)
- B, towards ham: `enron` (-3.39), `meter` (-2.79), `deal` (-2.76), `the` (-2.55), `thanks` (-2.49), `hpl` (-2.47), `gas` (-2.42), `attached` (-2.35), `daren` (-2.33), `please` (-2.00), `xls` (-1.99), `will` (-1.88), `on` (-1.85), `ect` (-1.85), `000` (-1.68)

## Limitations

- **Single source:** all data comes from `Spam Email.csv` (Enron-Spam style). Ham is mostly Enron business mail, so scores measure separation within this corpus, not performance on real-world mailboxes.
- **URLs and email addresses appear only in spaced form** (corrected; see `datasets/url_pattern_audit.md`). URLs are in 35% of spam but 5% of ham, and both models learned `http`/`www` as strong spam features. Legitimate mail with links, common in real mailboxes, may therefore be flagged more often.
- Removing dates (B) does not remove other corpus artifacts, such as Enron vocabulary and forwarded-header text.
- No phishing class. The comparison with the current model is approximate (`suspicious` read as spam).
- One test evaluation, default threshold, no confidence intervals: small differences are not meaningful.
