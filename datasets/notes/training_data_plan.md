# MailSentra training-data plan (proposal, not executed)

Prepared 2026-10-26. Nothing in this plan has been run: no dataset, model, or application file was changed. Numbers come from `datasets/notes/new_datasets_inspection.md` and earlier inspections.

## 1. Inventory

| File | Role | Size / labels |
|---|---|---|
| `datasets/Phishing_Email.csv` | Original source (Kaggle "Phishing Email Detection", LGPL-3.0 stated; email provenance unknown) | 18,650 rows; `Safe Email` / `Phishing Email` |
| `datasets/Phishing_Email_clean.csv` | Cleaned copy (deleted 2026-10-28; rebuilt exactly by `scripts/clean_phishing_dataset.py`) | 17,520; `ham` 10,977 / `suspicious` 6,543 |
| `datasets/train.csv`, `datasets/test.csv` | Current split used by `models/email_classifier.joblib` (deleted 2026-10-28; rebuilt exactly by `scripts/split_dataset.py` after the cleaned copy) | 14,016 / 3,503; `ham` / `suspicious` |
| `datasets/Spam Email.csv` | New email source (provenance and license unverified) | 5,171; `ham` 3,672 / `spam` 1,499 |
| `datasets/bilingual_experiment.csv` | Small translated EN/AR set; evaluation only | 295 pairs; `ham` / `phishing` |
| `datasets/Dataset of Arabic Spam and Ham Tweets.zip` | Arabic tweets; separate experiment | 13,240 original + 26,158 augmented |
| `datasets/notes/new_datasets_inspection.md` | Inspection report | |

### Files missing when this plan was written

Historical status from 2026-10-26. As of 2026-10-28 all three files are present at these paths, so the impacts below no longer apply.

| Missing on 2026-10-26 | Expected by | Impact at the time |
|---|---|---|
| `datasets/archive.zip` | `scripts/prepare_bilingual_dataset.py` (default `--zip`) | `bilingual_experiment.csv` can no longer be rebuilt or re-checked against its source |
| `datasets/bilingual_experiment_report.md` | output of `prepare_bilingual_dataset.py` | Exclusions and flagged pairs for the bilingual set are no longer documented on disk |
| `datasets/bilingual_evaluation_report.md` | output of `scripts/evaluate_bilingual.py` (script since removed) | The preliminary EN 80.3% / AR 52.9% results are no longer on disk |

## 2. Label definitions

- **ham**: a legitimate, wanted message.
- **spam**: unsolicited bulk or promotional mail with no credential, payment, or identity lure.
- **phishing**: tries to obtain credentials, money, or personal data, or impersonates a trusted party.
- **unresolved**: an internal working label for existing `suspicious` rows whose spam-or-phishing status is unknown. It is never used as a training class.

## 3. Keeping ham, spam, and phishing distinct

1. **`Spam Email.csv`** maps directly: `ham` to **ham**, `spam` to **spam**. Its `Mail` and `Label` columns agree on every row.
2. **Existing `ham`** stays **ham**.
3. **Existing `suspicious`** is not mapped to spam or phishing wholesale. It is known to mix both, and the 464 Enron-Spam spam emails inside it prove that.
   - Texts that also appear as `spam` in `Spam Email.csv` (464, matched format-insensitively) become **spam**. That is evidence from a second, consistent source.
   - The remaining roughly 6,080 rows become **unresolved** and are left out of three-class training. They may still be used for binary ham-vs-unwanted experiments, as today.
   - Keyword heuristics may only be used to prioritize manual review, never to assign labels. Labelling with an external AI service is not proposed, because it would send email content off-site.
4. **phishing** has no verified email source yet. The bilingual set (150 translated phishing pairs, provenance unknown) stays evaluation-only. A three-class model should wait for a verified phishing corpus. Until then, the realistic next model is **ham vs spam**, with phishing added in a later stage.

## 4. Leakage-safe combination procedure

1. **Read the sources** only, never in place. Tag every record with `source` and `source_row`, and map its label as in section 3.
2. **Build a canonical key** for duplicate detection only; stored texts stay original:
   - Unicode NFKC, then drop a leading `Subject:`.
   - Remove punctuation, collapse whitespace, and case-fold.
   - This is the same format-insensitive key that found the 1,557 hidden overlaps.
3. **Cluster** records that share a key. Each cluster gets one `group_id`. A cluster with conflicting labels (for example ham and spam) is excluded and reported, never auto-resolved. A later step can add near-duplicate clustering (character n-gram or MinHash similarity).
4. **Keep one record per cluster** in the training data. The cluster's other source rows are kept as provenance in the build report.
5. **Freeze the evaluation set first:**
   - **Legacy test**: every cluster containing a `datasets/test.csv` text is assigned to the test side before anything else. That includes the 309 `Spam Email.csv` texts that match it. Training never sees them, and `test.csv` stays a valid benchmark against the current model.
   - **New test**: run a stratified (by label), group-aware 80/20 split over the remaining clusters with a fixed seed of 42.
   - **Validation**: run a group-aware split carved from training, used for any tuning. The test set is never used for tuning.
6. **Harmonize the format.** Apply the same preprocessing to every source, and match the application's model input (`subject + newline + body`). Example: turn `Spam Email.csv`'s leading `Subject: ...` line into the subject line. This stops the model learning which source an email came from, for example from `Subject:` or casing (the vectorizer already lower-cases).
7. **Report per source.** Show metrics separately for the existing-data and `Spam Email.csv` portions of the test set. A large gap signals source learning.
8. **Validate before writing:**
   - No canonical key appears in more than one split.
   - No conflicting labels.
   - Class counts per split and source are reported.
   - Input checksums are unchanged.
9. **Write outputs to new files only**, refusing to overwrite. Proposed names:
   - `datasets/combined_emails.csv` (`text`, `label`, `source`, `source_row`, `group_id`)
   - `datasets/combined_train.csv`, `datasets/combined_validation.csv`, `datasets/combined_test.csv`
   - `datasets/combined_unresolved_suspicious.csv`
   - `datasets/combined_build_report.md`

## 5. Arabic tweets: separate experiment

- These are tweets, not emails. They must not enter MailSentra's email training data or its email model.
- **Text only:** never use `User Name`, `URL`, `Location`, or dates. Every `Spam` row lacks them and every `Ham` row has them, so they leak the label completely.
- **Evaluate on original tweets only.** The 14,506 augmented spam rows are training-only.
- The augmented rows are not linked to their source tweets. So: split the original tweets first, group-aware. Then link each augmented row to its most similar original (character n-gram similarity). Keep only augmented rows whose original fell in training, and drop rows that can't be linked confidently.
- Expect optimistic scores, because ham is news-agency writing. Report this next to any result.
- Use separate outputs (for example `datasets/arabic_tweets_*`) and a separate model file. Never overwrite `models/email_classifier.joblib`.

## 6. Bilingual set

Keep `datasets/bilingual_experiment.csv` unchanged as a small evaluation-only set. It cannot be regenerated without `archive.zip`. Its records must never be used for training a model that is later evaluated on it.

## 7. Decisions needed before execution

1. Leave the roughly 6,080 unresolved `suspicious` rows out of three-class training, or label a sample manually?
2. Which phishing corpus to acquire, after its provenance and license are verified?
3. Keep `datasets/test.csv` as the frozen legacy benchmark, as proposed?
4. Restore `archive.zip` and the two bilingual reports if reproducibility is needed? (Resolved: all three are present as of 2026-10-28.)
5. Accept that `Spam Email.csv` and the Arabic tweets have unverified licenses for internal experimentation only?
