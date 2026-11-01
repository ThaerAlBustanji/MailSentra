# Candidate dataset quality review

Prepared 2026-10-26 for `datasets/combined_email_candidates.csv` (12,481 rows; deleted 2026-10-28, and rebuilt byte-for-byte by the same script), built by `scripts/prepare_combined_email_dataset.py` (see `datasets/combined_build_report.md`). Read-only review: no dataset, model, or application file was changed, and no model was trained. The figures are counts over the candidates; no email text is reproduced beyond short redacted keys.

## 1. Can formatting or source reveal the label?

**Yes. The source alone predicts the label in one direction.**

| Signal (share of records) | ham / `Spam Email.csv` (2,331) | ham / `train.csv` (8,777) | spam / `Spam Email.csv` (1,373) |
|---|---|---|---|
| Starts with `Subject:` | 100% | 0% | 100% |
| Token `subject` anywhere | 100% | 25% | 100% |
| Tokenized punctuation (` , ` / ` . `) | 96% | 64% | 85% |
| Entirely lowercase | 0% | 64% | 0% |
| Line breaks | 100% | 33% | 100% |
| Enron markers (`enron`, `ect`, `hou /`, ...) | 46% | 24% | 0% |
| URL, compact or spaced (corrected, see `datasets/url_pattern_audit.md`) | 5% | 42% (30% compact) | 34% (all spaced) |
| Median length (chars) | 539 | 1,009 | 598 |

- **Source vs label:** every spam candidate comes from `Spam Email.csv`. The rule "spam if the text starts with `Subject:`" reaches **100% spam recall** at 37% precision, without reading any content. A model trained on all candidates can learn "from `train.csv`" means ham.
- **Punctuation spacing and case do not matter to the current model.** `scripts/train_email_model.py` (since removed from the project) used `TfidfVectorizer(lowercase=True)` with the default word tokenizer (`\b\w\w+\b`). That tokenizer ignores punctuation and spacing, so only words reach the model.
- **The word `subject` does reach the model.** It is a token in every `Spam Email.csv` record. The application sends `subject + "\n" + body` without a `Subject:` label (`emails/local_model.py`), so this token also differs between training and inference.
- **URL format differs by source; presence is not ham-only** (corrected; the original check missed spaced URLs).
  - `train.csv` ham uses compact URLs (30%; 42% including spaced forms).
  - `Spam Email.csv` writes every URL in a spaced form, such as `http : / / www . x . com` (ham 5%, spam 34%).
  - Word tokenization turns both forms into the same tokens (`http`, `www`, domain words). Within `Spam Email.csv`, links are a spam signal.
- **Corpus artifacts.** Tokens such as `listinfo`, `mailman`, `linguistics`, `linux`, and long `____` separators appear only in `train.csv` ham (mailing lists). Enron business terms (`hplc`, `eastrans`, `chokshi`, `midcon`) appear only in `Spam Email.csv` ham. Enron vocabulary as a whole marks ham in both sources and never spam. These describe where the data came from, not whether a message is spam.

## 2. Proposed text normalization (one function for training and inference)

Implement a single function, for example `normalize_email_text(subject, body)` in one shared module, and call it both in the training script and in `emails/local_model.py`. Store a normalizer version with the model.

1. Unicode NFKC; convert `\r\n`/`\r` to `\n`.
2. **Subject handling.** If a stored text starts with a `Subject:` line, split it into subject and body, and drop the `Subject:` label. Always build the model input as `subject + "\n" + body`, which is exactly what the application sends.
3. Collapse runs of spaces and tabs. Optionally remove the space before `, . ; : ! ? )` so tokenized corpora read like natural text. This has no effect on word TF-IDF, but keeps any future character-level features consistent.
4. **URLs and email addresses.** Keep them (corrected). The earlier advice to remove them assumed the spam source had none, which was a detection error. Both sources and both classes contain them; see `datasets/url_pattern_audit.md`.
5. Remove mailing-list footers: lines containing `listinfo`/`mailman` and separator lines of 10 or more `_` or `-`. These are boilerplate, not message content.
6. Leave numbers, names, and wording intact. Lower-casing stays in the vectorizer.
7. Do not strip Enron names or business terms; they can't be removed reliably. Detect their effect through the source-aware evaluation in section 5 instead.

## 3. The 57 short normalized-text groups (not removed)

| Category | Groups | Label / source | Assessment |
|---|---|---|---|
| Likely valid short message (4+ words) | 22 | ham/train 9, ham/Spam Email 7, spam 6 | Keep |
| Subject line only, empty body | 27 | **spam 24**, ham 3 (all `Spam Email.csv`) | Flag. Probably truncated records; they would teach "subject-only means spam". Prefer excluding from training. |
| Very short (2-3 words) | 6 | ham/train 4, spam 2 | Questionable; review manually |
| One word or no letters | 2 | ham/train 1 (`website`), spam 1 (`note`) | Unreliable; exclude |

Group IDs:
- **Valid:** g00395, g01121, g02038, g02541, g04839, g05333, g05644, g05774, g05811, g08433, g08576, g09386, g09501, g14116, g14916, g14961, g15857, g15928, g16367, g16445, g16630, g17253.
- **Subject-only:** g02821, g08131, g09066, g09269, g12556, g12969, g13999, g15854, g16270, g16609, g16615, g16654, g16718, g16761, g16947, g16970, g16975, g17056, g17091, g17117, g17153, g17295, g17328, g17401, g17464, g17594, g17606.
- **Very short:** g00222, g02261, g04445, g07548, g17584, g17588.
- **Unreliable:** g10718, g11300.

## 4. Label counts, imbalance, and source-label correlation

| Label | `train.csv` | `Spam Email.csv` | Total |
|---|---|---|---|
| ham | 8,777 | 2,331 | 11,108 (89%) |
| spam | 0 | 1,373 | 1,373 (11%) |

- **Why spam is scarce:** spam can only come from `Spam Email.csv`. Existing `suspicious` rows are spam or phishing, so they are excluded unless they match a documented spam record; 390 matched, and their kept record is the `Spam Email.csv` copy.
- **Why the correlation is total:** `train.csv` contributes ham only, so the source predicts the label perfectly for 70% of the data. Only `Spam Email.csv` contains both classes with the same formatting, so it is the only fair ground for measuring ham-vs-spam skill.

## 5. Leakage-safe split and evaluation strategy

1. **Clean first** (new files only): apply section 2's normalization, exclude the 2 unreliable groups, and exclude or flag the 27 subject-only groups.
2. **Catch near-duplicates** beyond the canonical key, for example word 5-gram shingles with Jaccard of 0.8 or more. Merge clusters before splitting, so paraphrased copies cannot straddle splits.
3. **Split by group, stratified by label x source:** 70 / 15 / 15 (train / validation / test), seed 42. That gives about 205 spam in test. Freeze the test file and record its checksum before any training. Use validation only for tuning and the decision threshold.
4. **Handle imbalance** with `class_weight="balanced"` or a validation-tuned threshold. Report spam precision, spam recall, macro F1, PR-AUC, and the confusion matrix. Never report accuracy alone (89% is reachable by always answering ham).
5. **Make source learning visible:** train variant A on `Spam Email.csv` only and variant B on all candidates. Evaluate both on the same test portions:
   - **Within `Spam Email.csv`** (both classes): the primary ham/spam score.
   - **`train.csv` ham:** the false-positive rate on different legitimate mail.

   If B beats A only on `train.csv` ham, the gain comes from source, not spam knowledge.
6. **External checks, with their label limits stated:**
   - **`datasets/test.csv`** is *not* a ham/spam benchmark. Its labels are `ham`/`suspicious`, and `suspicious` mixes spam and phishing. Valid uses:
     - the false-positive rate on its `ham` rows;
     - the share of `suspicious` rows flagged (a detection rate, not accuracy);
     - the 85 `test.csv` texts that `Spam Email.csv` documents as spam. They were excluded from the candidates, so they are unseen, documented spam, but very few.

     It is also a split of the same corpus as `train.csv`, with 10 canonical-key overlaps, so it is not an external set.
   - **`datasets/bilingual_experiment.csv`** (English only): an out-of-distribution sanity check. Its positive class is phishing, not spam, so read the results as "flags unwanted mail" only.
7. Keep `models/email_classifier.joblib`, `train.csv`, and `test.csv` unchanged. Save the new model under a new name.

## 6. Recommended next step

Build the normalization function and a group-aware split as a new data-preparation step, without training yet:
- apply sections 2 and 3, plus the near-duplicate merge;
- write the train, validation, and test files plus a report to new filenames;
- verify that `subject`, URLs, and list footers no longer differ by source, by re-running this review on the outputs.

Only then train variants A and B under section 5's evaluation.
