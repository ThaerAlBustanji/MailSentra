# Final ham/spam email dataset report

Generated 2026-10-26 by `scripts/prepare_final_email_dataset.py` (preprocessing version 1, `scripts/email_preprocessing.py`). No model was trained.

## Source decision

- **Primary source: `datasets/Spam Email.csv`** (5,171 rows: ham 3,672, spam 1,499). `Mail` and `Label` agree on every row. It is the only email source with both classes in one format, so the source cannot predict the label.
- **Rejected as primary: `datasets/combined_email_candidates.csv`.** All of its spam comes from one source:
- P(spam | `Spam Email.csv`) = 37.1% (3,704 rows)
- P(spam | `train.csv`) = 0.0% (8,777 rows)
- Rule "spam if the text starts with `Subject:`": recall 100%, precision 37%, using format alone.
- `suspicious` (from `Phishing Email`) is never mapped; `train.csv`/`test.csv` are used only to detect overlap.
- Arabic tweets (`Dataset of Arabic Spam and Ham Tweets.zip`) and bilingual translations (`bilingual_experiment.csv`) are not used; they remain separate evaluation/experiment data.

## Duplicate key and grouping

- Canonical key: NFKC, leading `Subject:` label removed, punctuation removed, whitespace collapsed, case-folded.
- Template key: canonical key with digits removed (only linked when it has 3+ words).
- Near-duplicates: word 5-gram shingles, Jaccard >= 0.8 (candidate shingles in at most 50 documents). Near-duplicate links made: 225.
- Grouping is union-find over all three, before splitting, with `test.csv` records included.

## Exclusions

| Reason | ham | spam | total |
|---|---|---|---|
| subject line only, empty body | 10 | 77 | 87 |
| fewer than 2 words | 1 | 1 | 2 |
| no content after normalization | 0 | 17 | 17 |
| duplicate merged into its group's kept record | 474 | 26 | 500 |
| group overlaps legacy test.csv | 343 | 134 | 477 |
| **total excluded** | 828 | 255 | 1,083 |

Conflicting-label groups: 0

## Splits (group-aware, stratified by label, seed 42)

| Split | File | Rows | ham | spam | spam share | also in legacy `train.csv` |
|---|---|---|---|---|---|---|
| train | `datasets/final_email_train.csv` | 2,860 | 1,990 | 870 | 30.4% | 788 |
| validation | `datasets/final_email_validation.csv` | 614 | 427 | 187 | 30.5% | 178 |
| test | `datasets/final_email_test.csv` | 614 | 427 | 187 | 30.5% | 175 |

Columns: `text` (raw, unchanged), `label` (`ham`/`spam`), `source`, `source_id` (`ID` in the source), `group_id`, `group_size` (records merged into this one), `in_legacy_train` (`yes` if the text, by canonical or template key, is in the current model's `train.csv`; filter these out when comparing against the current model).

## Preprocessing (training and inference)

`email_preprocessing.model_input(subject, body)` builds `subject + "\n" + body`, the same shape `emails/local_model.py` sends. For stored texts, `model_input_from_raw()` takes the subject from a leading `Subject:` line and drops only that label. It applies NFKC, unifies line endings, and collapses spaces. URLs, email addresses, footers, numbers, and names are kept; no source-specific cleanup is applied. Lower-casing is left to the vectorizer. At inference, the application must call the same function (not yet wired in; application code unchanged).

## Artifact check on the final data (model input, all splits)

| Feature | ham | spam | P(spam \| feature) | P(spam \| no feature) |
|---|---|---|---|---|
| token `subject` in model input | 40% | 7% | 8% | 40% |
| URL, compact or spaced (`http : / /`, `www .`)* | 5% | 35% | 75% | 23% |
| email address, compact or spaced* | 15% | 16% | 32% | 30% |
| line breaks in body | 96% | 94% | 30% | 40% |
| reply/forward subject (re/fw) | 23% | 8% | 14% | 34% |
| forwarded-message marker | 26% | 0% | 0% | 37% |
| Enron markers (enron/ect/hou/vince/kaminski) | 46% | 0% | 0% | 45% |
| year 1999-2001 mentioned | 58% | 4% | 3% | 50% |
| year 2002-2006 mentioned | 1% | 15% | 86% | 27% |
| tokenized punctuation (' , ' / ' . ') | 96% | 88% | 29% | 56% |
| median model-input length (chars) | 560 | 586 | | |

\* Corrected from `datasets/url_pattern_audit.md`. The original check matched only compact `http://`/`www.` and missed the spaced form used throughout this corpus.

Tokens most associated with spam in the training split (document share):

- `meds` (0% ham / 7% spam), `viagra` (0% ham / 6% spam), `biz` (0% ham / 6% spam), `drugs` (0% ham / 5% spam), `paliourg` (0% ham / 5% spam), `php` (0% ham / 5% spam), `2004` (0% ham / 9% spam), `cheap` (0% ham / 4% spam), `dealer` (0% ham / 4% spam), `xanax` (0% ham / 4% spam), `cialis` (0% ham / 4% spam), `ex` (0% ham / 4% spam)

Tokens most associated with ham in the training split:

- `enron` (40% ham / 0% spam), `daren` (28% ham / 0% spam), `hpl` (24% ham / 0% spam), `hou` (24% ham / 0% spam), `meter` (23% ham / 0% spam), `mmbtu` (14% ham / 0% spam), `forwarded` (26% ham / 0% spam), `ect` (25% ham / 0% spam), `sitara` (12% ham / 0% spam), `volumes` (11% ham / 0% spam), `nom` (11% ham / 0% spam), `xls` (10% ham / 0% spam)

## Validation

- All checks passed: headers; ham/spam labels only; texts and labels identical to the source by `source_id`; no group, canonical key, or template key in more than one split; no near-duplicate pair across splits; no key shared with `test.csv`; kept + excluded = input rows.
- Input files unchanged (SHA-256): True.

## Limitations

- One corpus only (Enron-Spam style): ham is mostly Enron business mail. Enron vocabulary marks ham and never spam (see table), so a model may learn "Enron-like means ham" and generalize poorly to other legitimate mail.
- URLs and email addresses appear only in a spaced form (for example `http : / / www . x . com`); none is compact. URLs are in 35% of spam but only 5% of ham, so link tokens are a strong spam signal in this corpus, and legitimate mail with links may be over-flagged (see `datasets/url_pattern_audit.md`).
- Ham and spam come from different years, so dates can act as a label clue.
- Forwarded Enron messages carry inner header lines (`subject :`, `forwarded by`), so the word `subject` and forwarding markers appear mostly in ham. That is genuine message structure, but specific to this corpus.
- Spam is the minority class; use class weighting or a validation-tuned threshold, and report spam precision/recall and macro F1, not accuracy alone.
- No phishing class. `test.csv` is not a ham/spam benchmark: `suspicious` mixes spam and phishing.
- Provenance and license of `Spam Email.csv` are unverified; internal experimentation only.
