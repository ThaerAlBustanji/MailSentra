# URL and email-address pattern audit

Audit run 2026-10-26, read-only. No dataset, model, training script, or application file was changed, and no model was trained or tested.

## Why this audit

The earlier checks used the pattern `https?://|www\.`. `Spam Email.csv` writes every URL with spaces between its parts, for example `http : / / www . x . com`, so that pattern found nothing there. The dry-run experiment's strongest spam features (`http`, `www`) exposed the error.

## Detection used here

| Pattern | Regular expression (case-insensitive) |
|---|---|
| Compact URL | `https?://\S\|www\.\w` |
| URL, compact or spaced | the above, or `\bhttps?\s*:\s*/\s*/` or `\bwww\s*\.\s*\w` |
| Email address, compact or spaced | `[\w.+-]+\s*@\s*[\w-]+(?:\s*\.\s*[\w-]+)+` |
| Spaced domain (indicative only) | `\b[a-z0-9-]+\s+\.\s+(com\|net\|org\|biz\|info\|us\|uk\|de\|ca)\b` |

The most common URL shapes in `Spam Email.csv` (domain words masked as `x`) are `http : / / www . x . com` (120), `http : / / www . x` (80), and `http : / / x . com` (72).

## Results: share of records

### `datasets/Spam Email.csv`

| Label | n | Compact URL | URL (compact or spaced) | Email address | Spaced domain |
|---|---|---|---|---|---|
| ham | 3,672 | 0 (0.0%) | 161 (4.4%) | 522 (14.2%) | 608 (16.6%) |
| spam | 1,499 | 0 (0.0%) | 509 (34.0%) | 217 (14.5%) | 632 (42.2%) |

### Final splits

| Split | Label | n | URL (compact or spaced) | Email address |
|---|---|---|---|---|
| train | ham | 1,990 | 96 (4.8%) | 295 (14.8%) |
| train | spam | 870 | 299 (34.4%) | 143 (16.4%) |
| validation | ham | 427 | 21 (4.9%) | 61 (14.3%) |
| validation | spam | 187 | 64 (34.2%) | 27 (14.4%) |
| test | ham | 427 | 25 (5.9%) | 70 (16.4%) |
| test | spam | 187 | 72 (38.5%) | 33 (17.6%) |
| **all** | ham | 2,844 | 142 (5.0%) | 426 (15.0%) |
| **all** | spam | 1,244 | 435 (35.0%) | 203 (16.3%) |

- **URL present:** P(spam) = 75.4%. **No URL:** P(spam) = 23.0%. Links are a strong spam signal within this corpus.
- **Email address present:** P(spam) = 32.3%. **Absent:** P(spam) = 30.1%. Addresses are not a label signal here.

### `datasets/combined_email_candidates.csv`, by label and source

| Label / source | n | Compact URL | URL (compact or spaced) | Email address |
|---|---|---|---|---|
| ham / `Spam Email.csv` | 2,331 | 0 (0.0%) | 111 (4.8%) | 333 (14.3%) |
| ham / `train.csv` | 8,777 | 2,663 (30.3%) | 3,666 (41.8%) | 3,645 (41.5%) |
| spam / `Spam Email.csv` | 1,373 | 0 (0.0%) | 471 (34.3%) | 209 (15.2%) |

## Conclusions

1. **Earlier statements that `Spam Email.csv` (and therefore the final splits) contains no URLs or email addresses were wrong.** They exist in spaced form; none is compact.
2. Within the final dataset, links are much more common in spam (35%) than in ham (5%). This is a genuine content signal for this corpus, and the dry-run models learned it (`http`, `www`, `click here` among the top spam features).
3. Word tokenization turns compact and spaced URLs into the same tokens (`http`, `www`, domain words). So the spacing itself does not reveal the source to the current TF-IDF model, but a character-level model or a URL regex would see the difference.
4. In the combined candidates, URLs are **not** "ham only". `train.csv` ham has them in 41.8% of records (compact in 30.3%), and `Spam Email.csv` spam in 34.3% (spaced). What differs by source is the format.
5. Risk to keep in mind: links appear in only 5% of this corpus's ham, so the models may flag legitimate mail with links, which is common in real mailboxes. The bilingual or other external sets should be used to check this.

## Corrections made

- `datasets/final_dataset_report.md`: the URL and email-address rows of the artifact table, and the URL limitation bullet.
- `datasets/notes/candidate_quality_review.md`: the URL row of the table, the "URLs exist only in ham" finding, and normalization step 4, which relied on it.
- `models/experiments/dryrun/ham_spam_experiment_report.md`: the URL limitation bullet.

`scripts/prepare_final_email_dataset.py` and `scripts/train_spam_experiment.py` (and `scripts/train_ham_spam_experiment.py`, since removed from the project) still contain the old pattern or limitation text, and were not changed in this audit. Regenerating their reports would reintroduce the old statements until those scripts are updated.
