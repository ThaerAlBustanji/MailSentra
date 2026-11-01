# Bilingual email dataset: cleaning report

Generated 2026-10-26 by `scripts/clean_bilingual_1000_dataset.py` from `datasets/MailSentra_bilingual_email_dataset_1000.csv` (unchanged: True). No messages were generated, no labels were changed, and no model was trained.

## Row counts

- Before: **1000** rows. After: **199** rows. Removed: **801** (each listed in `removed_records.csv` by original line).

| Removal reason | Rows |
|---|---|
| English overlap with final_email_* splits (normalized text) | 415 |
| exact duplicate (first kept) | 370 |
| empty body | 13 |
| invalid body (no letters) | 3 |

Removed rows by source / language / label:

| source_type | language | label | rows |
|---|---|---|---|
| real_public_dataset | en | ham | 206 |
| real_public_dataset | en | spam | 225 |
| synthetic_template | ar | ham | 151 |
| synthetic_template | ar | spam | 219 |

## Synthetic markers

- Markers removed from the body: 478 synthetic rows (other source types: 0). The ID is kept in `synthetic_id`. Marker label disagreeing with the row label: 0; synthetic rows without a marker: 0.
- `is_synthetic` = yes for every `synthetic_template` row and no for every real-source row.

## Distributions after cleaning

| source_type | language | label | split | rows |
|---|---|---|---|---|
| real_candidate_dataset | ar | ham | test | 2 |
| real_candidate_dataset | ar | ham | train | 9 |
| real_candidate_dataset | ar | spam | test | 2 |
| real_candidate_dataset | ar | spam | train | 9 |
| real_public_dataset | en | ham | test | 5 |
| real_public_dataset | en | ham | train | 39 |
| real_public_dataset | en | spam | test | 4 |
| real_public_dataset | en | spam | train | 21 |
| synthetic_template | ar | ham | test | 17 |
| synthetic_template | ar | ham | train | 71 |
| synthetic_template | ar | spam | test | 3 |
| synthetic_template | ar | spam | train | 17 |

| label | language | rows |
|---|---|---|
| ham | ar | 99 |
| ham | en | 44 |
| spam | ar | 31 |
| spam | en | 25 |

## Ambiguous Arabic labels (34 rows, in `ambiguous_arabic_labels.csv`; labels unchanged)

| Review flag | Rows |
|---|---|
| phishing-style content (credential/identity/bank request) labelled spam | 12 |
| deceptive mapped to spam; content is fraud/phishing-style; source file missing | 11 |
| source file missing; label cannot be verified | 11 |

Phishing-style flags come from a fixed list of Arabic credential/identity/bank-request phrases; they mark rows for human review and do not change any label.

## Source files

- `final_email_*` splits used for overlap: all present.
- `phish_sample.xlsx` (source of `real_candidate_dataset` rows): **missing from the workspace**; those 22 rows cannot be checked against their source and are flagged for review.

## Validation

- All checks passed: no exact duplicates; no English row overlaps `final_email_*` by normalized text; no synthetic marker left in any body; no empty body; `is_synthetic` matches `source_type`; removed + retained = original rows.

## Remaining limitations

- Synthetic Arabic rows still share a few templates: exact copies were removed, but near-duplicates and repeated subjects remain, and each subject belongs to one label. Do not evaluate on them with the given `split`; split by template group instead.
- Language is still tied to source: English rows are real (`Spam Email.csv`), Arabic rows are synthetic or unverified real candidates. Report metrics per language and per source.
- Arabic spam is largely phishing- or fraud-style; the binary `spam` label mixes these. See the ambiguous list.
- The original `split` was kept; removals change its balance (see the table above).
- Provenance and licenses of `Spam Email.csv` and `phish_sample.xlsx` are unverified.
