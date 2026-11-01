# Bilingual experiment dataset: quality report

Generated 2026-10-26 by `scripts/prepare_bilingual_dataset.py`. Experimental data only; not suitable for production use.

- Source: `datasets/archive.zip` (read in memory; unchanged: True)
- Output: `datasets/bilingual_experiment.csv` (UTF-8, columns: pair_id, label, language, text, source_file, source_row)
- Provenance and license of the archive are unknown.

## Column mapping (by content)

| File | Label | English text from column | Arabic text from column |
|---|---|---|---|
| legit-bilingual.csv | ham | `Arabic Text` | `English Text` |
| phishing-bilingual.csv | phishing | `English Text` | `Arabic Text` |

## Rows per class

| Class | Source rows | Excluded | Retained pairs | English records | Arabic records |
|---|---|---|---|---|---|
| ham | 150 | 5 | 145 | 145 | 145 |
| phishing | 150 | 0 | 150 | 150 | 150 |

Total: 295 pairs, 590 records.

## Excluded rows

- `ham-037`: truncated Arabic translation (4,407 vs 13,533 chars)
- `ham-044`: truncated Arabic translation (138 vs 2,319 chars)
- `ham-056`: truncated Arabic translation (2,292 vs 14,641 chars)

## Duplicate handling

Pairs whose normalized English and Arabic text (trimmed, whitespace collapsed, case-folded) repeat an earlier pair were removed; the first occurrence was kept.

- `ham-034` removed (same text as `ham-010`)
- `ham-039` removed (same text as `ham-010`)

## Flagged pairs (kept unchanged; review before relying on them)

URLs and numbers are compared between the English and Arabic text of each pair (Arabic-Indic digits are compared as ASCII digits).

- `ham-007`: Arabic text is mixed: 40% Arabic letters (names, links, or technical terms left in Latin script)
- `ham-011`: numbers differ (only in English 1, only in Arabic 0)
- `ham-018`: Arabic text is mixed: 44% Arabic letters (names, links, or technical terms left in Latin script)
- `ham-024`: URLs differ (English 2, Arabic 2, shared 1)
- `ham-031`: numbers differ (only in English 1, only in Arabic 0)
- `ham-038`: numbers differ (only in English 1, only in Arabic 0)
- `ham-045`: Arabic text is mixed: 43% Arabic letters (names, links, or technical terms left in Latin script)
- `ham-048`: numbers differ (only in English 1, only in Arabic 0)
- `ham-050`: numbers differ (only in English 12, only in Arabic 0)
- `ham-051`: numbers differ (only in English 5, only in Arabic 0)
- `ham-057`: numbers differ (only in English 1, only in Arabic 0)
- `ham-062`: URLs differ (English 1, Arabic 1, shared 0)
- `ham-065`: numbers differ (only in English 3, only in Arabic 1)
- `ham-066`: numbers differ (only in English 4, only in Arabic 0)
- `ham-070`: numbers differ (only in English 1, only in Arabic 0)
- `ham-071`: numbers differ (only in English 7, only in Arabic 2)
- `ham-077`: numbers differ (only in English 2, only in Arabic 0)
- `ham-080`: numbers differ (only in English 2, only in Arabic 0)
- `ham-081`: numbers differ (only in English 1, only in Arabic 0)
- `ham-101`: Arabic text is mixed: 38% Arabic letters (names, links, or technical terms left in Latin script)
- `ham-103`: numbers differ (only in English 1, only in Arabic 1)
- `ham-106`: numbers differ (only in English 0, only in Arabic 2)
- `ham-109`: numbers differ (only in English 1, only in Arabic 0)
- `ham-114`: numbers differ (only in English 1, only in Arabic 0)
- `ham-117`: numbers differ (only in English 2, only in Arabic 2)
- `ham-128`: numbers differ (only in English 1, only in Arabic 0)
- `ham-133`: numbers differ (only in English 1, only in Arabic 0)
- `ham-135`: numbers differ (only in English 1, only in Arabic 0)
- `ham-141`: numbers differ (only in English 3, only in Arabic 4)
- `ham-145`: numbers differ (only in English 4, only in Arabic 0)
- `ham-146`: URLs differ (English 1, Arabic 1, shared 0)
- `ham-149`: numbers differ (only in English 1, only in Arabic 0)
- `phishing-000`: numbers differ (only in English 2, only in Arabic 0)
- `phishing-001`: numbers differ (only in English 1, only in Arabic 0)
- `phishing-029`: URLs differ (English 1, Arabic 1, shared 0)
- `phishing-029`: numbers differ (only in English 2, only in Arabic 1)
- `phishing-035`: URLs differ (English 1, Arabic 1, shared 0)
- `phishing-042`: URLs differ (English 1, Arabic 0, shared 0)
- `phishing-051`: URLs differ (English 1, Arabic 0, shared 0)
- `phishing-053`: Arabic text is mixed: 49% Arabic letters (names, links, or technical terms left in Latin script)
- `phishing-064`: numbers differ (only in English 2, only in Arabic 1)
- `phishing-067`: numbers differ (only in English 0, only in Arabic 1)
- `phishing-068`: numbers differ (only in English 2, only in Arabic 1)
- `phishing-080`: numbers differ (only in English 1, only in Arabic 1)
- `phishing-089`: numbers differ (only in English 3, only in Arabic 1)
- `phishing-096`: URLs differ (English 2, Arabic 0, shared 0)
- `phishing-097`: URLs differ (English 1, Arabic 1, shared 0)
- `phishing-099`: URLs differ (English 1, Arabic 1, shared 0)
- `phishing-100`: numbers differ (only in English 2, only in Arabic 1)
- `phishing-101`: numbers differ (only in English 1, only in Arabic 0)
- `phishing-109`: numbers differ (only in English 1, only in Arabic 0)
- `phishing-146`: numbers differ (only in English 1, only in Arabic 0)

## Validation

- All checks passed: every pair has one English and one Arabic record with one label; English records are Latin script and Arabic records clearly Arabic (mixed ones are flagged above); the two texts of a pair differ; texts are byte-identical to the source; no text appears under both labels.

## Notes for the experiment

- Keep both records of a `pair_id` in the same split (train or test); they are translations of one example.
- The Arabic text appears to be translated from English, so it may not reflect natively written Arabic emails.
- Only the message body is available; there are no separate sender or subject fields.
- 145 ham and 150 phishing pairs are too few for anything beyond a controlled experiment.
