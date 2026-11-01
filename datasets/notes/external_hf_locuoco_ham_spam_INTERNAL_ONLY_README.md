# External ham/spam candidate: INTERNAL EXPERIMENTS ONLY

**Do not redistribute this data or use it in a production model.** The source license is not verified.

## Files
- `external_hf_locuoco_ham_spam_INTERNAL_ONLY.csv`: 203,833 rows (ham 110,385, spam 93,448), 415,238,327 bytes, SHA-256 `289ef2acedb020f2b3f59a96a377464d7a819f39fc7d79f6370427f174eb5648`. **Deleted 2026-10-28**, after the `ext010` experiment that used it was retired.
- `external_hf_locuoco_inspection_summary.json`: inspection counts (all three original classes) and this export's counts.

This README and the inspection summary remain in `datasets/notes/` as provenance records; the CSV itself is no longer in the project.

Columns follow the three-class training schema: every row has `split=train`, `language=en` and `source_type=external_hf_email`. `source_id` is the row number in the original `df.csv`. The frozen train/validation/test splits are unchanged.

When it was exported, the file was not connected to any training pipeline. `scripts/train_three_class_model.py` later read it through `--external-weight`, and only the retired `ext010` experiment used it. Current behavior, with the file deleted:
- `--external-weight 0` (the default): the file is never opened, so training is unaffected.
- `--external-weight` above 0 requires `--weighting language_reference --idf-source email`; without them the script exits with a blocker message.
- With those options, the script stops with a missing-file error while loading data, before any model is fitted or saved. The option cannot be used unless the file is recreated with the recorded SHA-256 above.

## Source
- Hugging Face: `locuoco/the-biggest-spam-ham-phish-email-dataset-300000`, revision `22fa6d1c1362518821bfb25564654348014303e4`, file `df.csv` (630,619,610 bytes, SHA-256 `bdaff9ca4deea427cad5808943a35f9ad7ae314cb261067946733ec006bc879d`, verified on download, 2026-10-27).
- Hugging Face says it was re-uploaded from Kaggle `akshatsharma2/the-biggest-spam-ham-phish-email-dataset-300000` (Akshat Sharma, version 1, updated 2026-02-03).
- Original labels: 0 = ham, 1 = phishing, 2 = spam. **The phishing rows (label 1) are excluded from this file.**

## License caveats (not verified)
- Both pages state **MIT**, but describe the data as a combination of "multiple publicly available and open-source datasets". **Neither names the source datasets or their licenses**, so the original licenses can't be established, and the MIT label does not resolve this.
- Content evidence of the sources: many rows mention "enron" (Enron corpora, the same family as `Spam Email.csv` behind the frozen English splits). 350 rows exactly match Kaggle `Phishing_Email.csv`. The description says SMS messages are included.

## Filtering applied (from 365,448 original rows)
| Step | Rows removed |
|---|---|
| Empty, no words, Arabic-dominant | 23 |
| Longer than 100,000 characters | 116 |
| Exact match with MailSentra data (all splits and source files) | 114 |
| Likely SMS (heuristic) | 27,800 |
| Near-duplicate of MailSentra data (5-word shingles, Jaccard or containment >= 0.8) | 13,640 |
| Exact duplicate within the external data | 80,832 |
| Same text with conflicting labels | 12 |
| Phishing rows (excluded from this export) | 39,078 |

## Known risks
- **Phishing labels in the source are noisy** (the reason they're excluded). They are barely more credential-like than ham or spam, and they disagree with known sources: of the rows also in `Phishing_Email.csv` labelled "Phishing Email", 281 are labelled spam here.
- **Enron-heavy data**, the same corpus family as the English test set. This isn't leakage after deduplication, but it could make English test results look better than they would be on other mail.
- **Limits of the filters:** the SMS filter is a heuristic. The near-duplicate check (5-word, 0.8, against MailSentra data) doesn't catch looser template variants. Near-duplicates within the external data were not removed.
