# Combined email candidates: build report

Generated 2026-10-26 by `scripts/prepare_combined_email_dataset.py`. Candidate data for a future ham/spam model; no model was trained.

## Inputs (read only; unchanged: True)

| Source | Rows by label |
|---|---|
| `datasets/train.csv` | ham 8,782, suspicious 5,234 |
| `datasets/test.csv` | ham 2,195, suspicious 1,308 |
| `datasets/Spam Email.csv` | ham 3,672, spam 1,499 |

Label mapping: `train.csv`/`test.csv` keep `ham`; `suspicious` (from `Phishing Email`) is spam or phishing and is used only when its group also has a `spam` record from `Spam Email.csv`. `Spam Email.csv`: `ham`/`0` to ham, `spam`/`1` to spam (all rows consistent).

Duplicate key (detection only; output keeps original text): NFKC, leading `Subject:` removed, punctuation removed, whitespace collapsed, case-folded.

## Output: `datasets/combined_email_candidates.csv`

**12,481 candidates** from 20,804 duplicate groups.

| Label | Source of kept record | Rows |
|---|---|---|
| ham | `Spam Email.csv` | 2,331 |
| ham | `train.csv` | 8,777 |
| spam | `Spam Email.csv` | 1,373 |

- Totals: ham 11,108, spam 1,373
- Spam candidates whose group also contains an existing `suspicious` row: 390
- Candidates whose group spans both sources: 1,261
- Candidates with a short canonical key (< 30 chars, review for coincidental matches): 57

## Exclusions

| Reason | Rows |
|---|---|
| unresolved suspicious rows (spam or phishing unknown) | 4,832 |
| test.csv rows (never candidates) | 3,503 |
| duplicate rows merged into one candidate | 1,508 |
| non-test rows sharing a group with test.csv | 349 |
| empty canonical key | 17 |

## Conflicting-label groups (0)

- none

## Can `test.csv` serve as an independent test set?

- Created by `scripts/split_dataset.py` from `Phishing_Email_clean.csv` (stratified 80/20, seed 42); test rows that were near-duplicates of training rows were dropped (1 row).
- Overlap with `train.csv` under the stricter canonical key: 10 distinct texts; repeated keys inside `test.csv`: 2.
- Overlap with `Spam Email.csv`: 312 distinct texts; their groups were excluded from candidates, so no candidate shares a canonical key with `test.csv`.
- Its labels are `ham`/`suspicious`, not `ham`/`spam`: `suspicious` rows are not spam-labeled, so `test.csv` cannot directly score a ham/spam model. It is independent of the candidates, but drawn from the same corpus as `train.csv`, so it is a held-out split rather than an external test set.

## Validation

- All checks passed: header, row count, ham/spam labels only, no repeated canonical key, no overlap with `test.csv`, texts identical to the source records.

## Unresolved concerns

- `suspicious`-only groups are excluded; they may contain both spam and phishing and need a documented label source.
- Format differs by source: `Spam Email.csv` texts start with `Subject:` and keep case; existing texts do not. Harmonize before training so the model cannot learn the source.
- Provenance and license of `Spam Email.csv` are unverified.
- No phishing class yet; candidates are ham/spam only.
- The Arabic tweet dataset was not used.
