# Inspection of new datasets

Generated 2026-10-26. Read-only inspection; no files were modified, merged, or extracted. No model was trained.

## 1. `datasets/Spam Email.csv`

- Size 5,502,589 bytes, encoding UTF-8, BOM False
- Columns: `ID`, `Mail`, `Text`, `Label`
- Rows (excluding header): **5,171**; fields per row: {4: 5171}
- Missing (empty/whitespace) values: `ID` 0, `Mail` 0, `Text` 0, `Label` 0
- `ID`: 1..5171, unique 5,171, sequential True
- `Mail` values: {'ham': 3672, 'spam': 1499}
- `Label` values: {'0': 3672, '1': 1499}
- `Mail` x `Label`: (ham, 0) 3,672, (spam, 1) 1,499
- Text starting with `Subject:` per `Mail` value: ham 3,672/3,672, spam 1,499/1,499
- Text length: min 11, median 540, max 32,258
- Content fingerprints per `Mail` value (share of texts; keyword heuristic, not ground truth):
  - ham: spam keywords 9%, phishing keywords 3%, Enron markers 46%
  - spam: spam keywords 51%, phishing keywords 6%, Enron markers 1%
- Duplicate texts: 178 exact extra copies; 277 after normalization (trim, collapse whitespace, case-fold); texts with conflicting labels: 0
- Invalid records: none found
- Overlap with existing data (normalized text, distinct texts): `Phishing_Email_clean.csv` 0, `train.csv` 0, `test.csv` 0
  - Format-insensitive overlap with `Phishing_Email_clean.csv` (texts of 30+ chars): 1,557
  - Format-insensitive overlap with `train.csv` (texts of 30+ chars): 1,248
  - Format-insensitive overlap with `test.csv` (texts of 30+ chars): 309
- Label agreement on the format-insensitive overlap: `Phishing_Email_clean.csv` (ham, ham) 1,094 and (spam, suspicious) 464; `test.csv` (ham, ham) 224 and (spam, suspicious) 85. No conflicting labels.
- Text style: tokenized punctuation (' , ' / ' . ') in 92%, entirely lowercase in 0%

## 2. `datasets/Dataset of Arabic Spam and Ham Tweets.zip`

### `Dataset of Arabic Spam and Ham Tweets/Dataset of Arabic Spam and Ham Tweets.xlsx`

- Sheet `Sheet1`: **13,240 rows**, columns: `Date`, `Time`, `Date Time`, `URL`, `Tweet Text`, `Cleaned Text`, `User Name`, `Location`, `Replied Tweet ID `, `Replied Tweet User ID`, `Replied Tweet User name`, `Coordinates`, `Retweet Count`, `Favorite Count`, `Favorited`, `Label`
  - `Date`: missing 0, distinct 1,768
  - `Time`: missing 0, distinct 9,303
  - `Date Time`: missing 0, distinct 13,008
  - `URL`: missing 1,941, distinct 11,245
  - `Tweet Text`: missing 0, distinct 12,980
  - `Cleaned Text`: missing 1, distinct 12,975
  - `User Name`: missing 1,941, distinct 5, values {'emaratalyoum': 3261, 'skynewsarabia': 3252, 'AlArabiya': 3034, '': 1941, 'AlHadath': 1752}
  - `Location`: missing 4,975, distinct 4, values {'': 4975, 'United Arab Emirates': 3261, 'Abu Dhabi, UAE': 3252, 'Dubai': 1752}
  - `Replied Tweet ID `: missing 13,240, distinct 1, values {'': 13240}
  - `Replied Tweet User ID`: missing 13,240, distinct 1, values {'': 13240}
  - `Replied Tweet User name`: missing 13,034, distinct 4, values {'': 13034, 'emaratalyoum': 170, 'skynewsarabia': 35, 'AlArabiya': 1}
  - `Coordinates`: missing 13,240, distinct 1, values {'': 13240}
  - `Retweet Count`: missing 3, distinct 249
  - `Favorite Count`: missing 0, distinct 288
  - `Favorited`: missing 0, distinct 3, values {'False': 13237, '0': 2, '3': 1}
  - `Label`: missing 0, distinct 2, values {'Ham': 11299, 'Spam': 1941}
  - `User Name` missing/present by label: Ham present 11,299, Spam missing 1,941
  - `URL` missing/present by label: Ham present 11,299, Spam missing 1,941
  - `Location` missing/present by label: Ham missing 3,034, Ham present 8,265, Spam missing 1,941
  - Text column `Tweet Text`: mostly Arabic (>=80% Arabic letters) 13,240, mostly Latin 0, no letters 0; median length 79 chars
  - Label column `Label` distribution: {'Ham': 11299, 'Spam': 1941}
  - Duplicate texts: 260 exact extra copies, 295 after normalization; conflicting labels: 0

### `Dataset of Arabic Spam and Ham Tweets/Augmented_SpamHamTweets.xlsx`

- Sheet `Sheet1`: **26,158 rows**, columns: `Tweet Text`, `Cleaned Text`, `Label`, `Date`, `Time`, `Date Time`
  - `Tweet Text`: missing 0, distinct 26,158
  - `Cleaned Text`: missing 0, distinct 26,158
  - `Label`: missing 0, distinct 2, values {'Spam': 15128, 'Ham': 11030}
  - `Date`: missing 0, distinct 149
  - `Time`: missing 0, distinct 10,758
  - `Date Time`: missing 0, distinct 13,022
  - Text column `Tweet Text`: mostly Arabic (>=80% Arabic letters) 25,651, mostly Latin 17, no letters 0; median length 86 chars
  - Label column `Label` distribution: {'Ham': 11030, 'Spam': 15128}
  - Duplicate texts: 0 exact extra copies, 0 after normalization; conflicting labels: 0

### Original vs augmented

- Distinct normalized texts: original 12,945, augmented 26,158, in both 11,652
- Original texts also present in augmented: 90.0%
- Augmented rows whose text is not in the original: 14,506 (by label: {'Spam': 14506})
- Shared texts whose label differs between files: 0
- Augmented rows whose text is in the original, by label: {'Ham': 11030, 'Spam': 622}
- Original label counts: {'Ham': 11299, 'Spam': 1941} -> augmented: {'Ham': 11030, 'Spam': 15128}

## 3. Summary

**`Spam Email.csv`**
- 5,171 emails, no missing values or invalid records. `Mail` and `Label` are the same label in two forms: `ham` = `0` (3,672), `spam` = `1` (1,499).
- Meaning from the data: `spam` is unsolicited bulk/promotional mail (spam keywords in 51%, phishing-style keywords in only 6%); `ham` is legitimate mail, 46% with Enron markers. This is a ham/spam dataset, not a phishing dataset.
- Every text starts with `Subject:` and 92% use tokenized punctuation, consistent with an Enron-Spam-style corpus (not verified against a source).
- 277 duplicate texts after normalization, none with conflicting labels.
- **Leakage risk:** exact matching finds no overlap with existing data, but format-insensitive matching finds 1,557 texts already in `Phishing_Email_clean.csv`, including **309 in `test.csv`**, all with consistent labels. This also shows that the existing "Phishing Email" class contains plain spam (464 of these spam emails are labelled `suspicious` there).

**Arabic spam/ham tweets**
- These are tweets, not emails (median length about 80 characters).
- Original file: 13,240 tweets, `Ham` 11,299 / `Spam` 1,941 (15% spam), 295 duplicate texts, no conflicting labels; all text is Arabic.
- **Strong metadata leakage:** every `Spam` row has no `User Name`, `URL`, or `Location`; every `Ham` row comes from one of four news accounts (emaratalyoum, skynewsarabia, AlArabiya, AlHadath). Any metadata feature, or the news style of the text, would separate the classes without learning what spam is.
- Augmented file: 26,158 tweets, `Ham` 11,030 / `Spam` 15,128, no duplicates. It contains 90% of the original texts (11,030 ham, 622 spam) with the same labels, plus **14,506 new rows, all `Spam`**, which appear to be generated from the original spam.

## 4. Recommendations

- **`Spam Email.csv`**: suitable as the **spam source** for a future ham/spam/phishing classifier, with care:
  - deduplicate it internally (277 duplicates);
  - match it against existing data with format-insensitive matching; never let the 309 texts that are in `test.csv` reach training, or report test results on them;
  - harmonize formatting with the other sources (it keeps `Subject:` and casing, unlike the existing data), so the model cannot learn the source from the format;
  - verify its provenance and license before relying on it.
- **Arabic tweets**: use only for a separate, clearly labelled **Arabic short-text spam experiment**, not for email classification:
  - use only the tweet text, never `User Name`, `URL`, `Location`, or dates;
  - evaluate on original tweets only. Treat the 14,506 augmented spam rows as training-only, and keep each original spam tweet and its augmented variants on the same side of any split;
  - expect inflated scores from the news-versus-other style difference; deduplicate the 295 repeated tweets; verify provenance and license.
- Neither dataset adds a **phishing** label. A three-class email model still needs a verified phishing source.
