# Error analysis: model B false positives on the test split

Run 2026-10-26 with `scripts/analyze_spam_model_errors.py` (since removed from the project, with the retired two-class workflow). The saved model `models/experiments/dryrun/ham_spam_B_no_dates.joblib` was loaded and only used for prediction (no fitting, default 0.5 threshold) on `datasets/final_email_test.csv`, which matches the training metadata.

- Reproduced confusion matrix [[410, 17], [0, 187]] matches the saved evaluation [[410, 17], [0, 187]]: **True**.
- False positives (ham predicted spam): **17**; correctly classified ham: 410; spam: 187.
- Spam score of the false positives: min 0.50, median 0.54, max 0.68; 14 of 17 are below 0.6 (near the threshold).
- False positives also in the current model's training data (`in_legacy_train` = yes): 7.

## Observations: pattern frequency (raw text)

| Pattern | False positives (ham->spam) | Correct ham | Spam |
|---|---|---|---|
| URL (compact or spaced) | 4/17 (24%) | 21/410 (5%) | 72/187 (39%) |
| email address (compact or spaced) | 1/17 (6%) | 69/410 (17%) | 33/187 (18%) |
| numeric date or year 1900-2099 (raw text; removed from B's input) | 3/17 (18%) | 280/410 (68%) | 44/187 (24%) |
| forwarded-message marker | 0/17 (0%) | 130/410 (32%) | 0/187 (0%) |
| reply/forward subject (re/fw) | 2/17 (12%) | 97/410 (24%) | 19/187 (10%) |
| Enron/source terms (enron, ect, hou, vince, kaminski) | 2/17 (12%) | 202/410 (49%) | 2/187 (1%) |
| marketing words (free, offer, click, order, save, unsubscribe) | 6/17 (35%) | 143/410 (35%) | 62/187 (33%) |
| median length (chars) | 187 | 653 | 577 |

URL presence, false positives vs correct ham: 4/17 vs 21/410; Fisher exact test p = 0.013 (odds ratio 5.7).

## Observations: tokens pushing false positives towards spam

Most frequent among each false positive's top-5 spam-contributing tokens (tf-idf weight x coefficient):

- `your` (7), `http` (4), `more` (4), `www` (3), `click` (2), `email` (2), `than` (2), `best` (2), `it` (2), `re` (2), `http www` (2), `site` (1), `her` (1), `eye` (1), `now` (1)

| # | Spam score | URL | Email address | Top spam-contributing tokens | Redacted start of subject |
|---|---|---|---|---|---|
| 1 | 0.68 | yes | no | `your`, `http`, `site`, `click`, `email` | virtual office suite from [DOMAIN]… |
| 2 | 0.62 | no | no | `her`, `more`, `eye`, `your`, `now` | lacy ' s eye exam |
| 3 | 0.61 | no | no | `est` | tufco - prebid |
| 4 | 0.60 | no | no | `click`, `stop`, `music`, `to stop`, `right` |  |
| 5 | 0.58 | no | no | `our`, `future`, `video`, `very`, `company` |  |
| 6 | 0.58 | no | no | `your`, `his`, `hi`, `looking`, `interest` |  |
| 7 | 0.57 | no | no | `your`, `more`, `than`, `info`, `best` |  |
| 8 | 0.55 | no | no | `your`, `in your`, `it`, `with the`, `helps` |  |
| 9 | 0.54 | no | no | `re`, `long`, `it`, `motor`, `ch` |  |
| 10 | 0.53 | yes | no | `http`, `www`, `best`, `your`, `http www` |  |
| 11 | 0.52 | no | no | `waiting`, `re`, `message`, `waiting for`, `payments` |  |
| 12 | 0.52 | yes | yes | `http`, `email`, `free`, `more`, `www` |  |
| 13 | 0.52 | yes | no | `http`, `your`, `here`, `www`, `http www` |  |
| 14 | 0.52 | no | no | `more`, `money`, `than`, `get`, `even` |  |
| 15 | 0.51 | no | no | `green`, `for any`, `problems with`, `duplicate` |  |
| 16 | 0.51 | no | no | `and`, `two` |  |
| 17 | 0.50 | no | no | `aa`, `follow` |  |

Snippets are shown for three records only, with URLs, addresses, and digits masked.

## Input-only check: URLs removed

For the 4 false positives that contain a URL, re-predicting with the URLs removed (same model, same threshold) flips **3** of them to ham; mean drop in spam score 0.06.

## Conclusions (interpretation; small sample)

- URL presence is **associated** with the false positives: 24% of them contain a URL versus 5% of correctly classified ham (p = 0.013).
- Removing URLs changes the decision for 3 of 4 URL-containing false positives, which indicates how much the link tokens themselves drive those errors.
- Links explain a minority of the errors (4 of 17). The more common pattern: false positives are short (median 187 vs 653 characters for correct ham) and rarely contain this corpus's ham markers (Enron/source terms 2/17 (12%) vs 202/410 (49%); forwarded-message markers 0/17 (0%) vs 130/410 (32%)). This suggests that ham without Enron-style context is pushed towards spam, consistent with the model relying on source-specific ham vocabulary.
- 14 of 17 false positives score below 0.6, just above the default threshold; the threshold was not changed.
- With 17 errors, these are indications, not established causes. They describe this corpus only.
- No model, threshold, dataset, or application file was changed.
