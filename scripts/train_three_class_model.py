"""
Train a three-class (ham / spam / phishing) version of model B on datasets/three_class_bilingual_with_tweets.csv,
with source_type=arabic_tweet rows down-weighted.

Reuses model B's preprocessing (preprocess_b: model_input_from_raw + remove_dates) and pipeline
(TF-IDF + LogisticRegression) from train_spam_experiment.py. Class balancing is done through
sample weights computed on source-weighted class counts (identical to class_weight="balanced"
when the tweet weight is 1.0). Rows with source_type=arabic_tweet are auxiliary ham/spam training
data and must not appear in validation or test.

The tweet weight is chosen on validation only: among TWEET_WEIGHTS, the best Arabic validation
macro F1 whose English validation macro F1 is within SELECTION_MARGIN of the reference model's
(otherwise the best English validation macro F1). The chosen candidate is evaluated on test once.

Optionally (--synthetic-weight > 0, default SYNTHETIC_WEIGHT) the separate file SYNTHETIC_DATASET
(source_type=synthetic_arabic_email, ham/spam only) is added in memory; the dataset files are not
merged. Its train rows get synthetic_weight x the class-balancing factor computed from the
non-synthetic rows only, so the weights of existing email and tweet rows do not change. Its
validation/test rows are reported only as the separate "ar_synthetic" slice and are excluded from
the "all", "en", and "ar" slices used for selection and the English acceptance gate.

--weighting language (default: class, the weighting above) balances classes within each language
instead: every English class gets total weight N_en / K_en, and every Arabic class present gets
ARABIC_ALPHA x that total, with rows inside a (language, class) cell sharing it in proportion to
their source weight (email 1.0, tweet = tweet weight). Language then carries no class information,
and English row weights do not depend on the tweet weight. It requires --synthetic-weight 0.

--weighting language_reference keeps the reference model's English weights instead: every English row
gets the reference's class_weight="balanced" factor, computed over the email rows of both languages
(the reference was trained on emails only, without tweets). Arabic classes are balanced within Arabic,
each with total ARABIC_ALPHA x the mean English class total. It also requires --synthetic-weight 0.

--idf-source email (default: all, model B's TfidfVectorizer) splits the vectorizer into a CountVectorizer
and a TfidfTransformer with the same settings: the vocabulary is learned from all training text
(including tweets), the IDF only from the source_type=email training rows (the reference's documents).
Terms that occur only in tweets keep the maximum IDF. --tweet-weight W fixes the tweet weight instead
of selecting it from TWEET_WEIGHTS on validation.

The result is saved to a new file (never overwritten). The reference model, the production
model B, and all backups are only read, and the app is not connected to this file.

Run from the project root:
    .venv\\Scripts\\python.exe scripts\\train_three_class_model.py [--synthetic-weight W]
"""

import argparse
import csv
import hashlib
import os
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import joblib
import sklearn
from scipy.sparse import hstack
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer, TfidfVectorizer
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.pipeline import FeatureUnion, Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent))
from email_preprocessing import PREPROCESSING_VERSION, canonical_key, shingles  # noqa: E402
import train_spam_experiment as exp  # noqa: E402  (model B's pipeline and preprocessing)

DATASET = exp.DATASETS / "three_class_bilingual_with_tweets.csv"
EXPECTED_COLUMNS = ["split", "text", "label", "language", "source", "source_id", "group_id", "pair_id", "source_type"]
SYNTHETIC_SOURCE_TYPE = "synthetic_arabic_email"
SOURCE_TYPES = {"email", "arabic_tweet", SYNTHETIC_SOURCE_TYPE, "synthetic_english_email", "external_hf_email", "translated_email",
                "synthetic_email"}
EXTERNAL_SOURCE_TYPE = "external_hf_email"
EXTERNAL_DATASET = exp.DATASETS / "external_hf_locuoco_ham_spam_INTERNAL_ONLY.csv"  # train-only ham/spam; internal use only
EXTERNAL_SHA256 = "289ef2acedb020f2b3f59a96a377464d7a819f39fc7d79f6370427f174eb5648"  # recorded at export
TRANSLATED_SOURCE_TYPE = "translated_email"
TRANSLATED_DATASET = exp.DATASETS / "arabic_translated_spam_verified_train.csv"  # train-only verified Arabic translations
PROMO_SOURCE_TYPE = "synthetic_email"
PROMO_DATASET = exp.DATASETS / "arabic_promotional_spam_approved_train.csv"  # train-only, human-approved synthetic promotions
PROMO_APPROVED_IDS = {"synthetic-ar-spam-0050", "synthetic-ar-spam-0025-rw1", "synthetic-ar-spam-0028-rw1",
                      "synthetic-ar-spam-0030-rw1", "synthetic-ar-spam-0044-rw1"}
SYNTHETIC_DATASET = exp.DATASETS / "arabic_synthetic_ham_spam_prepared.csv"
SYNTHETIC_WEIGHT = 0.25  # conservative default per-row weight for synthetic Arabic email; 0 disables it
EN_SYNTHETIC_SOURCE_TYPE = "synthetic_english_email"
EN_SYNTHETIC_DATASET = exp.DATASETS / "english_transactional_ham_synthetic_train.csv"  # train-only ham
LABELS = ["ham", "spam", "phishing"]
OUT = exp.DEFAULT_OUT / "three_class" / "ham_spam_phishing_B_tweet_weighted.joblib"
REFERENCE = exp.DEFAULT_OUT / "three_class" / "backups" / "ham_spam_phishing_B.20261027T072009Z.joblib"
TWEET_WEIGHTS = (0.02, 0.05, 0.1, 0.2)  # candidate per-row weights for source_type=arabic_tweet; emails weigh 1.0
WEIGHTING_MODES = ("class", "language", "language_reference")
ARABIC_ALPHA = 0.25  # --weighting language: each Arabic class total = ARABIC_ALPHA x each English class total (fixed)
IDF_SOURCES = ("all", "email")
SELECTION_MARGIN = 0.005
TARGET_EN_TEST_MACRO_F1 = 0.952


def load():
    with open(DATASET, encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames != EXPECTED_COLUMNS:
            sys.exit(f"Blocker: {DATASET.name} has columns {reader.fieldnames}, expected {EXPECTED_COLUMNS}")
        rows = list(reader)
    if {r["label"] for r in rows} != set(LABELS) or {r["split"] for r in rows} != {"train", "validation", "test"}:
        sys.exit(f"Blocker: {DATASET.name} has unexpected label or split values")
    if {r["source_type"] for r in rows} - SOURCE_TYPES:
        sys.exit(f"Blocker: {DATASET.name} has unexpected source_type values")
    if any(r["source_type"] == "arabic_tweet" and (r["split"] != "train" or r["label"] not in ("ham", "spam")) for r in rows):
        sys.exit("Blocker: tweets must be ham/spam rows in the train split only")
    if any(r["source_type"] == SYNTHETIC_SOURCE_TYPE for r in rows):
        sys.exit(f"Blocker: synthetic rows belong in {SYNTHETIC_DATASET.name}, not in {DATASET.name}")
    pair_splits = {}
    for r in rows:
        if r["pair_id"]:
            pair_splits.setdefault(r["pair_id"], set()).add(r["split"])
    if any(len(s) > 1 for s in pair_splits.values()):
        sys.exit("Blocker: a translation pair crosses splits")
    return {s: [r for r in rows if r["split"] == s] for s in ("train", "validation", "test")}


def load_synthetic(base_rows, path=SYNTHETIC_DATASET):
    """The separate synthetic Arabic ham/spam file, validated against the base rows (not merged on disk)."""
    with open(path, encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames != EXPECTED_COLUMNS:
            sys.exit(f"Blocker: {path.name} has columns {reader.fieldnames}, expected {EXPECTED_COLUMNS}")
        rows = list(reader)
    if any(r["source_type"] != SYNTHETIC_SOURCE_TYPE or r["language"] != "ar" or r["label"] not in ("ham", "spam")
           or r["split"] not in ("train", "validation", "test") or not r["text"].strip() for r in rows):
        sys.exit(f"Blocker: {path.name} must contain only non-empty Arabic {SYNTHETIC_SOURCE_TYPE} ham/spam rows")
    group_splits = {}
    for r in rows:
        group_splits.setdefault(r["group_id"], set()).add(r["split"])
    if any(len(s) > 1 for s in group_splits.values()):
        sys.exit(f"Blocker: a scenario family in {path.name} crosses splits")
    base_texts = {canonical_key(r["text"]) for r in base_rows}
    if any(canonical_key(r["text"]) in base_texts for r in rows):
        sys.exit(f"Blocker: {path.name} shares text with the base dataset")
    return {s: [r for r in rows if r["split"] == s] for s in ("train", "validation", "test")}


def metrics(rows, pred):
    y = [r["label"] for r in rows]
    p, r, f, n = precision_recall_fscore_support(y, pred, labels=LABELS, zero_division=0)
    return {
        "n": len(y),
        "per_class": {lab: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(n[i])}
                      for i, lab in enumerate(LABELS)},
        "macro_f1": float(sum(f[i] for i, lab in enumerate(LABELS) if n[i]) / max(1, sum(1 for c in n if c))),
        "confusion": confusion_matrix(y, pred, labels=LABELS).tolist(),  # rows = actual, columns = predicted [ham, spam, phishing]
    }


def show(name, m):
    print(f"\n{name} (n={m['n']}, macro F1 over present classes {m['macro_f1']:.4f})")
    print(f"  {'class':9} {'precision':>9} {'recall':>7} {'F1':>7} {'support':>8}")
    for lab, v in m["per_class"].items():
        print(f"  {lab:9} {v['precision']:9.4f} {v['recall']:7.4f} {v['f1']:7.4f} {v['support']:8}")
    print("  confusion (rows actual, cols predicted [ham, spam, phishing]):", m["confusion"])


def sample_weights(rows, tweet_weight, synthetic_weight=0.0):
    """Source weight x balanced class weight, with class counts taken over the source weights.

    The class factors come from non-synthetic rows only, so adding synthetic rows leaves the weights
    of email and tweet rows unchanged; a synthetic row gets synthetic_weight x its class factor.
    """
    base = [r["source_type"] != SYNTHETIC_SOURCE_TYPE for r in rows]
    source = [synthetic_weight if not b else tweet_weight if r["source_type"] == "arabic_tweet" else 1.0
              for r, b in zip(rows, base)]
    totals = Counter()
    for r, w, b in zip(rows, source, base):
        if b:
            totals[r["label"]] += w
    n_eff = sum(w for w, b in zip(source, base) if b)
    return [w * n_eff / (len(LABELS) * totals[r["label"]]) for r, w in zip(rows, source)]


def language_sample_weights(rows, tweet_weight, alpha=ARABIC_ALPHA):
    """Classes balanced within each language; each Arabic class total = alpha x each English class total.

    w_i = s_i * T_lang / S[lang, label], where s_i is the source weight (email 1.0, tweet tweet_weight),
    S[lang, label] is the sum of s_i in that cell, T_en = N_en / K_en (N_en English rows, K_en English
    classes present), and T_ar = alpha * T_en.
    """
    if any(r["source_type"] == SYNTHETIC_SOURCE_TYPE for r in rows):
        sys.exit("Blocker: --weighting language is defined without synthetic rows (use --synthetic-weight 0)")
    if {r["language"] for r in rows} - {"en", "ar"}:
        sys.exit("Blocker: --weighting language supports only English and Arabic rows")
    source = [tweet_weight if r["source_type"] == "arabic_tweet" else 1.0 for r in rows]
    cell = Counter()
    for r, s in zip(rows, source):
        cell[(r["language"], r["label"])] += s
    english = [r for r in rows if r["language"] == "en"]
    t_en = len(english) / len({r["label"] for r in english})
    target = {"en": t_en, "ar": alpha * t_en}
    return [s * target[r["language"]] / cell[(r["language"], r["label"])] if s else 0.0 for r, s in zip(rows, source)]


def reference_english_sample_weights(rows, tweet_weight, alpha=ARABIC_ALPHA, en_synthetic_weight=0.0, external_weight=0.0,
                                     translated_weight=0.0, promo_weight=0.0):
    """English rows keep the reference's balanced weights; Arabic classes are balanced within Arabic.

    English row:  w_i = N_e / (K_e * n_e[label]), over the email rows e of both languages (no tweets),
                  i.e. the class_weight="balanced" factor the reference model was trained with.
    English synthetic row (source_type synthetic_english_email): en_synthetic_weight x that factor;
                  these rows are not counted in N_e, n_e, or T_en, so no other row's weight changes.
    External row (source_type external_hf_email): external_weight x that factor, likewise not counted.
    Arabic row:   w_i = s_i * T_ar / S[ar, label], with s_i = 1.0 (email), tweet_weight (tweet) or
                  translated_weight (translated_email), S[ar, label] the sum of s_i in that cell, and
                  T_ar = alpha * T_en, where T_en is the mean English email class total (sum of English
                  email weights / number of English classes). Translated rows only share the Arabic
                  class total; they change no English weight and no class total. Approved synthetic
                  promotional rows (synthetic_email) work the same way with s_i = promo_weight.
    """
    if any(r["source_type"] == SYNTHETIC_SOURCE_TYPE for r in rows):
        sys.exit("Blocker: --weighting language_reference is defined without synthetic rows (use --synthetic-weight 0)")
    if {r["language"] for r in rows} - {"en", "ar"}:
        sys.exit("Blocker: --weighting language_reference supports only English and Arabic rows")
    if any(r["source_type"] == EN_SYNTHETIC_SOURCE_TYPE and r["language"] != "en" for r in rows):
        sys.exit("Blocker: synthetic English rows must be English")
    emails = Counter(r["label"] for r in rows if r["source_type"] == "email")
    factor = {label: sum(emails.values()) / (len(emails) * n) for label, n in emails.items()}
    english = [r for r in rows if r["language"] == "en" and r["source_type"] == "email"]
    t_ar = alpha * sum(factor[r["label"]] for r in english) / len({r["label"] for r in english})
    arabic_scale = {"arabic_tweet": tweet_weight, TRANSLATED_SOURCE_TYPE: translated_weight, PROMO_SOURCE_TYPE: promo_weight}
    source = [arabic_scale.get(r["source_type"], 1.0) for r in rows]
    cell = Counter()
    for r, s in zip(rows, source):
        if r["language"] == "ar":
            cell[r["label"]] += s
    english_scale = {EN_SYNTHETIC_SOURCE_TYPE: en_synthetic_weight, EXTERNAL_SOURCE_TYPE: external_weight}
    return [english_scale.get(r["source_type"], 1.0) * factor[r["label"]]
            if r["language"] == "en" else (s * t_ar / cell[r["label"]] if s else 0.0)
            for r, s in zip(rows, source)]


def training_weights(rows, tweet_weight, synthetic_weight=0.0, weighting="class", en_synthetic_weight=0.0, external_weight=0.0,
                     translated_weight=0.0, promo_weight=0.0):
    if weighting == "language":
        return language_sample_weights(rows, tweet_weight)
    if weighting == "language_reference":
        return reference_english_sample_weights(rows, tweet_weight, en_synthetic_weight=en_synthetic_weight,
                                                external_weight=external_weight, translated_weight=translated_weight,
                                                promo_weight=promo_weight)
    return sample_weights(rows, tweet_weight, synthetic_weight)


def load_promo(base_rows, path=PROMO_DATASET):
    """The five human-approved synthetic Arabic promotional spam rows (separate file), train only.

    Exactly PROMO_APPROVED_IDS must be present; rows must not duplicate any base row or nearly
    duplicate a validation/test row.
    """
    with open(path, encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames != EXPECTED_COLUMNS:
            sys.exit(f"Blocker: {path.name} has columns {reader.fieldnames}, expected {EXPECTED_COLUMNS}")
        rows = list(reader)
    if sorted(r["source_id"] for r in rows) != sorted(PROMO_APPROVED_IDS):
        sys.exit(f"Blocker: {path.name} must contain exactly the approved IDs {sorted(PROMO_APPROVED_IDS)}")
    base_keys = {canonical_key(r["text"]) for r in base_rows}
    held_out = [shingles(r["text"], 3) for r in base_rows if r["split"] != "train"]
    for r in rows:
        if (r["source_type"] != PROMO_SOURCE_TYPE or r["language"] != "ar" or r["label"] != "spam"
                or r["split"] != "train" or not r["text"].strip()):
            sys.exit(f"Blocker: {path.name} {r['source_id']} is not a train-only Arabic synthetic promotional spam row")
        s = shingles(r["text"], 3)
        if canonical_key(r["text"]) in base_keys or any(h and s and len(s & h) / len(s | h) >= 0.5 for h in held_out):
            sys.exit(f"Blocker: {path.name} {r['source_id']} duplicates a base row or nearly duplicates a held-out row")
    return rows


def load_translated(base_rows, path=TRANSLATED_DATASET):
    """Train-only verified Arabic translations of English train-split spam (separate file).

    Each row's source_id must name an English spam row of the train split; its group_id must match
    that row's group, so a translation can never sit in a different split from its original.
    """
    with open(path, encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames != EXPECTED_COLUMNS:
            sys.exit(f"Blocker: {path.name} has columns {reader.fieldnames}, expected {EXPECTED_COLUMNS}")
        rows = list(reader)
    originals = {f"{r['source']}#{r['source_id']}": r for r in base_rows}
    base_keys = {canonical_key(r["text"]) for r in base_rows}
    for r in rows:
        src = originals.get(r["source_id"])
        if (r["source_type"] != TRANSLATED_SOURCE_TYPE or r["language"] != "ar" or r["label"] != "spam"
                or r["split"] != "train" or not r["text"].strip()):
            sys.exit(f"Blocker: {path.name} {r['source_id']} is not a train-only Arabic translated spam row")
        if not src or src["split"] != "train" or src["label"] != "spam" or src["language"] != "en" or src["group_id"] != r["group_id"]:
            sys.exit(f"Blocker: {path.name} {r['source_id']} does not translate an English train-split spam row of the same group")
        if canonical_key(r["text"]) in base_keys:
            sys.exit(f"Blocker: {path.name} {r['source_id']} duplicates a base row")
    if len({r["source_id"] for r in rows}) != len(rows):
        sys.exit(f"Blocker: {path.name} repeats a source_id")
    return rows


def load_external(base_rows, path=EXTERNAL_DATASET):
    """Train-only external English ham/spam (separate file), checksum-verified and checked for exact overlap.

    Near-duplicates against every MailSentra split were removed when the file was prepared
    (see external_hf_locuoco_ham_spam_INTERNAL_ONLY_README.md). Rows are kept lean to save memory.
    """
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != EXTERNAL_SHA256:
        sys.exit(f"Blocker: {path.name} checksum does not match the recorded export")
    base_keys = {canonical_key(r["text"]) for r in base_rows}
    rows = []
    with open(path, encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames != EXPECTED_COLUMNS:
            sys.exit(f"Blocker: {path.name} has columns {reader.fieldnames}, expected {EXPECTED_COLUMNS}")
        for r in reader:
            if (r["source_type"] != EXTERNAL_SOURCE_TYPE or r["language"] != "en" or r["label"] not in ("ham", "spam")
                    or r["split"] != "train" or not r["text"].strip()):
                sys.exit(f"Blocker: {path.name} {r['source_id']} is not a train-only English external ham/spam row")
            if canonical_key(r["text"]) in base_keys:
                sys.exit(f"Blocker: {path.name} {r['source_id']} duplicates a MailSentra row")
            rows.append({"split": "train", "text": r["text"], "label": r["label"], "language": "en",
                         "source_type": EXTERNAL_SOURCE_TYPE})
    return rows


def load_en_synthetic(base_rows, path=EN_SYNTHETIC_DATASET):
    """Train-only synthetic English ham (separate file), checked against the base dataset for overlap."""
    with open(path, encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames != EXPECTED_COLUMNS:
            sys.exit(f"Blocker: {path.name} has columns {reader.fieldnames}, expected {EXPECTED_COLUMNS}")
        rows = list(reader)
    if not rows or any(r["source_type"] != EN_SYNTHETIC_SOURCE_TYPE or r["language"] != "en" or r["label"] != "ham"
                       or r["split"] != "train" or not r["text"].strip() for r in rows):
        sys.exit(f"Blocker: {path.name} must contain only non-empty English {EN_SYNTHETIC_SOURCE_TYPE} ham rows in train")
    if len({canonical_key(r["text"]) for r in rows}) != len(rows):
        sys.exit(f"Blocker: {path.name} contains duplicate texts")
    base_keys = {canonical_key(r["text"]) for r in base_rows}
    held_out = [(shingles(r["text"]), shingles(r["text"], 3)) for r in base_rows if r["split"] != "train"]
    for r in rows:
        s5, s3 = shingles(r["text"]), shingles(r["text"], 3)
        if canonical_key(r["text"]) in base_keys or any(
                (s5 and h5 and len(s5 & h5) / len(s5 | h5) >= 0.8) or (s3 and h3 and len(s3 & h3) / len(s3 | h3) >= 0.5)
                for h5, h3 in held_out):
            sys.exit(f"Blocker: {r['source_id']} duplicates or nearly duplicates a base row")
    return rows


CHAR_NGRAMS = (3, 5)  # --char-ngrams: char_wb n-gram range added next to the word features
ARABIC_LETTERS = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه", "ؤ": "و", "ئ": "ي", "ـ": None})
ARABIC_MARKS = re.compile("[ً-ْٰ]")  # harakat, shadda, sukun, dagger alef


def normalize_arabic(text):
    """--arabic-normalize: unify alef/ya/ta-marbuta/hamza-seat variants, drop tatweel and diacritics. Latin text is unchanged."""
    return ARABIC_MARKS.sub("", text.translate(ARABIC_LETTERS))


def prepare(texts, arabic_normalize=False):
    """Model B's input (preprocess_b), optionally followed by Arabic normalization; used for training and evaluation."""
    out = exp.preprocess_b(texts)
    return [normalize_arabic(t) for t in out] if arabic_normalize else out


def email_idf_pipeline(train, texts, char_ngrams=False):
    """Model B's vectorizer split in two: vocabulary from all training text, IDF from email training rows only.

    With char_ngrams, a char_wb TF-IDF block (vocabulary and IDF from email training rows only) is
    added next to the word features. Returns the unfitted classifier inside the pipeline and the
    transformed training matrix.
    """
    base = exp.build_pipeline()
    settings = base.named_steps["tfidf"].get_params()
    counts = CountVectorizer(**{k: v for k, v in settings.items() if k in CountVectorizer().get_params() and k != "dtype"})
    tfidf = TfidfTransformer(**{k: settings[k] for k in ("norm", "use_idf", "smooth_idf", "sublinear_tf")})
    external = [r["source_type"] == EXTERNAL_SOURCE_TYPE for r in train]
    if any(external):  # external rows are only mapped onto the existing vocabulary; they never shape it
        counts.fit([x for x, e in zip(texts, external) if not e])
        matrix = counts.transform(texts)
    else:
        matrix = counts.fit_transform(texts)  # vocabulary: all training text, tweets included
    emails = [i for i, r in enumerate(train) if r["source_type"] == "email"]
    if not emails:
        sys.exit("Blocker: --idf-source email needs email training rows")
    tfidf.fit(matrix[emails])  # IDF: email training rows only
    classifier = base.named_steps["classifier"]
    if not char_ngrams:
        return Pipeline([("counts", counts), ("tfidf", tfidf), ("classifier", classifier)]), tfidf.transform(matrix)
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=CHAR_NGRAMS, lowercase=True, strip_accents="unicode",
                           min_df=settings["min_df"], max_df=settings["max_df"], sublinear_tf=True)
    char.fit([texts[i] for i in emails])  # char vocabulary and IDF: email training rows only
    features = FeatureUnion([("word", Pipeline([("counts", counts), ("tfidf", tfidf)])), ("char", char)])
    return (Pipeline([("features", features), ("classifier", classifier)]),
            hstack([tfidf.transform(matrix), char.transform(texts)]).tocsr())


def fit(train, tweet_weight, synthetic_weight=0.0, weighting="class", idf_source="all", C=None, en_synthetic_weight=0.0,
        external_weight=0.0, char_ngrams=False, arabic_normalize=False, translated_weight=0.0, promo_weight=0.0):
    """C=None keeps model B's LogisticRegression C (1.0)."""
    texts, labels = prepare([r["text"] for r in train], arabic_normalize), [r["label"] for r in train]
    weights = training_weights(train, tweet_weight, synthetic_weight, weighting, en_synthetic_weight, external_weight,
                               translated_weight, promo_weight)
    if idf_source == "email":
        pipeline, matrix = email_idf_pipeline(train, texts, char_ngrams)
        pipeline.named_steps["classifier"].set_params(class_weight=None)  # balancing is in the sample weights
        if C is not None:
            pipeline.named_steps["classifier"].set_params(C=C)
        pipeline.named_steps["classifier"].fit(matrix, labels, sample_weight=weights)  # train split only
        return pipeline
    pipeline = exp.build_pipeline()
    pipeline.set_params(classifier__class_weight=None)  # balancing is in the sample weights
    if C is not None:
        pipeline.set_params(classifier__C=C)
    pipeline.fit(texts, labels, classifier__sample_weight=weights)  # train split only
    return pipeline


def by_language(pipeline, rows, arabic_normalize=False):
    """Slices all/en/ar exclude synthetic rows (used for selection and the gate); ar_synthetic is separate."""
    pred = list(pipeline.predict(prepare([r["text"] for r in rows], arabic_normalize)))
    real = [i for i, r in enumerate(rows) if r["source_type"] != SYNTHETIC_SOURCE_TYPE]
    out = {"all": metrics([rows[i] for i in real], [pred[i] for i in real])}
    for lang in ("en", "ar"):
        idx = [i for i in real if rows[i]["language"] == lang]
        out[lang] = metrics([rows[i] for i in idx], [pred[i] for i in idx])
    synthetic = [i for i, r in enumerate(rows) if r["source_type"] == SYNTHETIC_SOURCE_TYPE]
    if synthetic:
        out["ar_synthetic"] = metrics([rows[i] for i in synthetic], [pred[i] for i in synthetic])
    return out


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic-weight", type=float, default=SYNTHETIC_WEIGHT,
                        help=f"per-row weight for {SYNTHETIC_DATASET.name} (0 = not used; default {SYNTHETIC_WEIGHT})")
    parser.add_argument("--out", type=Path, default=OUT,
                        help=f"new .joblib file inside {OUT.parent.relative_to(exp.PROJECT_ROOT).as_posix()}/ (default {OUT.name})")
    parser.add_argument("--weighting", choices=WEIGHTING_MODES, default="class",
                        help=f"class (default, current behavior), language, or language_reference "
                             f"(both alpha {ARABIC_ALPHA}; need --synthetic-weight 0)")
    parser.add_argument("--idf-source", choices=IDF_SOURCES, default="all",
                        help="all (default, model B's vectorizer) or email (vocabulary from all training text, "
                             "IDF from email training rows only)")
    parser.add_argument("--tweet-weight", type=float, default=None,
                        help=f"fixed tweet weight (default: select from {TWEET_WEIGHTS} on validation)")
    parser.add_argument("--C", type=float, default=None,
                        help="LogisticRegression C (default: model B's 1.0)")
    parser.add_argument("--promo-weight", type=float, default=0.0,
                        help=f"source weight for the five approved rows of {PROMO_DATASET.name} within the Arabic spam total "
                             "(0 = not used; needs --weighting language_reference)")
    parser.add_argument("--translated-weight", type=float, default=0.0,
                        help=f"source weight for train-only {TRANSLATED_DATASET.name} rows within the Arabic spam total "
                             "(0 = not used; needs --weighting language_reference)")
    parser.add_argument("--external-weight", type=float, default=0.0,
                        help=f"weight factor for train-only {EXTERNAL_DATASET.name} rows (0 = not used; needs "
                             "--weighting language_reference and --idf-source email)")
    parser.add_argument("--en-synthetic-weight", type=float, default=0.0,
                        help=f"weight factor for train-only {EN_SYNTHETIC_DATASET.name} rows (0 = not used; "
                             "needs --weighting language_reference)")
    parser.add_argument("--skip-test", action="store_true",
                        help="validation only: do not evaluate the test split (for candidate comparison)")
    parser.add_argument("--char-ngrams", action="store_true",
                        help=f"add char_wb {CHAR_NGRAMS} TF-IDF features fitted on email training rows (needs --idf-source email)")
    parser.add_argument("--arabic-normalize", action="store_true",
                        help="normalize Arabic letter variants before vectorizing (the app does not apply this; evaluation only)")
    return parser


def main():
    args = build_parser().parse_args()
    synthetic_weight, out, weighting = args.synthetic_weight, args.out.resolve(), args.weighting
    idf_source, tweet_weights = args.idf_source, ((args.tweet_weight,) if args.tweet_weight is not None else TWEET_WEIGHTS)
    if synthetic_weight < 0:
        sys.exit("Blocker: --synthetic-weight must be >= 0")
    if any(w < 0 for w in tweet_weights):
        sys.exit("Blocker: --tweet-weight must be >= 0")
    if args.C is not None and args.C <= 0:
        sys.exit("Blocker: --C must be > 0")
    if args.char_ngrams and idf_source != "email":
        sys.exit("Blocker: --char-ngrams needs --idf-source email")
    if weighting != "class" and synthetic_weight != 0:
        sys.exit(f"Blocker: --weighting {weighting} requires --synthetic-weight 0")
    if not out.is_relative_to(OUT.parent.resolve()) or out.suffix != ".joblib":
        sys.exit(f"Blocker: --out must be a .joblib file inside {OUT.parent}")
    if out.exists():
        sys.exit(f"Stopping: {out} already exists; not overwriting.")
    splits = load()
    en_synthetic_weight = args.en_synthetic_weight
    if en_synthetic_weight < 0 or (en_synthetic_weight > 0 and weighting != "language_reference"):
        sys.exit("Blocker: --en-synthetic-weight must be >= 0 and > 0 only with --weighting language_reference")
    if en_synthetic_weight > 0:  # separate train-only file; combined in memory only
        splits["train"] = splits["train"] + load_en_synthetic([r for rows in splits.values() for r in rows])
    external_weight = args.external_weight
    if external_weight < 0 or (external_weight > 0 and (weighting != "language_reference" or idf_source != "email")):
        sys.exit("Blocker: --external-weight must be >= 0 and > 0 only with --weighting language_reference --idf-source email")
    if external_weight > 0:  # separate train-only file; combined in memory only
        splits["train"] = splits["train"] + load_external([r for rows in splits.values() for r in rows])
    translated_weight = args.translated_weight
    if translated_weight < 0 or (translated_weight > 0 and weighting != "language_reference"):
        sys.exit("Blocker: --translated-weight must be >= 0 and > 0 only with --weighting language_reference")
    if translated_weight > 0:  # separate train-only file; combined in memory only
        splits["train"] = splits["train"] + load_translated([r for rows in splits.values() for r in rows])
    promo_weight = args.promo_weight
    if promo_weight < 0 or (promo_weight > 0 and weighting != "language_reference"):
        sys.exit("Blocker: --promo-weight must be >= 0 and > 0 only with --weighting language_reference")
    if promo_weight > 0:  # separate train-only file; combined in memory only
        splits["train"] = splits["train"] + load_promo([r for rows in splits.values() for r in rows])
    if synthetic_weight > 0:  # kept as a separate file; combined in memory only
        synthetic = load_synthetic([r for rows in splits.values() for r in rows])
        splits = {s: splits[s] + synthetic[s] for s in splits}
    for s, rows in splits.items():
        print(s, dict(sorted(Counter(f"{r['label']}/{r['language']}/{r['source_type']}" for r in rows).items())))
    train, validation = splits["train"], splits["validation"]

    # Selection on validation only
    reference = joblib.load(REFERENCE)  # trusted project file, read only
    ref_val = by_language(reference["pipeline"], validation)
    print(f"\nreference validation macro F1: en {ref_val['en']['macro_f1']:.4f}, ar {ref_val['ar']['macro_f1']:.4f}")
    candidates = {}
    for w in tweet_weights:
        pipeline = fit(train, w, synthetic_weight, weighting, idf_source, args.C, en_synthetic_weight, external_weight,
                       args.char_ngrams, args.arabic_normalize, translated_weight, promo_weight)
        candidates[w] = (pipeline, by_language(pipeline, validation, args.arabic_normalize))
        v = candidates[w][1]
        print(f"tweet weight {w}: validation macro F1 en {v['en']['macro_f1']:.4f}, ar {v['ar']['macro_f1']:.4f}")
    eligible = [w for w in tweet_weights if candidates[w][1]["en"]["macro_f1"] >= ref_val["en"]["macro_f1"] - SELECTION_MARGIN]
    chosen = (max(eligible, key=lambda w: (candidates[w][1]["ar"]["macro_f1"], candidates[w][1]["en"]["macro_f1"]))
              if eligible else max(tweet_weights, key=lambda w: candidates[w][1]["en"]["macro_f1"]))
    pipeline, val = candidates[chosen]
    print(f"chosen tweet weight: {chosen} ({'within margin of reference' if eligible else 'no candidate within margin; best English'})")

    for part in ("all", "en", "ar"):
        show(f"validation, {part}: candidate", val[part])

    # Single final evaluation on test (skipped with --skip-test)
    test, met = None, None
    if not args.skip_test:
        test = by_language(pipeline, splits["test"], args.arabic_normalize)
        ref_test = {"all": reference["metadata"]["metrics"]["test"], "en": reference["metadata"]["metrics"]["test_en"],
                    "ar": reference["metadata"]["metrics"]["test_ar"]}  # stored when the reference was trained
        for part in ("all", "en", "ar"):
            show(f"test, {part}: candidate", test[part])
            show(f"test, {part}: reference (stored)", ref_test[part])
        if "ar_synthetic" in test:
            show("test, ar_synthetic (separate slice; not used for selection or the gate)", test["ar_synthetic"])
        for name, m in (("candidate", test["en"]), ("reference", ref_test["en"])):
            ham_row = m["confusion"][0]
            print(f"English ham errors, {name}: ham->spam {ham_row[1]}, ham->phishing {ham_row[2]}")
        met = test["en"]["macro_f1"] >= TARGET_EN_TEST_MACRO_F1
        print(f"\nTarget English test macro F1 >= {TARGET_EN_TEST_MACRO_F1}: {'MET' if met else 'NOT MET'} ({test['en']['macro_f1']:.4f})")
    else:
        print("\n--skip-test: the test split was not evaluated")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    meta = {
        "variant": "B", "name": out.stem, "labels": LABELS, "seed": exp.SEED,
        "input_function": "email_preprocessing.model_input_from_raw + remove_dates",
        "preprocessing_version": PREPROCESSING_VERSION, "sklearn_version": sklearn.__version__,
        "trained_on": f"{DATASET.relative_to(exp.PROJECT_ROOT).as_posix()} (split=train; includes source_type=arabic_tweet)",
        "data_sha256": exp.sha256(DATASET), "trained_at": stamp, "synthetic_weight": synthetic_weight,
        "weighting": weighting, "arabic_alpha": ARABIC_ALPHA if weighting != "class" else None,
        "idf_source": idf_source, "tweet_weight_fixed": args.tweet_weight is not None,
        "C": args.C if args.C is not None else 1.0, "test_evaluated": not args.skip_test,
        "en_synthetic_weight": en_synthetic_weight, "external_weight": external_weight, "translated_weight": translated_weight,
        "promo_weight": promo_weight,
        "promo_dataset": (f"{PROMO_DATASET.relative_to(exp.PROJECT_ROOT).as_posix()} "
                          f"(sha256 {exp.sha256(PROMO_DATASET)}; ids {sorted(PROMO_APPROVED_IDS)})") if promo_weight > 0 else None,
        "translated_dataset": (f"{TRANSLATED_DATASET.relative_to(exp.PROJECT_ROOT).as_posix()} "
                               f"(sha256 {exp.sha256(TRANSLATED_DATASET)})") if translated_weight > 0 else None,
        "char_ngrams": list(CHAR_NGRAMS) if args.char_ngrams else None, "arabic_normalize": args.arabic_normalize,
        "app_compatible": not args.arabic_normalize,  # the app sends raw subject/body without Arabic normalization
        "external_dataset": f"{EXTERNAL_DATASET.name} (sha256 {EXTERNAL_SHA256}; internal experiments only)" if external_weight > 0 else None,
        "en_synthetic_dataset": (f"{EN_SYNTHETIC_DATASET.relative_to(exp.PROJECT_ROOT).as_posix()} "
                                 f"(sha256 {exp.sha256(EN_SYNTHETIC_DATASET)})") if en_synthetic_weight > 0 else None,
        "synthetic_dataset": (f"{SYNTHETIC_DATASET.relative_to(exp.PROJECT_ROOT).as_posix()} "
                              f"(sha256 {exp.sha256(SYNTHETIC_DATASET)})") if synthetic_weight > 0 else None,
        "tweet_weight": chosen, "tweet_weight_candidates": list(tweet_weights), "selection": "validation only",
        "validation_by_weight": {str(w): c[1] for w, c in candidates.items()}, "reference": REFERENCE.name,
        "metrics": {"validation": val, "test": test}, "target_en_test_macro_f1_met": met,
        "status": "experimental candidate; not loaded by the app",
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    joblib.dump({"pipeline": pipeline, "metadata": meta}, tmp)
    os.rename(tmp, out)  # new file only; refuses to replace an existing one
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
