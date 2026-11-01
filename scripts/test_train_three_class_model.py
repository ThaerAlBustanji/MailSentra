"""
Focused tests for synthetic Arabic email support in train_three_class_model.py (no training, no data files).

Run from the project root:
    .venv\\Scripts\\python.exe -m unittest discover -s scripts -p "test_train_three_class_model.py"
"""

import csv
import sys
from collections import Counter
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_three_class_model as t  # noqa: E402


def row(label, source_type="email", language="en", split="train", text=None, group_id="g"):
    return {"split": split, "text": text or f"{label} {source_type} {language} {split} {group_id}", "label": label,
            "language": language, "source": "s", "source_id": "id", "group_id": group_id, "pair_id": "",
            "source_type": source_type}


class FakePipeline:
    """Predicts a fixed label for every input."""

    def __init__(self, label):
        self.label = label

    def predict(self, texts):
        return [self.label] * len(texts)


class SyntheticLoadTests(unittest.TestCase):
    def write(self, rows):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "synthetic.csv"
        with open(path, "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=t.EXPECTED_COLUMNS)
            w.writeheader()
            w.writerows(rows)
        return path

    def synthetic(self, label="ham", split="train", group_id="ar_syn:ham_01", text="نص تجريبي"):
        return row(label, t.SYNTHETIC_SOURCE_TYPE, "ar", split, text, group_id)

    def test_synthetic_source_type_is_accepted_and_split(self):
        path = self.write([self.synthetic(), self.synthetic("spam", "test", "ar_syn:spam_01", "عرض تجريبي")])
        splits = t.load_synthetic([], path)
        self.assertEqual([len(splits[s]) for s in ("train", "validation", "test")], [1, 0, 1])
        self.assertIn(t.SYNTHETIC_SOURCE_TYPE, t.SOURCE_TYPES)
        self.assertTrue({"email", "arabic_tweet"} <= t.SOURCE_TYPES)

    def test_invalid_synthetic_rows_are_rejected(self):
        cases = {
            "phishing label": [self.synthetic("phishing")],
            "other source type": [row("ham", "email", "ar", text="نص")],
            "family crosses splits": [self.synthetic(), self.synthetic(split="test", text="نص آخر")],
            "empty text": [{**self.synthetic(), "text": " "}],
        }
        for name, rows in cases.items():
            with self.subTest(name), self.assertRaises(SystemExit):
                t.load_synthetic([], self.write(rows))

    def test_text_shared_with_base_dataset_is_rejected(self):
        path = self.write([self.synthetic(text="نص مكرر")])
        with self.assertRaises(SystemExit):
            t.load_synthetic([row("ham", text="نص مكرر")], path)


class WeightingTests(unittest.TestCase):
    base = [row("ham"), row("ham"), row("spam"), row("phishing"),
            row("ham", "arabic_tweet", "ar"), row("spam", "arabic_tweet", "ar")]
    synthetic = [row("ham", t.SYNTHETIC_SOURCE_TYPE, "ar"), row("spam", t.SYNTHETIC_SOURCE_TYPE, "ar")]

    def test_existing_row_weights_do_not_change_when_synthetic_rows_are_added(self):
        without = t.sample_weights(self.base, 0.05)
        with_synthetic = t.sample_weights(self.base + self.synthetic, 0.05, 0.25)
        for a, b in zip(without, with_synthetic[:len(self.base)]):
            self.assertAlmostEqual(a, b)

    def test_synthetic_row_gets_its_weight_times_the_class_factor(self):
        weights = t.sample_weights(self.base + self.synthetic, 0.05, 0.25)
        email_ham, synthetic_ham = weights[0], weights[len(self.base)]
        email_spam, synthetic_spam = weights[2], weights[len(self.base) + 1]
        self.assertAlmostEqual(synthetic_ham, 0.25 * email_ham)
        self.assertAlmostEqual(synthetic_spam, 0.25 * email_spam)
        self.assertEqual(t.sample_weights(self.synthetic + self.base, 0.05, 0.0)[:2], [0.0, 0.0])

    def test_default_synthetic_weight_is_conservative(self):
        self.assertGreater(t.SYNTHETIC_WEIGHT, 0)
        self.assertLessEqual(t.SYNTHETIC_WEIGHT, 0.25)


class LanguageWeightingTests(unittest.TestCase):
    rows = ([row("ham")] * 6 + [row("spam")] * 3 + [row("phishing")] * 1
            + [row("ham", language="ar")] * 2 + [row("phishing", language="ar")] * 2
            + [row("ham", "arabic_tweet", "ar")] * 40 + [row("spam", "arabic_tweet", "ar")] * 8)

    def totals(self, weights):
        out = Counter()
        for r, w in zip(self.rows, weights):
            out[(r["language"], r["label"])] += w
        return out

    def test_each_english_class_has_equal_total_weight(self):
        tot = self.totals(t.language_sample_weights(self.rows, 0.05))
        for label in ("ham", "spam", "phishing"):
            self.assertAlmostEqual(tot[("en", label)], 10 / 3)  # N_en / K_en

    def test_each_arabic_class_total_is_alpha_times_the_english_class_total(self):
        tot = self.totals(t.language_sample_weights(self.rows, 0.05))
        self.assertEqual(t.ARABIC_ALPHA, 0.25)
        for label in ("ham", "spam", "phishing"):
            self.assertAlmostEqual(tot[("ar", label)], t.ARABIC_ALPHA * tot[("en", label)])
        weights = t.language_sample_weights(self.rows, 0.05)
        email_ham, tweet_ham = weights[10], weights[14]
        self.assertAlmostEqual(tweet_ham, 0.05 * email_ham)  # within a cell, rows share by source weight

    def test_tweet_weight_does_not_change_english_weights(self):
        english = [i for i, r in enumerate(self.rows) if r["language"] == "en"]
        a, b = t.language_sample_weights(self.rows, 0.02), t.language_sample_weights(self.rows, 0.2)
        self.assertEqual([a[i] for i in english], [b[i] for i in english])

    def test_language_weighting_rejects_synthetic_rows(self):
        with self.assertRaises(SystemExit):
            t.language_sample_weights(self.rows + [row("ham", t.SYNTHETIC_SOURCE_TYPE, "ar")], 0.05)

    def test_default_weighting_is_unchanged_class_balancing(self):
        from sklearn.utils.class_weight import compute_sample_weight
        rows = [r for r in self.rows if r["source_type"] != "arabic_tweet"]
        self.assertEqual(t.training_weights(self.rows, 0.05), t.sample_weights(self.rows, 0.05))
        expected = compute_sample_weight("balanced", [r["label"] for r in rows])  # what class_weight="balanced" does
        for a, b in zip(t.training_weights(rows, 0.05), expected):
            self.assertAlmostEqual(a, b)
        defaults = t.build_parser().parse_args([])
        self.assertEqual((defaults.weighting, defaults.synthetic_weight, defaults.out), ("class", t.SYNTHETIC_WEIGHT, t.OUT))


class ReferenceEnglishWeightingTests(unittest.TestCase):
    rows = LanguageWeightingTests.rows

    def weights(self, tweet_weight=0.05):
        return t.reference_english_sample_weights(self.rows, tweet_weight)

    def test_english_weights_equal_the_reference_balanced_weights_over_emails(self):
        from sklearn.utils.class_weight import compute_sample_weight
        emails = [r for r in self.rows if r["source_type"] == "email"]  # what the reference was trained on
        reference = dict(zip([r["label"] for r in emails], compute_sample_weight("balanced", [r["label"] for r in emails])))
        for r, w in zip(self.rows, self.weights()):
            if r["language"] == "en":
                self.assertAlmostEqual(w, reference[r["label"]])

    def test_arabic_classes_are_balanced_at_alpha_times_the_mean_english_class_total(self):
        weights = self.weights()
        english_total = sum(w for r, w in zip(self.rows, weights) if r["language"] == "en")
        target = t.ARABIC_ALPHA * english_total / 3
        totals = Counter()
        for r, w in zip(self.rows, weights):
            if r["language"] == "ar":
                totals[r["label"]] += w
        for label in ("ham", "spam", "phishing"):
            self.assertAlmostEqual(totals[label], target)

    def test_tweet_weight_changes_only_how_arabic_cells_are_shared(self):
        a, b = self.weights(0.02), self.weights(0.2)
        english = [i for i, r in enumerate(self.rows) if r["language"] == "en"]
        self.assertEqual([a[i] for i in english], [b[i] for i in english])
        email_ham, tweet_ham = b[10], b[14]  # same Arabic ham cell
        self.assertAlmostEqual(tweet_ham, 0.2 * email_ham)
        self.assertEqual(self.weights(0.0)[14], 0.0)

    def test_rejects_synthetic_rows_and_keeps_class_as_the_default(self):
        with self.assertRaises(SystemExit):
            t.reference_english_sample_weights(self.rows + [row("ham", t.SYNTHETIC_SOURCE_TYPE, "ar")], 0.05)
        self.assertEqual(t.build_parser().parse_args([]).weighting, "class")
        self.assertEqual(t.training_weights(self.rows, 0.05), t.sample_weights(self.rows, 0.05))
        self.assertEqual(t.training_weights(self.rows, 0.05, weighting="language_reference"), self.weights())


class EmailIdfTests(unittest.TestCase):
    train = [row("ham", text="meeting agenda attached for monday"), row("ham", text="meeting notes and agenda"),
             row("spam", text="cheap offer click now offer"), row("spam", text="cheap offer today click"),
             row("phishing", text="verify your account password now"), row("phishing", text="verify account password link"),
             row("ham", "arabic_tweet", "ar", text="مباراة اليوم رائعة جدا"), row("ham", "arabic_tweet", "ar", text="مباراة اليوم رائعة"),
             row("spam", "arabic_tweet", "ar", text="تابعني الآن متابعين مجانا"), row("spam", "arabic_tweet", "ar", text="تابعني الآن مجانا"),
             row("ham", language="ar", text="اجتماع الفريق غدا"), row("phishing", language="ar", text="تحديث كلمة المرور الآن")]

    def texts(self):
        return t.exp.preprocess_b([r["text"] for r in self.train])

    def test_tweet_only_terms_stay_in_the_vocabulary(self):
        pipeline, _ = t.email_idf_pipeline(self.train, self.texts())
        vocab = pipeline.named_steps["counts"].vocabulary_
        self.assertIn("مباراة", vocab)  # occurs only in tweets
        self.assertIn("meeting", vocab)

    def test_idf_comes_only_from_email_training_rows(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        pipeline, _ = t.email_idf_pipeline(self.train, self.texts())
        vocab = pipeline.named_steps["counts"].vocabulary_
        emails = [x for r, x in zip(self.train, self.texts()) if r["source_type"] == "email"]
        settings = {k: v for k, v in t.exp.build_pipeline().named_steps["tfidf"].get_params().items() if k != "vocabulary"}
        expected = TfidfVectorizer(**settings, vocabulary=vocab).fit(emails).idf_  # same vocabulary, email rows only
        np.testing.assert_allclose(pipeline.named_steps["tfidf"].idf_, expected)
        idf = dict(zip(sorted(vocab, key=vocab.get), pipeline.named_steps["tfidf"].idf_))
        self.assertAlmostEqual(idf["مباراة"], np.log((1 + len(emails)) / 1) + 1)  # tweet-only term: email df 0, max IDF
        changed = [dict(r, text=r["text"] + " مباراة") if r["source_type"] == "arabic_tweet" else r for r in self.train]
        again, _ = t.email_idf_pipeline(changed, t.exp.preprocess_b([r["text"] for r in changed]))
        vocab2 = again.named_steps["counts"].vocabulary_
        idf2 = dict(zip(sorted(vocab2, key=vocab2.get), again.named_steps["tfidf"].idf_))
        for term in set(idf) & set(idf2):  # changing tweet text never changes a term's IDF
            self.assertAlmostEqual(idf[term], idf2[term])

    def test_split_vectorizer_equals_model_b_vectorizer_when_all_rows_are_emails(self):
        emails = [r for r in self.train if r["source_type"] == "email"]
        texts = t.exp.preprocess_b([r["text"] for r in emails])
        pipeline, matrix = t.email_idf_pipeline(emails, texts)
        reference = t.exp.build_pipeline().named_steps["tfidf"].fit(texts)
        self.assertEqual(pipeline.named_steps["counts"].vocabulary_, reference.vocabulary_)
        np.testing.assert_allclose(matrix.toarray(), reference.transform(texts).toarray())

    def test_default_pipeline_is_unchanged(self):
        defaults = t.build_parser().parse_args([])
        self.assertEqual((defaults.idf_source, defaults.tweet_weight), ("all", None))
        model = t.fit(self.train, 0.05)
        self.assertEqual([name for name, _ in model.steps], ["tfidf", "classifier"])
        self.assertIsInstance(model.named_steps["tfidf"], type(t.exp.build_pipeline().named_steps["tfidf"]))
        email_model = t.fit(self.train, 0.05, idf_source="email")
        self.assertEqual([name for name, _ in email_model.steps], ["counts", "tfidf", "classifier"])
        self.assertEqual(set(email_model.classes_), {"ham", "spam", "phishing"})


class RegularizationOptionTests(unittest.TestCase):
    def test_C_is_applied_and_defaults_are_unchanged(self):
        train = EmailIdfTests.train
        self.assertEqual(t.fit(train, 0.05, idf_source="email").named_steps["classifier"].C, 1.0)
        self.assertEqual(t.fit(train, 0.05, idf_source="email", C=4.0).named_steps["classifier"].C, 4.0)
        self.assertEqual(t.fit(train, 0.05, C=0.5).named_steps["classifier"].C, 0.5)
        defaults = t.build_parser().parse_args([])
        self.assertEqual((defaults.C, defaults.skip_test), (None, False))


class EnglishSyntheticHamTests(unittest.TestCase):
    base = LanguageWeightingTests.rows
    extra = [row("ham", t.EN_SYNTHETIC_SOURCE_TYPE, "en", text=f"your order {i} has shipped") for i in range(3)]

    def test_existing_weights_unchanged_and_synthetic_rows_use_the_ham_factor(self):
        before = t.reference_english_sample_weights(self.base, 0.05)
        after = t.reference_english_sample_weights(self.base + self.extra, 0.05, en_synthetic_weight=0.5)
        self.assertEqual(after[:len(self.base)], before)  # no English or Arabic row changes
        ham_factor = before[0]  # first base row is English ham email
        for w in after[len(self.base):]:
            self.assertAlmostEqual(w, 0.5 * ham_factor)
        self.assertEqual(t.reference_english_sample_weights(self.base + self.extra, 0.05)[len(self.base):], [0.0] * 3)

    def write(self, rows):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "en_synthetic.csv"
        with open(path, "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=t.EXPECTED_COLUMNS)
            w.writeheader()
            w.writerows(rows)
        return path

    def test_loader_accepts_only_train_only_english_ham_without_overlap(self):
        good = self.extra[:1]
        self.assertEqual(len(t.load_en_synthetic([], self.write(good))), 1)
        held_out = [row("ham", split="test", text=good[0]["text"] + " today")]
        cases = {"spam label": [dict(good[0], label="spam")], "validation split": [dict(good[0], split="validation")],
                 "Arabic": [dict(good[0], language="ar")], "wrong source type": [dict(good[0], source_type="email")]}
        for name, rows in cases.items():
            with self.subTest(name), self.assertRaises(SystemExit):
                t.load_en_synthetic([], self.write(rows))
        with self.assertRaises(SystemExit):  # near-duplicate of a held-out row
            t.load_en_synthetic(held_out, self.write(good))

    def test_idf_ignores_synthetic_rows(self):
        train = EmailIdfTests.train
        with_extra = train + self.extra
        a, _ = t.email_idf_pipeline(train, t.exp.preprocess_b([r["text"] for r in train]))
        b, _ = t.email_idf_pipeline(with_extra, t.exp.preprocess_b([r["text"] for r in with_extra]))
        va, vb = a.named_steps["counts"].vocabulary_, b.named_steps["counts"].vocabulary_
        ia = dict(zip(sorted(va, key=va.get), a.named_steps["tfidf"].idf_))
        ib = dict(zip(sorted(vb, key=vb.get), b.named_steps["tfidf"].idf_))
        for term in set(ia) & set(ib):
            self.assertAlmostEqual(ia[term], ib[term])
        self.assertEqual(t.build_parser().parse_args([]).en_synthetic_weight, 0.0)


class ExternalHamSpamTests(unittest.TestCase):
    base = LanguageWeightingTests.rows
    external = [row("ham", t.EXTERNAL_SOURCE_TYPE, "en", text="meeting moved to friday afternoon"),
                row("spam", t.EXTERNAL_SOURCE_TYPE, "en", text="huge sale on shoes this weekend only")]

    def test_external_rows_get_the_factor_times_weight_and_change_no_other_weight(self):
        before = t.reference_english_sample_weights(self.base, 0.05)
        after = t.reference_english_sample_weights(self.base + self.external, 0.05, external_weight=0.1)
        self.assertEqual(after[:len(self.base)], before)
        ham_factor, spam_factor = before[0], before[6]  # base rows 0 (en ham) and 6 (en spam)
        self.assertAlmostEqual(after[-2], 0.1 * ham_factor)
        self.assertAlmostEqual(after[-1], 0.1 * spam_factor)

    def test_external_rows_do_not_shape_vocabulary_or_idf(self):
        train = EmailIdfTests.train
        unseen = [row("spam", t.EXTERNAL_SOURCE_TYPE, "en", text="zebracoin zebracoin moonshot moonshot")] * 3
        a, ma = t.email_idf_pipeline(train, t.exp.preprocess_b([r["text"] for r in train]))
        b, mb = t.email_idf_pipeline(train + unseen, t.exp.preprocess_b([r["text"] for r in train + unseen]))
        self.assertEqual(a.named_steps["counts"].vocabulary_, b.named_steps["counts"].vocabulary_)
        np.testing.assert_allclose(a.named_steps["tfidf"].idf_, b.named_steps["tfidf"].idf_)
        self.assertNotIn("zebracoin", b.named_steps["counts"].vocabulary_)
        self.assertEqual(mb.shape[0], ma.shape[0] + 3)

    def test_loader_rejects_wrong_checksum(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "external.csv"
        with open(path, "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=t.EXPECTED_COLUMNS)
            w.writeheader()
            w.writerows(self.external)
        with self.assertRaises(SystemExit):  # any file but the recorded export is refused
            t.load_external([], path)
        self.assertEqual(t.build_parser().parse_args([]).external_weight, 0.0)


class ArabicFeatureOptionTests(unittest.TestCase):
    def test_arabic_normalization_unifies_variants_and_leaves_latin_text(self):
        self.assertEqual(t.normalize_arabic("أحمد إلى آخر مدرسةً على"), "احمد الي اخر مدرسه علي")
        self.assertEqual(t.normalize_arabic("Hello مـــرحبا"), "Hello مرحبا")
        self.assertEqual(t.prepare(["Subject: hi\nأهلاً"]), t.exp.preprocess_b(["Subject: hi\nأهلاً"]))  # default: unchanged

    def test_char_ngrams_are_fitted_on_email_rows_and_the_pipeline_predicts(self):
        train = EmailIdfTests.train
        model = t.fit(train, 0.05, idf_source="email", char_ngrams=True)
        char = model.named_steps["features"].transformer_list[1][1]
        emails = t.exp.preprocess_b([r["text"] for r in train if r["source_type"] == "email"])
        from sklearn.feature_extraction.text import TfidfVectorizer
        ref = TfidfVectorizer(analyzer="char_wb", ngram_range=t.CHAR_NGRAMS, lowercase=True, strip_accents="unicode",
                              min_df=2, max_df=0.95, sublinear_tf=True).fit(emails)
        self.assertEqual(char.vocabulary_, ref.vocabulary_)  # tweets never shape the char features
        self.assertEqual(len(model.predict(["meeting agenda", "مباراة اليوم"])), 2)
        self.assertEqual(set(model.classes_), {"ham", "spam", "phishing"})

    def test_defaults_are_unchanged(self):
        d = t.build_parser().parse_args([])
        self.assertEqual((d.char_ngrams, d.arabic_normalize), (False, False))
        self.assertEqual([n for n, _ in t.fit(EmailIdfTests.train, 0.05, idf_source="email").steps], ["counts", "tfidf", "classifier"])


class TranslatedArabicSpamTests(unittest.TestCase):
    base = LanguageWeightingTests.rows
    translated = [row("spam", t.TRANSLATED_SOURCE_TYPE, "ar", text=f"عرض خاص رقم {i}") for i in range(3)]

    def test_translated_rows_share_the_arabic_spam_total_and_change_no_other_weight(self):
        before = t.reference_english_sample_weights(self.base, 0.05)
        after = t.reference_english_sample_weights(self.base + self.translated, 0.05, translated_weight=1.0)
        english = [i for i, r in enumerate(self.base) if r["language"] == "en"]
        self.assertEqual([after[i] for i in english], [before[i] for i in english])
        total = lambda ws, rows, lab: sum(w for w, r in zip(ws, rows) if r["language"] == "ar" and r["label"] == lab)
        for lab in ("ham", "spam", "phishing"):
            self.assertAlmostEqual(total(after, self.base + self.translated, lab), total(before, self.base, lab))
        tweet_spam, translated_spam = after[len(self.base) - 1], after[-1]
        self.assertAlmostEqual(tweet_spam, 0.05 * translated_spam)  # within the cell, by source weight
        self.assertEqual(t.build_parser().parse_args([]).translated_weight, 0.0)

    def write(self, rows):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "translated.csv"
        with open(path, "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=t.EXPECTED_COLUMNS)
            w.writeheader()
            w.writerows(rows)
        return path

    def test_loader_requires_a_train_split_english_spam_original_of_the_same_group(self):
        original = dict(row("spam", split="train", text="cheap offer"), source="Spam Email.csv", source_id="1", group_id="g1")
        good = dict(row("spam", t.TRANSLATED_SOURCE_TYPE, "ar", text="عرض رخيص"), source_id="Spam Email.csv#1", group_id="g1")
        self.assertEqual(len(t.load_translated([original], self.write([good]))), 1)
        cases = {"original in test": [dict(original, split="test")], "original is ham": [dict(original, label="ham")],
                 "other group": [dict(original, group_id="g2")], "no original": []}
        for name, base in cases.items():
            with self.subTest(name), self.assertRaises(SystemExit):
                t.load_translated(base, self.write([good]))
        for name, bad in {"validation split": dict(good, split="validation"), "ham label": dict(good, label="ham")}.items():
            with self.subTest(name), self.assertRaises(SystemExit):
                t.load_translated([original], self.write([bad]))


class ApprovedPromoSpamTests(unittest.TestCase):
    base = LanguageWeightingTests.rows
    ids = sorted(t.PROMO_APPROVED_IDS)

    def promo(self, i, **kw):
        return {**row("spam", t.PROMO_SOURCE_TYPE, "ar", text=f"خصومات موسمية على منتجات مختارة رقم {i}"), "source_id": i, **kw}

    def write(self, rows):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "promo.csv"
        with open(path, "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=t.EXPECTED_COLUMNS)
            w.writeheader()
            w.writerows(rows)
        return path

    def test_promo_rows_share_the_arabic_spam_total_and_change_no_other_weight(self):
        promo = [self.promo(i) for i in self.ids]
        before = t.reference_english_sample_weights(self.base, 0.05)
        after = t.reference_english_sample_weights(self.base + promo, 0.05, promo_weight=0.5)
        english = [i for i, r in enumerate(self.base) if r["language"] == "en"]
        self.assertEqual([after[i] for i in english], [before[i] for i in english])
        total = lambda ws, rows, lab: sum(w for w, r in zip(ws, rows) if r["language"] == "ar" and r["label"] == lab)
        for lab in ("ham", "spam", "phishing"):
            self.assertAlmostEqual(total(after, self.base + promo, lab), total(before, self.base, lab))
        self.assertAlmostEqual(after[-1], after[len(self.base) - 1] * 0.5 / 0.05)  # promo vs spam tweet, same cell
        self.assertEqual(t.build_parser().parse_args([]).promo_weight, 0.0)

    def test_loader_accepts_exactly_the_five_approved_train_rows(self):
        self.assertEqual(len(t.load_promo([], self.write([self.promo(i) for i in self.ids]))), 5)
        cases = {
            "missing one ID": [self.promo(i) for i in self.ids[:4]],
            "unapproved ID": [self.promo(i) for i in self.ids[:4]] + [self.promo("synthetic-ar-spam-0001")],
            "validation split": [self.promo(i, split="validation" if i == self.ids[0] else "train") for i in self.ids],
            "phishing label": [self.promo(i, label="phishing" if i == self.ids[0] else "spam") for i in self.ids],
            "wrong source type": [self.promo(i, source_type="email" if i == self.ids[0] else t.PROMO_SOURCE_TYPE) for i in self.ids],
        }
        for name, rows in cases.items():
            with self.subTest(name), self.assertRaises(SystemExit):
                t.load_promo([], self.write(rows))
        held_out = [row("ham", language="ar", split="test", text=self.promo(self.ids[0])["text"] + " اليوم")]
        with self.assertRaises(SystemExit):  # near-duplicate of a held-out row
            t.load_promo(held_out, self.write([self.promo(i) for i in self.ids]))


class EvaluationSliceTests(unittest.TestCase):
    def test_synthetic_rows_are_a_separate_slice_excluded_from_selection_slices(self):
        rows = [row("ham", split="test"), row("ham", language="ar", split="test"),
                row("spam", t.SYNTHETIC_SOURCE_TYPE, "ar", "test"), row("ham", t.SYNTHETIC_SOURCE_TYPE, "ar", "test")]
        out = t.by_language(FakePipeline("ham"), rows)
        self.assertEqual((out["all"]["n"], out["en"]["n"], out["ar"]["n"], out["ar_synthetic"]["n"]), (2, 1, 1, 2))
        self.assertEqual(out["ar"]["per_class"]["ham"]["recall"], 1.0)  # synthetic spam miss not counted in "ar"
        self.assertEqual(out["ar_synthetic"]["per_class"]["spam"]["recall"], 0.0)

    def test_no_synthetic_slice_without_synthetic_rows(self):
        out = t.by_language(FakePipeline("ham"), [row("ham", split="test"), row("ham", language="ar", split="test")])
        self.assertNotIn("ar_synthetic", out)


if __name__ == "__main__":
    unittest.main()
