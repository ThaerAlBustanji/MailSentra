"""
First controlled ham/spam training experiment on the finalized dataset.

Two variants, trained from scratch on datasets/final_email_train.csv only:
  A  baseline: email_preprocessing.model_input_from_raw()
  B  no dates: the same, then numeric dates (for example 12/05/2000, 5-6-01)
     and 4-digit numbers 1900-2099 are removed from the model input. This also
     removes quantities in that range, which is accepted for this comparison.
Both use the current TF-IDF settings plus LogisticRegression with
class_weight="balanced". The variant is chosen on validation only (rule below),
and only that variant is evaluated once on datasets/final_email_test.csv.

The current model (models/email_classifier.joblib) is compared only on
records with in_legacy_train == "no"; its "suspicious" prediction is read as
spam, which is approximate because "suspicious" also covers phishing.

Saved models contain only the vectorizer and classifier. Their input must be
built with the documented preprocessing (stored in each file's metadata):
model_input_from_raw() for A, plus remove_dates() for B. Custom functions are
not pickled, so the files load without this script.

Experimental models and results go to new files under models/experiments/;
nothing existing is overwritten and the app is not connected to them.

Run from the project root:
    .venv\\Scripts\\python.exe scripts\\train_spam_experiment.py [--skip-test] [--out DIR]
"""

import argparse
import csv
import hashlib
import json
import os
import re
import sys
from datetime import date
from pathlib import Path

import joblib
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent))
from email_preprocessing import PREPROCESSING_VERSION, model_input_from_raw  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASETS = PROJECT_ROOT / "datasets"
CURRENT_MODEL = PROJECT_ROOT / "models" / "email_classifier.joblib"
DEFAULT_OUT = PROJECT_ROOT / "models" / "experiments"
SPLIT_FILES = {name: DATASETS / f"final_email_{name}.csv" for name in ("train", "validation", "test")}
EXPECTED_COLUMNS = ["text", "label", "source", "source_id", "group_id", "group_size", "in_legacy_train"]
LABELS = ["ham", "spam"]
SEED = 42
TIE_MARGIN = 0.01  # within this validation macro-F1 difference, prefer B (less reliance on dates)

YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
NUMERIC_DATE = re.compile(r"\b\d{1,2}\s*[/.-]\s*\d{1,2}\s*[/.-]\s*\d{2,4}\b")


def remove_dates(text):
    """Variant B: drop numeric dates first (they contain years), then remaining 4-digit years."""
    return YEAR.sub(" ", NUMERIC_DATE.sub(" ", text))


def preprocess_a(texts):
    return [model_input_from_raw(t) for t in texts]


def preprocess_b(texts):
    return [remove_dates(model_input_from_raw(t)) for t in texts]


VARIANTS = {
    "A": ("ham_spam_A_baseline", preprocess_a,
          "email_preprocessing.model_input_from_raw(text): subject + newline + body; NFKC; "
          "line endings unified; spaces collapsed; URLs, addresses, numbers, and names kept."),
    "B": ("ham_spam_B_no_dates", preprocess_b,
          "Variant A's input, then numeric dates (d/m/y with / . or -) and 4-digit numbers 1900-2099 "
          "(years, and any quantities in that range) replaced by a space. Other numbers are kept."),
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_pipeline():
    return Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, strip_accents="unicode", ngram_range=(1, 2),
                                  min_df=2, max_df=0.95, sublinear_tf=True)),
        ("classifier", LogisticRegression(max_iter=1000, random_state=SEED, class_weight="balanced")),
    ])


def load(name):
    path = SPLIT_FILES[name]
    with open(path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames != EXPECTED_COLUMNS:
            sys.exit(f"Blocker: {path.name} has columns {reader.fieldnames}, expected {EXPECTED_COLUMNS}")
        rows = list(reader)
    if {r["label"] for r in rows} - set(LABELS) or {r["in_legacy_train"] for r in rows} - {"yes", "no"}:
        sys.exit(f"Blocker: {path.name} has unexpected label or in_legacy_train values")
    return rows


def metrics(y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=LABELS, zero_division=0)
    m = confusion_matrix(y_true, y_pred, labels=LABELS)
    return {
        "n": len(y_true),
        "spam_precision": float(p[1]), "spam_recall": float(r[1]), "spam_f1": float(f[1]),
        "ham_precision": float(p[0]), "ham_recall": float(r[0]), "ham_f1": float(f[0]),
        "macro_f1": float((f[0] + f[1]) / 2),
        "confusion": m.tolist(),  # rows = actual [ham, spam], columns = predicted [ham, spam]
    }


def metric_table(results):
    lines = ["| Model | n | spam P | spam R | spam F1 | ham P | ham R | macro F1 | confusion [[hh, hs], [sh, ss]] |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name, m in results.items():
        lines.append(f"| {name} | {m['n']} | {m['spam_precision']:.4f} | {m['spam_recall']:.4f} | {m['spam_f1']:.4f} | "
                     f"{m['ham_precision']:.4f} | {m['ham_recall']:.4f} | {m['macro_f1']:.4f} | {m['confusion']} |")
    return lines


def top_features(pipeline, k=15):
    names = pipeline.named_steps["tfidf"].get_feature_names_out()
    coef = pipeline.named_steps["classifier"].coef_[0]  # positive = spam (classes_ sorted: ham, spam)
    order = coef.argsort()
    spam = [f"`{names[i]}` ({coef[i]:+.2f})" for i in order[::-1][:k]]
    ham = [f"`{names[i]}` ({coef[i]:+.2f})" for i in order[:k]]
    return spam, ham


def current_model_metrics(rows):
    """Current binary model on unseen records only; 'suspicious' read as spam (approximate)."""
    model = joblib.load(CURRENT_MODEL)  # trusted project model
    unseen = [r for r in rows if r["in_legacy_train"] == "no"]
    raw = model.predict([model_input_from_raw(r["text"]) for r in unseen])
    pred = ["spam" if str(p) == "suspicious" else "ham" for p in raw]
    return unseen, metrics([r["label"] for r in unseen], pred)


def predict(variant, pipeline, rows):
    return list(pipeline.predict(VARIANTS[variant][1]([r["text"] for r in rows])))


def main():
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--skip-test", action="store_true", help="dry run: do not touch the test split")
    args = parser.parse_args()

    out = args.out
    paths = {v: out / f"{VARIANTS[v][0]}.joblib" for v in VARIANTS}
    report_path, metrics_path = out / "ham_spam_experiment_report.md", out / "ham_spam_experiment_metrics.json"
    existing = [p for p in [*paths.values(), report_path, metrics_path] if p.exists()]
    if existing:
        sys.exit("Stopping: outputs already exist, not overwriting: " + ", ".join(p.name for p in existing))
    experiments = DEFAULT_OUT.resolve()
    if out.resolve() != experiments and experiments not in out.resolve().parents:
        sys.exit(f"Experimental outputs must be inside {DEFAULT_OUT}.")
    if any(p.resolve() == CURRENT_MODEL.resolve() for p in paths.values()):
        sys.exit("Refusing to write over the current model.")

    csv.field_size_limit(2**31 - 1)
    data_hashes = {name: sha256(path) for name, path in SPLIT_FILES.items()}
    train, validation = load("train"), load("validation")
    y_train, y_val = [r["label"] for r in train], [r["label"] for r in validation]

    models, val_results = {}, {}
    for v, (_, preprocess, _) in VARIANTS.items():
        pipeline = build_pipeline()
        pipeline.fit(preprocess([r["text"] for r in train]), y_train)  # training split only
        models[v] = pipeline
        val_results[v] = metrics(y_val, predict(v, pipeline, validation))

    # Selection on validation only.
    a, b = val_results["A"]["macro_f1"], val_results["B"]["macro_f1"]
    selected = "B" if b >= a - TIE_MARGIN else "A"
    reason = (f"B chosen: validation macro F1 {b:.4f} vs A {a:.4f} (B within {TIE_MARGIN} of A or better; "
              "B relies less on date artifacts)" if selected == "B"
              else f"A chosen: validation macro F1 {a:.4f} exceeds B {b:.4f} by more than {TIE_MARGIN}")

    # Comparison with the current model on validation records it has not seen.
    val_unseen, current_val = current_model_metrics(validation)
    val_unseen_results = {v: metrics([r["label"] for r in val_unseen], predict(v, models[v], val_unseen))
                          for v in VARIANTS}
    val_unseen_results["current model (suspicious read as spam)"] = current_val

    test_results = None
    if not args.skip_test:
        test = load("test")
        test_results = {f"{selected} (selected), full test": metrics([r["label"] for r in test],
                                                                     predict(selected, models[selected], test))}
        test_unseen, current_test = current_model_metrics(test)
        test_results[f"{selected} (selected), unseen by current model"] = metrics(
            [r["label"] for r in test_unseen], predict(selected, models[selected], test_unseen))
        test_results["current model (suspicious read as spam), unseen"] = current_test

    out.mkdir(parents=True, exist_ok=True)
    for v, pipeline in models.items():
        meta = {
            "variant": v, "name": VARIANTS[v][0], "preprocessing": VARIANTS[v][2],
            "input_function": "email_preprocessing.model_input_from_raw" + (" + remove_dates" if v == "B" else ""),
            "preprocessing_version": PREPROCESSING_VERSION, "labels": LABELS, "seed": SEED,
            "trained_on": "datasets/final_email_train.csv", "data_sha256": data_hashes,
            "sklearn_version": sklearn.__version__, "status": "experimental; not connected to the application",
        }
        tmp = paths[v].with_name(paths[v].name + ".tmp")
        joblib.dump({"pipeline": pipeline, "metadata": meta}, tmp)
        os.rename(tmp, paths[v])  # fails instead of overwriting

    spam_a, ham_a = top_features(models["A"])
    spam_b, ham_b = top_features(models["B"])
    lines = [
        "# Ham/spam training experiment: A (baseline) vs B (no dates)",
        "",
        f"Run {date.today().isoformat()} with `scripts/train_spam_experiment.py`. Experimental only; "
        "the application still uses `models/email_classifier.joblib`, which was not changed.",
        "",
        "## Setup",
        "",
        f"- Training: `datasets/final_email_train.csv` ({len(train):,} rows). Validation: "
        f"`datasets/final_email_validation.csv` ({len(validation):,}). Test: `datasets/final_email_test.csv` "
        + ("(evaluated once, selected variant only)." if test_results else "(not used: dry run)."),
        "- Data SHA-256: " + ", ".join(f"{n} `{h[:16]}…`" for n, h in data_hashes.items()),
        "- Vectorizer and classifier fitted on the training split only.",
        "- Model: TF-IDF (lowercase, strip_accents=unicode, word 1-2 grams, min_df=2, max_df=0.95, sublinear_tf) "
        f"+ LogisticRegression(max_iter=1000, class_weight=\"balanced\", random_state={SEED}); decision threshold 0.5.",
        f"- **Variant A**: {VARIANTS['A'][2]}",
        f"- **Variant B**: {VARIANTS['B'][2]}",
        f"- Selection rule (fixed before running): higher validation macro F1; within {TIE_MARGIN}, prefer B.",
        "",
        "## Validation (all records)",
        "",
        *metric_table({f"A ({VARIANTS['A'][0]})": val_results["A"], f"B ({VARIANTS['B'][0]})": val_results["B"]}),
        "",
        f"**Selected: {selected}.** {reason}.",
        "",
        "## Validation, records unseen by the current model (`in_legacy_train` = no)",
        "",
        *metric_table(val_unseen_results),
        "",
        "The current model predicts `ham`/`suspicious`; `suspicious` was read as spam. That is approximate, "
        "because `suspicious` also covers phishing.",
        "",
    ]
    if test_results:
        lines += ["## Test (selected variant, evaluated once)", "", *metric_table(test_results), ""]
    lines += [
        "## Strongest features",
        "",
        f"- A, towards spam: {', '.join(spam_a)}",
        f"- A, towards ham: {', '.join(ham_a)}",
        f"- B, towards spam: {', '.join(spam_b)}",
        f"- B, towards ham: {', '.join(ham_b)}",
        "",
        "## Limitations",
        "",
        "- **Single source:** all data comes from `Spam Email.csv` (Enron-Spam style). Ham is mostly Enron business "
        "mail, so scores measure separation within this corpus, not performance on real-world mailboxes.",
        "- **No URLs or email addresses** exist in either class, so neither model learned anything about links. "
        "That is a major gap for spam and phishing in practice.",
        "- Removing dates (B) does not remove other corpus artifacts, such as Enron vocabulary and forwarded-header text.",
        "- No phishing class. The comparison with the current model is approximate (`suspicious` read as spam).",
        "- One test evaluation, default threshold, no confidence intervals: small differences are not meaningful.",
        "",
    ]
    tmp = report_path.with_name(report_path.name + ".tmp")
    tmp.write_text("\n".join(lines), encoding="utf-8")
    os.rename(tmp, report_path)
    tmp = metrics_path.with_name(metrics_path.name + ".tmp")
    tmp.write_text(json.dumps({"validation": val_results, "validation_unseen": val_unseen_results,
                               "selected": selected, "selection_reason": reason, "test": test_results,
                               "data_sha256": data_hashes}, indent=2), encoding="utf-8")
    os.rename(tmp, metrics_path)

    print("\n".join(lines[lines.index("## Validation (all records)"):lines.index("## Strongest features")]))
    print(f"Saved: {', '.join(str(p) for p in [*paths.values(), report_path, metrics_path])}")


if __name__ == "__main__":
    main()
