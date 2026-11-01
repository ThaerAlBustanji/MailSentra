"""
Export every English spam email of the training dataset to a separate CSV for manual translation.

Source: datasets/three_class_bilingual_with_tweets.csv (the dataset the active model was trained on).
Selected rows: label == "spam" and language == "en" (Arabic tweets and all ham/phishing are excluded).
The subject is split from the leading "Subject:" line with email_preprocessing.split_subject();
subject and body are written exactly as stored, with no translation or cleanup. Empty emails
and exact duplicate texts are skipped. The source dataset is only read; the output is never
overwritten.

The `split` column is kept: the export contains train, validation and test emails, and
translations of validation/test emails must not be used for training.

Run from the project root:
    .venv\\Scripts\\python.exe scripts\\extract_english_spam_for_translation.py
"""

import csv
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from email_preprocessing import split_subject  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOURCE = PROJECT_ROOT / "datasets" / "three_class_bilingual_with_tweets.csv"
OUT = PROJECT_ROOT / "datasets" / "english_spam_for_translation.csv"
COLUMNS = ["email_id", "source", "source_id", "split", "label", "subject", "body"]


def main():
    if OUT.exists():
        sys.exit(f"Stopping: {OUT.name} already exists; not overwriting.")
    with open(SOURCE, encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        missing = {"text", "label", "language", "source", "source_id", "split"} - set(reader.fieldnames)
        if missing:
            sys.exit(f"Blocker: {SOURCE.name} lacks columns {sorted(missing)}")
        spam = [r for r in reader if r["label"] == "spam" and r["language"] == "en"]

    skipped, seen, out = Counter(), set(), []
    for r in spam:
        if not r["text"].strip():
            skipped["empty"] += 1
            continue
        if r["text"] in seen:
            skipped["exact duplicate"] += 1
            continue
        seen.add(r["text"])
        subject, body = split_subject(r["text"])
        out.append({"email_id": f"{r['source']}#{r['source_id']}", "source": r["source"], "source_id": r["source_id"],
                    "split": r["split"], "label": r["label"], "subject": subject, "body": body})
    if len({r["email_id"] for r in out}) != len(out):
        sys.exit("Blocker: email IDs are not unique")

    tmp = OUT.with_name(OUT.name + ".tmp")
    with open(tmp, "w", encoding="utf-8-sig", newline="") as fh:  # BOM so spreadsheet tools read the UTF-8 text correctly
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(out)
    os.rename(tmp, OUT)

    print(f"source dataset: {SOURCE.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"English spam emails found: {len(spam)}")
    print(f"exported: {len(out)} -> {OUT.relative_to(PROJECT_ROOT).as_posix()} (by split: {dict(Counter(r['split'] for r in out))})")
    print(f"skipped: {sum(skipped.values())} {dict(skipped)}")


if __name__ == "__main__":
    main()
