"""
Build a cleaned copy of datasets/Phishing_Email.csv for binary classification.

The original file is only read, never modified. The cleaned file has two
columns, "Email Text" (original text, unchanged) and "label" ("ham" or
"suspicious").

Run from the project root:
    .venv\\Scripts\\python.exe scripts\\clean_phishing_dataset.py
"""

import argparse
import csv
import hashlib
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = PROJECT_ROOT / "datasets" / "Phishing_Email.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "datasets" / "Phishing_Email_clean.csv"

TEXT_COLUMN = "Email Text"
LABEL_COLUMN = "Email Type"
LABEL_MAP = {"Safe Email": "ham", "Phishing Email": "suspicious"}
OUTPUT_HEADER = ["Email Text", "label"]

# No real email in the dataset comes close to this (the largest is ~195,000
# characters); the malformed row is ~17 million characters of embedded data.
MAX_EMAIL_CHARS = 1_000_000
NOTEBOOK_MARKERS = ('"nbformat"', '"cell_type"')


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def malformed_reason(text):
    """Why a cell is not a single email, or "" if it looks like one."""
    if len(text) > MAX_EMAIL_CHARS:
        return f"{len(text):,} characters (limit {MAX_EMAIL_CHARS:,})"
    if all(marker in text for marker in NOTEBOOK_MARKERS):
        return "contains Jupyter notebook JSON"
    return ""


def is_empty_text(text):
    stripped = text.strip()
    return not stripped or stripped.lower() == "empty"


def clean(input_path, output_path):
    stats = Counter()
    malformed = []
    unexpected_labels = Counter()
    candidates = []  # (row_number, original_text, label)

    with open(input_path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        try:
            text_i, label_i = header.index(TEXT_COLUMN), header.index(LABEL_COLUMN)
        except ValueError:
            sys.exit(f"Expected columns {TEXT_COLUMN!r} and {LABEL_COLUMN!r}, found {header!r}")

        for line_no, row in enumerate(reader, start=2):
            stats["input rows"] += 1
            if len(row) != len(header):
                stats["rows with wrong field count"] += 1
                continue
            text, raw_label = row[text_i], row[label_i]

            reason = malformed_reason(text)
            if reason:
                malformed.append((line_no, row[0], raw_label, reason))
                continue
            if is_empty_text(text):
                stats["empty text"] += 1
                continue
            label = LABEL_MAP.get(raw_label.strip())
            if label is None:
                unexpected_labels[raw_label] += 1
                continue
            candidates.append((text, label))

    # Texts that appear with more than one label are ambiguous: drop them all.
    labels_by_text = defaultdict(set)
    for text, label in candidates:
        labels_by_text[text.strip()].add(label)
    conflicting = {key for key, labels in labels_by_text.items() if len(labels) > 1}

    seen = set()
    output_rows = []
    for text, label in candidates:
        key = text.strip()
        if key in conflicting:
            stats["rows with conflicting labels"] += 1
            continue
        if (key, label) in seen:
            stats["duplicate rows removed"] += 1
            continue
        seen.add((key, label))
        output_rows.append((text, label))

    # Write to a temporary file first so a failed run never leaves a partial output.
    tmp_path = output_path.with_name(output_path.name + ".tmp")
    with open(tmp_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(OUTPUT_HEADER)
        writer.writerows(output_rows)
    os.replace(tmp_path, output_path)

    return stats, malformed, unexpected_labels, len(conflicting), output_rows


def validate(output_path, expected_rows):
    """Reopen the output and check every rule the cleaned file must satisfy."""
    problems = []
    seen_texts = {}
    classes = Counter()
    with open(output_path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        if header != OUTPUT_HEADER:
            problems.append(f"header is {header!r}, expected {OUTPUT_HEADER!r}")
        count = 0
        for line_no, row in enumerate(reader, start=2):
            count += 1
            if len(row) != 2:
                problems.append(f"line {line_no}: {len(row)} fields")
                continue
            text, label = row
            if is_empty_text(text):
                problems.append(f"line {line_no}: blank or 'empty' text")
            if label not in LABEL_MAP.values():
                problems.append(f"line {line_no}: unexpected label {label!r}")
            if malformed_reason(text):
                problems.append(f"line {line_no}: malformed text")
            key = text.strip()
            if key in seen_texts:
                kind = "conflicting label" if seen_texts[key] != label else "duplicate text"
                problems.append(f"line {line_no}: {kind}")
            seen_texts[key] = label
            classes[label] += 1
    if count != expected_rows:
        problems.append(f"{count} rows read back, {expected_rows} written")
    return count, classes, problems


def main():
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    if args.input.resolve() == args.output.resolve():
        sys.exit("The output path must differ from the input path; the original is never overwritten.")

    csv.field_size_limit(2**31 - 1)  # the malformed row is far above the default limit
    original_hash = sha256(args.input)

    stats, malformed, unexpected, conflicts, rows = clean(args.input, args.output)
    count, classes, problems = validate(args.output, len(rows))
    unchanged = sha256(args.input) == original_hash

    print(f"Input:  {args.input}")
    print(f"Output: {args.output}\n")
    print(f"Rows before cleaning:              {stats['input rows']:,}")
    print(f"Rows with wrong field count:       {stats['rows with wrong field count']:,}")
    print(f"Malformed rows excluded:           {len(malformed):,}")
    for line_no, index, label, reason in malformed:
        print(f"  - file line {line_no:,} (index {index}, labelled {label!r}): {reason}")
    print(f"Blank or 'empty' texts excluded:   {stats['empty text']:,}")
    print(f"Unexpected labels skipped:         {sum(unexpected.values()):,}" + (f" {dict(unexpected)}" if unexpected else ""))
    print(f"Conflicting texts excluded:        {conflicts:,} ({stats['rows with conflicting labels']:,} rows)")
    print(f"Duplicate rows removed:            {stats['duplicate rows removed']:,}")
    print(f"Rows after cleaning:               {len(rows):,}")
    print(f"Class counts: " + ", ".join(f"{label} {n:,} ({n / count:.1%})" for label, n in sorted(classes.items())))
    print(f"\nValidation: {count:,} rows re-read, " + ("all checks passed" if not problems else f"{len(problems)} problem(s)"))
    for problem in problems[:20]:
        print(f"  - {problem}")
    print(f"Original dataset unchanged (SHA-256): {unchanged}")
    return 0 if not problems and unchanged else 1


if __name__ == "__main__":
    sys.exit(main())
