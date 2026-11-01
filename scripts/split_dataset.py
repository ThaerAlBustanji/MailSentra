"""
Split datasets/Phishing_Email_clean.csv into stratified train and test CSV files.

scikit-learn is not installed in this project, so the split is implemented
with the standard library: rows are grouped by label, each group is shuffled
with a fixed seed, and the same share of every group goes to the test set.
Test rows whose normalized text (see normalize()) also appears in the
training set are then removed from the test set; if such a pair has
conflicting labels, the script stops without writing anything.
The input file is only read, never modified.

Run from the project root:
    .venv\\Scripts\\python.exe scripts\\split_dataset.py
"""

import argparse
import csv
import hashlib
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASETS = PROJECT_ROOT / "datasets"
HEADER = ["Email Text", "label"]
LABELS = {"ham", "suspicious"}
TEST_SIZE = 0.20
RANDOM_STATE = 42


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_rows(path):
    with open(path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        if header != HEADER:
            sys.exit(f"{path.name}: expected header {HEADER!r}, found {header!r}")
        return [tuple(row) for row in reader]


def normalize(text):
    """Near-duplicate key: trimmed, consecutive whitespace collapsed, Unicode case-folded."""
    return " ".join(text.split()).casefold()


def drop_cross_split_duplicates(train, test):
    """
    Remove test rows whose normalized text is already in the training set.

    Returns (kept_test, dropped, conflicts); conflicts lists test rows whose
    training copy has a different label, which must be resolved by a person.
    """
    train_lines = defaultdict(list)
    for line_no, (text, label) in enumerate(train, start=2):
        train_lines[normalize(text)].append((line_no, label))

    kept, dropped, conflicts = [], [], []
    for line_no, row in enumerate(test, start=2):
        matches = train_lines.get(normalize(row[0]))
        if not matches:
            kept.append(row)
        elif all(label == row[1] for _, label in matches):
            dropped.append((line_no, matches, row))
        else:
            conflicts.append((line_no, matches, row))
    return kept, dropped, conflicts


def stratified_split(rows, test_size, seed):
    """Return (train, test) with the same label proportions; rows keep their original order."""
    rng = random.Random(seed)
    by_label = defaultdict(list)
    for i, (_, label) in enumerate(rows):
        by_label[label].append(i)

    test_indices = set()
    for label in sorted(by_label):  # sorted: the result must not depend on dict order
        indices = by_label[label][:]
        rng.shuffle(indices)
        n_test = int(len(indices) * test_size + 0.5)
        test_indices.update(indices[:n_test])

    train = [row for i, row in enumerate(rows) if i not in test_indices]
    test = [row for i, row in enumerate(rows) if i in test_indices]
    return train, test


def write_rows(path, rows):
    tmp_path = path.with_name(path.name + ".tmp")  # never leave a half-written file behind
    with open(tmp_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(HEADER)
        writer.writerows(rows)
    os.replace(tmp_path, path)


def validate(path, expected):
    """Reopen a written split and check its structure and content."""
    rows = read_rows(path)
    problems = []
    for line_no, row in enumerate(rows, start=2):
        if len(row) != 2:
            problems.append(f"{path.name} line {line_no}: {len(row)} fields")
        elif not row[0].strip():
            problems.append(f"{path.name} line {line_no}: empty email text")
        elif row[1] not in LABELS:
            problems.append(f"{path.name} line {line_no}: unexpected label {row[1]!r}")
    if rows != expected:
        problems.append(f"{path.name}: content read back differs from what was written")
    return rows, problems


def distribution(rows):
    counts = Counter(label for _, label in rows)
    return ", ".join(f"{label} {counts[label]:,} ({counts[label] / len(rows):.1%})" for label in sorted(counts))


def main():
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--input", type=Path, default=DATASETS / "Phishing_Email_clean.csv")
    parser.add_argument("--train", type=Path, default=DATASETS / "train.csv")
    parser.add_argument("--test", type=Path, default=DATASETS / "test.csv")
    args = parser.parse_args()

    outputs = {args.train.resolve(), args.test.resolve()}
    if args.input.resolve() in outputs or len(outputs) != 2:
        sys.exit("Input, train, and test paths must all be different.")

    csv.field_size_limit(2**31 - 1)
    input_hash = sha256(args.input)
    rows = read_rows(args.input)

    train, test = stratified_split(rows, TEST_SIZE, RANDOM_STATE)
    test, dropped, conflicts = drop_cross_split_duplicates(train, test)
    if conflicts:
        print("Stopped: near-duplicate texts with conflicting labels across train and test.")
        print("Nothing was written; resolve these labels manually first.")
        for line_no, matches, row in conflicts:
            where = ", ".join(f"train line {n:,} ({label})" for n, label in matches)
            print(f"  - test line {line_no:,} ({row[1]}) matches {where}")
        return 1

    write_rows(args.train, train)
    write_rows(args.test, test)

    train_back, train_problems = validate(args.train, train)
    test_back, test_problems = validate(args.test, test)
    problems = train_problems + test_problems

    overlap = {normalize(t) for t, _ in train_back} & {normalize(t) for t, _ in test_back}
    if overlap:
        problems.append(f"{len(overlap)} normalized email texts appear in both train and test")
    dropped_rows = Counter(row for _, _, row in dropped)
    if Counter(train_back) + Counter(test_back) + dropped_rows != Counter(rows):
        problems.append("train + test + dropped duplicates do not add up to exactly the input rows")
    unchanged = sha256(args.input) == input_hash

    print(f"Method: stratified split by label, standard library (scikit-learn not installed), "
          f"test_size={TEST_SIZE}, seed={RANDOM_STATE}\n")
    print(f"Input  {args.input.name}: {len(rows):,} rows | {distribution(rows)}")
    print(f"Train  {args.train.name}: {len(train_back):,} rows ({len(train_back) / len(rows):.1%}) | {distribution(train_back)}")
    print(f"Test   {args.test.name}: {len(test_back):,} rows ({len(test_back) / len(rows):.1%}) | {distribution(test_back)}")
    print(f"\nTest rows dropped as near-duplicates of training rows: {len(dropped)}")
    for line_no, matches, row in dropped:
        where = ", ".join(f"train line {n:,}" for n, _ in matches)
        print(f"  - split's test line {line_no:,} ({row[1]}) matched {where}")
    print(f"Normalized email-text overlap between train and test: {len(overlap)}")
    print("Validation: " + ("all checks passed" if not problems else f"{len(problems)} problem(s)"))
    for problem in problems[:20]:
        print(f"  - {problem}")
    print(f"Input dataset unchanged (SHA-256): {unchanged}")
    return 0 if not problems and unchanged else 1


if __name__ == "__main__":
    sys.exit(main())
