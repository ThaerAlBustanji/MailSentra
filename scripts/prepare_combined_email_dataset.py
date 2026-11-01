"""
Build candidate ham/spam training data from the existing email split and Spam Email.csv.

Sources (only read, never modified):
  datasets/train.csv       ham / suspicious  (current training split)
  datasets/test.csv        ham / suspicious  (current test split; used only to exclude overlap)
  datasets/Spam Email.csv  ham / spam        (Mail and Label columns must agree)

Records are grouped by a canonical key used only for duplicate detection; the
stored text is always the original. Per group:
  - any member from test.csv          -> excluded (keeps test.csv unseen)
  - ham together with spam/suspicious -> conflict, excluded and reported
  - ham only                          -> one ham candidate
  - spam (optionally with suspicious) -> one spam candidate; the label comes
                                         from Spam Email.csv's documented label
  - suspicious only                   -> unresolved, excluded (spam or phishing unknown)
No labels are inferred from keywords or AI. The Arabic tweet dataset is not used.

Run from the project root:
    .venv\\Scripts\\python.exe scripts\\prepare_combined_email_dataset.py
"""

import argparse
import csv
import hashlib
import os
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASETS = PROJECT_ROOT / "datasets"
OUTPUT_HEADER = ["text", "label", "source", "source_row", "group_id", "group_size"]
SPAM_EMAIL_LABELS = {("ham", "0"): "ham", ("spam", "1"): "spam"}
SHORT_KEY = 30  # groups with shorter keys are reported (possible coincidental matches)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_key(text):
    """Duplicate-detection key: NFKC, no leading 'Subject:', no punctuation, collapsed spaces, case-folded."""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"^\s*subject\s*:\s*", "", text, flags=re.I)
    return " ".join(re.sub(r"[^\w]+", " ", text).split()).casefold()


def read_split(path, source):
    with open(path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        if header != ["Email Text", "label"]:
            sys.exit(f"{path.name}: unexpected header {header!r}")
        records = []
        for row_no, row in enumerate(reader, start=1):
            if len(row) != 2 or row[1] not in ("ham", "suspicious"):
                sys.exit(f"{path.name} data row {row_no}: unexpected row or label; stopping rather than guessing")
            records.append({"text": row[0], "label": row[1], "source": source, "source_row": str(row_no)})
    return records


def read_spam_email(path):
    with open(path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        if header != ["ID", "Mail", "Text", "Label"]:
            sys.exit(f"{path.name}: unexpected header {header!r}")
        records = []
        for row in reader:
            label = SPAM_EMAIL_LABELS.get((row[1], row[3])) if len(row) == 4 else None
            if label is None:
                sys.exit(f"{path.name} ID {row[0] if row else '?'}: Mail/Label missing or inconsistent; "
                         "stopping rather than guessing")
            records.append({"text": row[2], "label": label, "source": path.name, "source_row": row[0]})
    return records


def build(train, test, spam_email):
    groups = defaultdict(list)
    for record in train + spam_email + test:  # fixed order makes representatives deterministic
        groups[canonical_key(record["text"])].append(record)

    candidates, excluded, conflicts, short_groups = [], Counter(), [], 0
    for group_no, (key, members) in enumerate(groups.items(), start=1):
        group_id = f"g{group_no:05d}"
        labels = {m["label"] for m in members}
        sources = Counter(m["source"] for m in members)
        if not key:
            excluded["empty canonical key"] += len(members)
            continue
        if "test.csv" in sources:
            outside = len(members) - sources["test.csv"]
            excluded["test.csv rows (never candidates)"] += sources["test.csv"]
            excluded["non-test rows sharing a group with test.csv"] += outside
            continue
        if "ham" in labels and labels & {"spam", "suspicious"}:
            excluded["rows in conflicting-label groups"] += len(members)
            conflicts.append((group_id, sorted(labels), dict(sources), len(key)))
            continue
        if labels == {"ham"}:
            chosen = members[0]
        elif "spam" in labels:
            chosen = next(m for m in members if m["label"] == "spam")
        else:
            excluded["unresolved suspicious rows (spam or phishing unknown)"] += len(members)
            continue
        excluded["duplicate rows merged into one candidate"] += len(members) - 1
        if len(key) < SHORT_KEY:
            short_groups += 1
        candidates.append({**chosen, "group_id": group_id, "group_size": str(len(members)),
                           "members": dict(sources), "labels": sorted(labels)})
    return candidates, excluded, conflicts, short_groups, groups


def validate(path, candidates, test):
    problems = []
    with open(path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        rows = list(reader)
    if header != OUTPUT_HEADER:
        problems.append(f"header {header!r}")
    if len(rows) != len(candidates):
        problems.append(f"{len(rows)} rows read back, {len(candidates)} written")
    keys = [canonical_key(r[0]) for r in rows]
    if len(keys) != len(set(keys)):
        problems.append(f"{len(keys) - len(set(keys))} repeated canonical keys")
    test_keys = {canonical_key(r["text"]) for r in test}
    if set(keys) & test_keys:
        problems.append(f"{len(set(keys) & test_keys)} candidates overlap test.csv")
    if any(r[1] not in ("ham", "spam") for r in rows):
        problems.append("labels other than ham/spam")
    if any(r[0] != c["text"] for r, c in zip(rows, candidates)):
        problems.append("texts differ from the source records")
    return rows, problems


def main():
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--output", type=Path, default=DATASETS / "combined_email_candidates.csv")
    parser.add_argument("--report", type=Path, default=DATASETS / "combined_build_report.md")
    args = parser.parse_args()
    for path in (args.output, args.report):
        if path.exists():
            sys.exit(f"{path} already exists; this script never overwrites files.")

    csv.field_size_limit(2**31 - 1)
    inputs = [DATASETS / "train.csv", DATASETS / "test.csv", DATASETS / "Spam Email.csv"]
    hashes = {p: sha256(p) for p in inputs}
    train = read_split(inputs[0], "train.csv")
    test = read_split(inputs[1], "test.csv")
    spam_email = read_spam_email(inputs[2])

    candidates, excluded, conflicts, short_groups, groups = build(train, test, spam_email)

    tmp = args.output.with_name(args.output.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(OUTPUT_HEADER)
        writer.writerows([c[k] for k in OUTPUT_HEADER] for c in candidates)
    os.rename(tmp, args.output)  # fails instead of overwriting if the file appeared meanwhile

    rows, problems = validate(args.output, candidates, test)
    unchanged = all(sha256(p) == h for p, h in hashes.items())

    # test.csv independence checks (reported, not acted on)
    train_keys = {canonical_key(r["text"]) for r in train}
    test_keys = [canonical_key(r["text"]) for r in test]
    test_train_overlap = sum(1 for k in set(test_keys) if k in train_keys)
    test_internal = len(test_keys) - len(set(test_keys))
    spam_keys = {canonical_key(r["text"]) for r in spam_email}
    test_spam_overlap = sum(1 for k in set(test_keys) if k in spam_keys)

    by_label_source = Counter((c["label"], c["source"]) for c in candidates)
    from_suspicious = sum(1 for c in candidates if "suspicious" in c["labels"])
    multi_source = sum(1 for c in candidates if len(c["members"]) > 1)
    input_counts = Counter((r["source"], r["label"]) for r in train + test + spam_email)

    lines = [
        "# Combined email candidates: build report",
        "",
        f"Generated {date.today().isoformat()} by `scripts/prepare_combined_email_dataset.py`. "
        "Candidate data for a future ham/spam model; no model was trained.",
        "",
        "## Inputs (read only; unchanged: " + str(unchanged) + ")",
        "",
        "| Source | Rows by label |",
        "|---|---|",
    ]
    for source in ("train.csv", "test.csv", "Spam Email.csv"):
        counts = {l: n for (s, l), n in input_counts.items() if s == source}
        lines.append(f"| `datasets/{source}` | " + ", ".join(f"{l} {n:,}" for l, n in sorted(counts.items())) + " |")
    lines += [
        "",
        "Label mapping: `train.csv`/`test.csv` keep `ham`; `suspicious` (from `Phishing Email`) is spam or phishing "
        "and is used only when its group also has a `spam` record from `Spam Email.csv`. "
        "`Spam Email.csv`: `ham`/`0` to ham, `spam`/`1` to spam (all rows consistent).",
        "",
        "Duplicate key (detection only; output keeps original text): NFKC, leading `Subject:` removed, "
        "punctuation removed, whitespace collapsed, case-folded.",
        "",
        f"## Output: `{args.output.relative_to(PROJECT_ROOT).as_posix()}`",
        "",
        f"**{len(candidates):,} candidates** from {len(groups):,} duplicate groups.",
        "",
        "| Label | Source of kept record | Rows |",
        "|---|---|---|",
    ]
    for (label, source), n in sorted(by_label_source.items()):
        lines.append(f"| {label} | `{source}` | {n:,} |")
    lines += [
        "",
        f"- Totals: " + ", ".join(f"{l} {n:,}" for l, n in sorted(Counter(c['label'] for c in candidates).items())),
        f"- Spam candidates whose group also contains an existing `suspicious` row: {from_suspicious:,}",
        f"- Candidates whose group spans both sources: {multi_source:,}",
        f"- Candidates with a short canonical key (< {SHORT_KEY} chars, review for coincidental matches): {short_groups:,}",
        "",
        "## Exclusions",
        "",
        "| Reason | Rows |",
        "|---|---|",
    ]
    lines += [f"| {reason} | {n:,} |" for reason, n in excluded.most_common()]
    lines += ["", f"## Conflicting-label groups ({len(conflicts)})", ""]
    lines += [f"- `{gid}`: labels {labels}, members {members}, key length {klen}" for gid, labels, members, klen in conflicts] or ["- none"]
    lines += [
        "",
        "## Can `test.csv` serve as an independent test set?",
        "",
        "- Created by `scripts/split_dataset.py` from `Phishing_Email_clean.csv` (stratified 80/20, seed 42); "
        "test rows that were near-duplicates of training rows were dropped (1 row).",
        f"- Overlap with `train.csv` under the stricter canonical key: {test_train_overlap} distinct texts; "
        f"repeated keys inside `test.csv`: {test_internal}.",
        f"- Overlap with `Spam Email.csv`: {test_spam_overlap} distinct texts; their groups were excluded from candidates, "
        "so no candidate shares a canonical key with `test.csv`.",
        "- Its labels are `ham`/`suspicious`, not `ham`/`spam`: `suspicious` rows are not spam-labeled, so `test.csv` "
        "cannot directly score a ham/spam model. It is independent of the candidates, but drawn from the same corpus "
        "as `train.csv`, so it is a held-out split rather than an external test set.",
        "",
        "## Validation",
        "",
        "- " + ("All checks passed: header, row count, ham/spam labels only, no repeated canonical key, "
                "no overlap with `test.csv`, texts identical to the source records." if not problems
                else f"{len(problems)} problem(s): " + "; ".join(problems)),
        "",
        "## Unresolved concerns",
        "",
        "- `suspicious`-only groups are excluded; they may contain both spam and phishing and need a documented label source.",
        "- Format differs by source: `Spam Email.csv` texts start with `Subject:` and keep case; existing texts do not. "
        "Harmonize before training so the model cannot learn the source.",
        "- Provenance and license of `Spam Email.csv` are unverified.",
        "- No phishing class yet; candidates are ham/spam only.",
        "- The Arabic tweet dataset was not used.",
        "",
    ]
    tmp_report = args.report.with_name(args.report.name + ".tmp")
    tmp_report.write_text("\n".join(lines), encoding="utf-8")
    os.rename(tmp_report, args.report)

    print(f"Output: {args.output}\nReport: {args.report}")
    print(f"Candidates: {len(candidates):,} | " + ", ".join(f"{l}/{s} {n:,}" for (l, s), n in sorted(by_label_source.items())))
    print("Excluded: " + "; ".join(f"{r} {n:,}" for r, n in excluded.most_common()))
    print(f"Conflicting groups: {len(conflicts)} | test.csv vs train.csv canonical overlap: {test_train_overlap}")
    print("Validation: " + ("all checks passed" if not problems else "; ".join(problems)) + f" | inputs unchanged: {unchanged}")
    return 0 if not problems and unchanged else 1


if __name__ == "__main__":
    sys.exit(main())
