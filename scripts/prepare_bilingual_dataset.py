"""
Build a small bilingual (English/Arabic) experiment dataset from datasets/archive.zip.

The CSVs are read from the ZIP in memory; the archive is never modified or
extracted. Language columns are chosen by their content, because the headers of
legit-bilingual.csv are swapped. Every retained example yields two records, one
English and one Arabic, linked by the same pair_id. Texts are kept exactly as
in the source. URL/number mismatches are only reported, never fixed.

This is experimental data, not a production dataset.

Run from the project root:
    .venv\\Scripts\\python.exe scripts\\prepare_bilingual_dataset.py
"""

import argparse
import csv
import hashlib
import io
import os
import re
import sys
import zipfile
from collections import Counter
from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASETS = PROJECT_ROOT / "datasets"
SOURCES = {"legit-bilingual.csv": "ham", "phishing-bilingual.csv": "phishing"}
OUTPUT_HEADER = ["pair_id", "label", "language", "text", "source_file", "source_row"]

# From the inspection report: legit rows whose Arabic translation is cut off.
TRUNCATED = {"legit-bilingual.csv": {"37", "44", "56"}}
TRUNCATION_RATIO = 0.5  # Arabic shorter than half the English counts as truncated

ARABIC = re.compile(r"[؀-ۿݐ-ݿࢠ-ࣿﭐ-﷿ﹰ-﻿]")
LATIN = re.compile(r"[A-Za-zÀ-ɏ]")
URL = re.compile(r"https?://\S+|www\.\S+", re.I)
NUMBER = re.compile(r"\d+")
TO_ASCII_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
SENTENCE_END = (".", "!", "?", "؟", "۔", ")", '"', "”")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def arabic_share(text):
    a, l = len(ARABIC.findall(text)), len(LATIN.findall(text))
    return a / (a + l) if a + l else 0.0


def normalize(text):
    return " ".join(text.split()).casefold()


def urls(text):
    return {u.rstrip(".,;:)]}>\"'").lower() for u in URL.findall(text)}


def numbers(text):
    return set(NUMBER.findall(text.translate(TO_ASCII_DIGITS)))


def read_source(zf, name):
    rows = list(csv.reader(io.StringIO(zf.read(name).decode("utf-8-sig"), newline="")))
    header, body = rows[0], rows[1:]
    if len(header) != 3 or header[0] != "No." or any(len(r) != 3 for r in body):
        sys.exit(f"{name}: unexpected layout {header!r}")
    # Pick the Arabic column by content, not by its (possibly wrong) header.
    shares = {i: sum(arabic_share(r[i]) for r in body) / len(body) for i in (1, 2)}
    ar_i = max(shares, key=shares.get)
    en_i = 3 - ar_i
    if shares[ar_i] < 0.5 or shares[en_i] > 0.2:
        sys.exit(f"{name}: could not tell the Arabic and English columns apart")
    return header, body, en_i, ar_i


def build(zip_path):
    records, report = [], {"files": {}, "flags": [], "excluded": [], "duplicates": []}
    with zipfile.ZipFile(zip_path) as zf:
        if zf.testzip() is not None:
            sys.exit("ZIP integrity check failed")
        for name, label in SOURCES.items():
            header, body, en_i, ar_i = read_source(zf, name)
            info = report["files"][name] = {
                "label": label, "rows": len(body), "english_column": header[en_i],
                "arabic_column": header[ar_i], "excluded": Counter(), "retained": 0,
            }
            seen = {}
            for row in body:
                no, en, ar = row[0], row[en_i], row[ar_i]
                pair_id = f"{label}-{int(no):03d}"

                if not en.strip() or not ar.strip():
                    info["excluded"]["empty text"] += 1
                    report["excluded"].append((pair_id, "empty text"))
                    continue
                ratio = len(ar) / len(en)
                looks_truncated = ratio < TRUNCATION_RATIO and not ar.rstrip().endswith(SENTENCE_END)
                if no in TRUNCATED.get(name, ()):
                    if not looks_truncated:
                        sys.exit(f"{name} row {no}: expected a truncated translation, but it doesn't look truncated")
                    info["excluded"]["truncated Arabic translation"] += 1
                    report["excluded"].append((pair_id, f"truncated Arabic translation ({len(ar):,} vs {len(en):,} chars)"))
                    continue
                if looks_truncated:
                    report["flags"].append((pair_id, f"Arabic may be truncated ({len(ar):,} vs {len(en):,} chars)"))
                if arabic_share(ar) < 0.5:
                    report["flags"].append((pair_id, f"Arabic text is mixed: {arabic_share(ar):.0%} Arabic letters "
                                                     "(names, links, or technical terms left in Latin script)"))

                key = (normalize(en), normalize(ar))
                if key in seen:
                    info["excluded"]["repeated text (kept first occurrence)"] += 1
                    report["duplicates"].append((pair_id, seen[key]))
                    continue
                seen[key] = pair_id

                en_urls, ar_urls = urls(en), urls(ar)
                if en_urls != ar_urls:
                    report["flags"].append((pair_id, f"URLs differ (English {len(en_urls)}, Arabic {len(ar_urls)}, "
                                                     f"shared {len(en_urls & ar_urls)})"))
                en_nums, ar_nums = numbers(en), numbers(ar)
                if en_nums != ar_nums:
                    report["flags"].append((pair_id, f"numbers differ (only in English {len(en_nums - ar_nums)}, "
                                                     f"only in Arabic {len(ar_nums - en_nums)})"))

                records.append([pair_id, label, "en", en, name, no])
                records.append([pair_id, label, "ar", ar, name, no])
                info["retained"] += 1

    # The same text must never appear in both classes.
    labels_by_text = {}
    for pair_id, label, _, text, _, _ in records:
        labels_by_text.setdefault(normalize(text), set()).add(label)
    conflicts = sum(1 for labels in labels_by_text.values() if len(labels) > 1)
    if conflicts:
        sys.exit(f"{conflicts} texts appear under both labels; resolve before using the data")
    return records, report


def validate(output_path, expected, zip_path):
    """Reopen the output and check pairing, labels, languages, and texts against the source."""
    problems = []
    with open(output_path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        rows = list(reader)
    if header != OUTPUT_HEADER:
        problems.append(f"header {header!r}")
    if rows != expected:
        problems.append("rows read back differ from rows written")

    pairs = {}
    for pair_id, label, language, text, source, no in rows:
        pairs.setdefault(pair_id, []).append((label, language, text, source, no))
        if label not in ("ham", "phishing"):
            problems.append(f"{pair_id}: label {label!r}")
        # Arabic records may keep names, links, or terms in Latin script, so only
        # require clearly Arabic text there; English records must be Latin.
        if language == "ar" and arabic_share(text) <= 0.2 or language == "en" and arabic_share(text) > 0.2:
            problems.append(f"{pair_id}: {language} text has the wrong script")
    for pair_id, members in pairs.items():
        if sorted(m[1] for m in members) != ["ar", "en"] or len({m[0] for m in members}) != 1:
            problems.append(f"{pair_id}: not exactly one English and one Arabic record with one label")
        elif normalize(members[0][2]) == normalize(members[1][2]):
            problems.append(f"{pair_id}: Arabic and English texts are identical")

    # Texts must be byte-identical to the source cells.
    with zipfile.ZipFile(zip_path) as zf:
        source_cells = {}
        for name in SOURCES:
            _, body, en_i, ar_i = read_source(zf, name)
            for r in body:
                source_cells[(name, r[0], "en")] = r[en_i]
                source_cells[(name, r[0], "ar")] = r[ar_i]
    changed = sum(1 for _, _, language, text, source, no in rows if source_cells[(source, no, language)] != text)
    if changed:
        problems.append(f"{changed} texts differ from the source")
    return rows, pairs, problems


def write_report(path, zip_path, output_path, report, rows, problems, zip_unchanged):
    per_class_language = Counter((label, language) for _, label, language, *_ in rows)
    lines = [
        "# Bilingual experiment dataset: quality report",
        "",
        f"Generated {date.today().isoformat()} by `scripts/prepare_bilingual_dataset.py`. "
        "Experimental data only; not suitable for production use.",
        "",
        f"- Source: `{zip_path.relative_to(PROJECT_ROOT).as_posix()}` (read in memory; unchanged: {zip_unchanged})",
        f"- Output: `{output_path.relative_to(PROJECT_ROOT).as_posix()}` (UTF-8, columns: {', '.join(OUTPUT_HEADER)})",
        f"- Provenance and license of the archive are unknown.",
        "",
        "## Column mapping (by content)",
        "",
        "| File | Label | English text from column | Arabic text from column |",
        "|---|---|---|---|",
    ]
    for name, info in report["files"].items():
        lines.append(f"| {name} | {info['label']} | `{info['english_column']}` | `{info['arabic_column']}` |")
    lines += ["", "## Rows per class", "",
              "| Class | Source rows | Excluded | Retained pairs | English records | Arabic records |",
              "|---|---|---|---|---|---|"]
    for name, info in report["files"].items():
        excluded = sum(info["excluded"].values())
        lines.append(f"| {info['label']} | {info['rows']} | {excluded} | {info['retained']} | "
                     f"{per_class_language[(info['label'], 'en')]} | {per_class_language[(info['label'], 'ar')]} |")
    total = len(rows)
    lines += ["", f"Total: {total // 2} pairs, {total} records.", "", "## Excluded rows", ""]
    lines += [f"- `{pair_id}`: {reason}" for pair_id, reason in report["excluded"]] or ["- none"]
    lines += ["", "## Duplicate handling", "",
              "Pairs whose normalized English and Arabic text (trimmed, whitespace collapsed, case-folded) "
              "repeat an earlier pair were removed; the first occurrence was kept.", ""]
    lines += [f"- `{dup}` removed (same text as `{kept}`)" for dup, kept in report["duplicates"]] or ["- none"]
    lines += ["", "## Flagged pairs (kept unchanged; review before relying on them)", "",
              "URLs and numbers are compared between the English and Arabic text of each pair "
              "(Arabic-Indic digits are compared as ASCII digits).", ""]
    lines += [f"- `{pair_id}`: {reason}" for pair_id, reason in report["flags"]] or ["- none"]
    lines += ["", "## Validation", ""]
    lines += ["- All checks passed: every pair has one English and one Arabic record with one label; "
              "English records are Latin script and Arabic records clearly Arabic (mixed ones are flagged above); "
              "the two texts of a pair differ; texts are byte-identical to the source; no text appears under both labels."
              if not problems else f"- {len(problems)} problem(s):"]
    lines += [f"  - {p}" for p in problems[:20]]
    pair_counts = " and ".join(f"{info['retained']} {info['label']}" for info in report["files"].values())
    lines += ["", "## Notes for the experiment", "",
              "- Keep both records of a `pair_id` in the same split (train or test); they are translations of one example.",
              "- The Arabic text appears to be translated from English, so it may not reflect natively written Arabic emails.",
              "- Only the message body is available; there are no separate sender or subject fields.",
              f"- {pair_counts} pairs are too few for anything beyond a controlled experiment.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--zip", type=Path, default=DATASETS / "archive.zip")
    parser.add_argument("--output", type=Path, default=DATASETS / "bilingual_experiment.csv")
    parser.add_argument("--report", type=Path, default=DATASETS / "bilingual_experiment_report.md")
    args = parser.parse_args()

    for path in (args.output, args.report):
        if path.exists():
            sys.exit(f"{path} already exists; this script never overwrites files.")

    zip_hash = sha256(args.zip)
    records, report = build(args.zip)

    tmp = args.output.with_name(args.output.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(OUTPUT_HEADER)
        writer.writerows(records)
    os.rename(tmp, args.output)  # fails instead of overwriting if the file appeared meanwhile

    rows, pairs, problems = validate(args.output, records, args.zip)
    zip_unchanged = sha256(args.zip) == zip_hash
    write_report(args.report, args.zip, args.output, report, rows, problems, zip_unchanged)

    print(f"Output: {args.output}")
    print(f"Report: {args.report}")
    print(f"{len(pairs)} pairs, {len(rows)} records | excluded: "
          + ", ".join(f"{info['label']} {sum(info['excluded'].values())}" for info in report["files"].values())
          + f" | flagged pairs: {len({p for p, _ in report['flags']})}")
    print("Validation: " + ("all checks passed" if not problems else f"{len(problems)} problem(s)"))
    print(f"ZIP unchanged: {zip_unchanged}")
    return 0 if not problems and zip_unchanged else 1


if __name__ == "__main__":
    sys.exit(main())
