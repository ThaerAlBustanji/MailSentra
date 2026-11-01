"""
Clean datasets/MailSentra_bilingual_email_dataset_1000.csv into datasets/cleaning_review/.

The original file is only read. Outputs (new files only; the script stops if any exists):
  cleaned_bilingual_email_dataset.csv  retained rows: the 7 original columns plus
                                       is_synthetic, synthetic_id, original_line, label_review
  removed_records.csv                  every removed row: original line, reason, metadata (no message text)
  ambiguous_arabic_labels.csv          Arabic rows whose label needs review (labels are NOT changed)
  cleaning_report.md                   counts, removals, distributions, limitations

Rules, in order: drop empty bodies; drop bodies with no letters; strip the synthetic ID
marker "[مثال اصطناعي رقم AR-HAM-###]" from the body (ID kept in synthetic_id); drop exact
duplicates of subject+body (first occurrence kept; duplicates with conflicting labels are
all dropped); drop English rows whose normalized text (email_preprocessing.canonical_key)
appears in final_email_train/validation/test.csv. Nothing is generated or relabelled.

Run from the project root:
    .venv\\Scripts\\python.exe scripts\\clean_bilingual_1000_dataset.py
"""

import csv
import hashlib
import os
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from email_preprocessing import canonical_key  # noqa: E402  (same normalized key as the final splits)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASETS = PROJECT_ROOT / "datasets"
SOURCE = DATASETS / "MailSentra_bilingual_email_dataset_1000.csv"
OUT_DIR = DATASETS / "cleaning_review"
CLEANED = OUT_DIR / "cleaned_bilingual_email_dataset.csv"
REMOVED = OUT_DIR / "removed_records.csv"
AMBIGUOUS = OUT_DIR / "ambiguous_arabic_labels.csv"
REPORT = OUT_DIR / "cleaning_report.md"
FINAL_SPLITS = [DATASETS / f"final_email_{s}.csv" for s in ("train", "validation", "test")]
CANDIDATE_SOURCE = "phish_sample.xlsx"  # named in source_note; checked for presence only

REQUIRED = ["subject", "body", "label", "language", "split", "source_type", "source_note"]
EXTRA = ["is_synthetic", "synthetic_id", "original_line", "label_review"]
MARKER = re.compile(r"\s*\[مثال اصطناعي رقم\s+((?:AR|EN)-(?:HAM|SPAM)-\d+)\]\s*$", re.I)
LETTER = re.compile(r"[^\W\d_]")


def ar_norm(text):
    text = re.sub(r"[ً-ٰٟـ]", "", unicodedata.normalize("NFKC", text))
    return re.sub("[إأآ]", "ا", text).replace("ى", "ي").replace("ة", "ه")


# Requests for credentials, verification codes, identity or bank details (phishing-style).
PHISHING_CUES = [ar_norm(w) for w in (
    "كلمة المرور", "كلمة السر", "رمز التحقق", "رمز التأكيد", "بيانات الدخول", "رسالة الدخول", "تسجيل الدخول",
    "بيانات حسابك", "حسابك البنكي", "الحساب البنكي", "رقم هويتك", "بطاقتك", "بطاقة الائتمان", "لتأكيد هويتك",
    "تعليق حسابك", "تم تعليق", "بياناتك السرية", "بياناتك البنكية", "رابط التحقق", "تحقق من كلمة",
)]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def label_review(row):
    """Flag (never change) Arabic labels that need human review."""
    if row["language"] != "ar":
        return ""
    if row["source_type"] == "real_candidate_dataset":
        if row["label"] == "spam":
            return "deceptive mapped to spam; content is fraud/phishing-style; source file missing"
        return "source file missing; label cannot be verified"
    text = ar_norm(f"{row['subject']} {row['body']}")
    if row["label"] == "spam" and any(cue in text for cue in PHISHING_CUES):
        return "phishing-style content (credential/identity/bank request) labelled spam"
    return ""


def write_csv(path, header, rows):
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8-sig", newline="") as fh:  # BOM, like the source, for Arabic in Excel
        writer = csv.DictWriter(fh, fieldnames=header, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.rename(tmp, path)  # fails instead of overwriting


def main():
    outputs = [CLEANED, REMOVED, AMBIGUOUS, REPORT]
    existing = [p.name for p in outputs if p.exists()]
    if existing:
        sys.exit("Stopping: outputs already exist, not overwriting: " + ", ".join(existing))
    csv.field_size_limit(2**31 - 1)
    source_hash = sha256(SOURCE)
    with open(SOURCE, encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        missing_cols = [c for c in REQUIRED if c not in (reader.fieldnames or [])]
        if missing_cols:
            sys.exit(f"Blocker: {SOURCE.name} is missing columns {missing_cols}")
        rows = list(reader)
    for line, r in enumerate(rows, start=2):
        r["original_line"] = str(line)
    missing_files = [p.relative_to(PROJECT_ROOT).as_posix() for p in FINAL_SPLITS if not p.exists()]
    candidate_source_present = any(PROJECT_ROOT.rglob(CANDIDATE_SOURCE))

    removed, kept = [], []

    def drop(r, reason):
        removed.append({"original_line": r["original_line"], "reason": reason, **{k: r[k] for k in
                        ("label", "language", "split", "source_type")}})

    marker_stats = Counter()
    for r in rows:
        if not r["body"].strip():
            drop(r, "empty body")
            continue
        if not LETTER.search(r["body"]):
            drop(r, "invalid body (no letters)")
            continue
        match = MARKER.search(r["body"])
        r["is_synthetic"] = "yes" if r["source_type"] == "synthetic_template" else "no"
        r["synthetic_id"] = match.group(1).upper() if match else ""
        if match:
            r["body"] = r["body"][:match.start()].rstrip()
            marker_stats[r["source_type"]] += 1
            if r["synthetic_id"].split("-")[1].lower() != r["label"]:
                marker_stats["marker label disagrees with row label"] += 1
        if r["is_synthetic"] == "yes" and not match:
            marker_stats["synthetic row without marker"] += 1
        if not r["body"].strip():
            drop(r, "empty body after removing synthetic marker")
            continue
        kept.append(r)

    # Exact duplicates (after marker removal): keep the first; drop all copies if labels conflict.
    groups = defaultdict(list)
    for r in kept:
        groups[(r["subject"].strip(), r["body"].strip())].append(r)
    deduped = []
    for r in kept:
        group = groups[(r["subject"].strip(), r["body"].strip())]
        if len({g["label"] for g in group}) > 1:
            drop(r, "exact duplicate with conflicting labels")
        elif group[0] is not r:
            drop(r, f"exact duplicate of line {group[0]['original_line']}")
        else:
            deduped.append(r)

    # English rows overlapping the finalized ham/spam splits (normalized text).
    final_keys = set()
    for path in FINAL_SPLITS:
        if path.exists():
            with open(path, encoding="utf-8", newline="") as fh:
                final_keys.update(canonical_key(row["text"]) for row in csv.DictReader(fh))
    retained = []
    for r in deduped:
        if r["language"] == "en" and canonical_key(f"{r['subject']}\n{r['body']}") in final_keys:
            drop(r, "English overlap with final_email_* splits (normalized text)")
        else:
            r["label_review"] = label_review(r)
            retained.append(r)

    header = REQUIRED + EXTRA
    write_csv(CLEANED, header, retained)
    write_csv(REMOVED, ["original_line", "reason", "label", "language", "split", "source_type"],
              sorted(removed, key=lambda x: int(x["original_line"])))
    ambiguous = [r for r in retained if r["label_review"]]
    write_csv(AMBIGUOUS, ["original_line", "label", "label_review", "source_type", "split", "is_synthetic",
                          "synthetic_id", "subject"], ambiguous)

    # Validation of the written cleaned file
    problems = []
    with open(CLEANED, encoding="utf-8-sig", newline="") as fh:
        back = list(csv.DictReader(fh))
    if len(back) != len(retained):
        problems.append("row count differs after writing")
    if Counter((r["subject"].strip(), r["body"].strip()) for r in back).most_common(1)[0][1] > 1:
        problems.append("exact duplicates remain")
    if any(r["language"] == "en" and canonical_key(f"{r['subject']}\n{r['body']}") in final_keys for r in back):
        problems.append("English overlap with final splits remains")
    if any(MARKER.search(r["body"]) or "مثال اصطناعي" in r["body"] for r in back):
        problems.append("synthetic markers remain in text")
    if any(not r["body"].strip() for r in back):
        problems.append("empty bodies remain")
    if any(r["is_synthetic"] == "yes" and r["source_type"] != "synthetic_template" or
           r["is_synthetic"] == "no" and r["source_type"] == "synthetic_template" for r in back):
        problems.append("is_synthetic disagrees with source_type")
    if len(removed) + len(back) != len(rows):
        problems.append("removed + retained does not equal source rows")
    unchanged = sha256(SOURCE) == source_hash

    # Report
    def table(rows_, keys):
        c = Counter(tuple(r[k] for k in keys) for r in rows_)
        return [f"| {' | '.join(k)} | {n} |" for k, n in sorted(c.items())]

    reasons = Counter(r["reason"] if not r["reason"].startswith("exact duplicate of line") else "exact duplicate (first kept)"
                      for r in removed)
    lines = [
        "# Bilingual email dataset: cleaning report",
        "",
        f"Generated {date.today().isoformat()} by `scripts/clean_bilingual_1000_dataset.py` from "
        f"`{SOURCE.relative_to(PROJECT_ROOT).as_posix()}` (unchanged: {unchanged}). No messages were generated, "
        "no labels were changed, and no model was trained.",
        "",
        "## Row counts",
        "",
        f"- Before: **{len(rows)}** rows. After: **{len(back)}** rows. Removed: **{len(removed)}** "
        "(each listed in `removed_records.csv` by original line).",
        "",
        "| Removal reason | Rows |",
        "|---|---|",
        *[f"| {k} | {n} |" for k, n in reasons.most_common()],
        "",
        "Removed rows by source / language / label:",
        "",
        "| source_type | language | label | rows |",
        "|---|---|---|---|",
        *table(removed, ("source_type", "language", "label")),
        "",
        "## Synthetic markers",
        "",
        f"- Markers removed from the body: {marker_stats['synthetic_template']} synthetic rows "
        f"(other source types: {sum(n for k, n in marker_stats.items() if k not in ('synthetic_template', 'marker label disagrees with row label', 'synthetic row without marker'))}). "
        f"The ID is kept in `synthetic_id`. Marker label disagreeing with the row label: "
        f"{marker_stats['marker label disagrees with row label']}; synthetic rows without a marker: "
        f"{marker_stats['synthetic row without marker']}.",
        "- `is_synthetic` = yes for every `synthetic_template` row and no for every real-source row.",
        "",
        "## Distributions after cleaning",
        "",
        "| source_type | language | label | split | rows |",
        "|---|---|---|---|---|",
        *table(back, ("source_type", "language", "label", "split")),
        "",
        "| label | language | rows |",
        "|---|---|---|",
        *table(back, ("label", "language")),
        "",
        f"## Ambiguous Arabic labels ({len(ambiguous)} rows, in `ambiguous_arabic_labels.csv`; labels unchanged)",
        "",
        "| Review flag | Rows |",
        "|---|---|",
        *[f"| {k} | {n} |" for k, n in Counter(r["label_review"] for r in ambiguous).most_common()],
        "",
        "Phishing-style flags come from a fixed list of Arabic credential/identity/bank-request phrases; "
        "they mark rows for human review and do not change any label.",
        "",
        "## Source files",
        "",
        f"- `final_email_*` splits used for overlap: {'all present' if not missing_files else 'MISSING: ' + ', '.join(missing_files)}.",
        f"- `{CANDIDATE_SOURCE}` (source of `real_candidate_dataset` rows): "
        + ("present." if candidate_source_present else "**missing from the workspace**; those 22 rows cannot be "
           "checked against their source and are flagged for review."),
        "",
        "## Validation",
        "",
        "- " + ("All checks passed: no exact duplicates; no English row overlaps `final_email_*` by normalized text; "
                "no synthetic marker left in any body; no empty body; `is_synthetic` matches `source_type`; "
                "removed + retained = original rows." if not problems else "; ".join(problems)),
        "",
        "## Remaining limitations",
        "",
        "- Synthetic Arabic rows still share a few templates: exact copies were removed, but near-duplicates and "
        "repeated subjects remain, and each subject belongs to one label. Do not evaluate on them with the given "
        "`split`; split by template group instead.",
        "- Language is still tied to source: English rows are real (`Spam Email.csv`), Arabic rows are synthetic or "
        "unverified real candidates. Report metrics per language and per source.",
        "- Arabic spam is largely phishing- or fraud-style; the binary `spam` label mixes these. See the ambiguous list.",
        "- The original `split` was kept; removals change its balance (see the table above).",
        "- Provenance and licenses of `Spam Email.csv` and `phish_sample.xlsx` are unverified.",
        "",
    ]
    tmp = REPORT.with_name(REPORT.name + ".tmp")
    tmp.write_text("\n".join(lines), encoding="utf-8")
    os.rename(tmp, REPORT)

    print(f"before {len(rows)} | after {len(back)} | removed {len(removed)}: " + "; ".join(f"{k} {n}" for k, n in reasons.most_common()))
    print(f"ambiguous Arabic labels: {len(ambiguous)} | candidate source present: {candidate_source_present} | missing splits: {missing_files or 'none'}")
    print("validation: " + ("all checks passed" if not problems else "; ".join(problems)) + f" | source unchanged: {unchanged}")
    print(f"outputs: {', '.join(p.relative_to(PROJECT_ROOT).as_posix() for p in outputs)}")
    return 0 if not problems and unchanged else 1


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sys.exit(main())
