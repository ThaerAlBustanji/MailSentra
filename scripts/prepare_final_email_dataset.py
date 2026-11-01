"""
Build MailSentra's final binary ham/spam dataset from datasets/Spam Email.csv.

Spam Email.csv is the only email source with both ham and spam in one format,
so the source cannot reveal the label. The existing data (train.csv/test.csv)
is used only for overlap detection: its "suspicious" label mixes spam and
phishing and is never mapped. Arabic tweets and bilingual translations are
not used.

Steps:
  1. Read Spam Email.csv (Mail and Label must agree) and the legacy splits.
  2. Exclude label-agnostically: no content, fewer than 2 words, or a subject
     line with an empty body (the application requires a body).
  3. Group duplicates before splitting (union-find): same canonical key, same
     template key (digits removed), or word 5-gram Jaccard >= 0.8. Legacy
     test.csv records join the grouping so near-copies of them are caught.
  4. Exclude groups touching test.csv and groups with conflicting labels.
  5. Keep one record per group; split groups 70/15/15, stratified by label,
     seed 42. One record per group means no group can cross splits.
  6. Validate the written files and report artifacts that could reveal labels.

Raw text is preserved; the model input is built by email_preprocessing.model_input().
Outputs are new files only; the script stops if any already exists.

Run from the project root:
    .venv\\Scripts\\python.exe scripts\\prepare_final_email_dataset.py
"""

import csv
import hashlib
import math
import os
import random
import re
import statistics
import sys
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from email_preprocessing import (  # noqa: E402
    PREPROCESSING_VERSION, canonical_key, model_input_from_raw, shingles, split_subject, template_key,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASETS = PROJECT_ROOT / "datasets"
SOURCE = DATASETS / "Spam Email.csv"
LEGACY_TRAIN = DATASETS / "train.csv"
LEGACY_TEST = DATASETS / "test.csv"
OUTPUTS = {
    "train": DATASETS / "final_email_train.csv",
    "validation": DATASETS / "final_email_validation.csv",
    "test": DATASETS / "final_email_test.csv",
}
REPORT = DATASETS / "final_dataset_report.md"
OUTPUT_HEADER = ["text", "label", "source", "source_id", "group_id", "group_size", "in_legacy_train"]
SPAM_EMAIL_LABELS = {("ham", "0"): "ham", ("spam", "1"): "spam"}
SPLITS = (("test", 0.15), ("validation", 0.15), ("train", 0.70))
SEED = 42
MIN_WORDS = 2
TEMPLATE_MIN_WORDS = 3     # shorter template keys are too generic to link on
JACCARD = 0.8
SHINGLE_DF_CAP = 50        # shingles in more documents are boilerplate; not used to find candidates
TOKEN = re.compile(r"(?u)\b\w\w+\b")  # same token pattern as the TF-IDF vectorizer


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def read_source():
    records = []
    with open(SOURCE, "r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        if next(reader) != ["ID", "Mail", "Text", "Label"]:
            sys.exit(f"{SOURCE.name}: unexpected header")
        for row in reader:
            label = SPAM_EMAIL_LABELS.get((row[1], row[3])) if len(row) == 4 else None
            if label is None:
                sys.exit(f"{SOURCE.name} ID {row[0] if row else '?'}: Mail/Label inconsistent; stopping rather than guessing")
            records.append({"text": row[2], "label": label, "source": SOURCE.name, "source_id": row[0]})
    return records


def read_legacy(path):
    with open(path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        if next(reader) != ["Email Text", "label"]:
            sys.exit(f"{path.name}: unexpected header")
        return [row[0] for row in reader]


def exclusion_reason(text):
    key = canonical_key(text)
    if not key:
        return "no content after normalization"
    if len(key.split()) < MIN_WORDS:
        return f"fewer than {MIN_WORDS} words"
    if not canonical_key(split_subject(text)[1]):
        return "subject line only, empty body"
    return ""


def jaccard(a, b):
    return len(a & b) / len(a | b) if a and b else 0.0


def group_records(texts):
    """Union-find over exact keys, template keys, and near-duplicate shingle sets."""
    n = len(texts)
    uf = UnionFind(n)
    first_seen = {}
    for i, text in enumerate(texts):
        keys = [("c", canonical_key(text))]
        t_key = template_key(text)
        if len(t_key.split()) >= TEMPLATE_MIN_WORDS:
            keys.append(("t", t_key))
        for key in keys:
            if key in first_seen:
                uf.union(first_seen[key], i)
            else:
                first_seen[key] = i

    sets = [shingles(t) for t in texts]
    index = defaultdict(list)
    for i, s in enumerate(sets):
        for sh in s:
            index[sh].append(i)
    near_links = 0
    for i, s in enumerate(sets):
        if not s:
            continue
        candidates = set()
        for sh in s:
            docs = index[sh]
            if len(docs) <= SHINGLE_DF_CAP:
                candidates.update(j for j in docs if j > i)
        for j in candidates:
            small, large = sorted((len(s), len(sets[j])))
            if small / large >= JACCARD and uf.find(i) != uf.find(j) and jaccard(s, sets[j]) >= JACCARD:
                uf.union(i, j)
                near_links += 1
    return uf, sets, near_links


def split_groups(kept):
    """Deterministic label-stratified split; each kept record is one whole group."""
    rng = random.Random(SEED)
    assignment = {}
    for label in sorted({r["label"] for r in kept}):
        ids = sorted((r["group_id"] for r in kept if r["label"] == label))
        rng.shuffle(ids)
        start = 0
        for name, share in SPLITS[:-1]:
            count = round(len(ids) * share)
            for gid in ids[start:start + count]:
                assignment[gid] = name
            start += count
        for gid in ids[start:]:
            assignment[gid] = SPLITS[-1][0]
    return assignment


def write_csv(path, rows):
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(OUTPUT_HEADER)
        writer.writerows([r[k] for k in OUTPUT_HEADER] for r in rows)
    os.rename(tmp, path)  # fails instead of overwriting


def read_back(path):
    with open(path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        return header, [dict(zip(header, row)) for row in reader]


def artifact_table(rows_by_split):
    """Per-label shares of format/source artifacts in the model input, on all final records."""
    rows = [r for rows in rows_by_split.values() for r in rows]
    inputs = [(r["label"], model_input_from_raw(r["text"])) for r in rows]
    features = {
        "token `subject` in model input": lambda t: "subject" in TOKEN.findall(t.lower()),
        "URL (http/www)": lambda t: re.search(r"https?://|www\.", t, re.I) is not None,
        "email address": lambda t: re.search(r"[\w.+-]+@[\w-]+\.[\w.]+", t) is not None,
        "line breaks in body": lambda t: "\n" in t.split("\n", 1)[-1],
        "reply/forward subject (re/fw)": lambda t: re.match(r"(re|fw|fwd)\s*:", t, re.I) is not None,
        "forwarded-message marker": lambda t: re.search(r"-\s*-\s*-.*forwarded|forwarded by", t, re.I) is not None,
        "Enron markers (enron/ect/hou/vince/kaminski)": lambda t: re.search(r"\benron\b|\bect\b|\bhou\b|\bvince\b|kaminski", t, re.I) is not None,
        "year 1999-2001 mentioned": lambda t: re.search(r"\b(1999|2000|2001)\b", t) is not None,
        "year 2002-2006 mentioned": lambda t: re.search(r"\b(2002|2003|2004|2005|2006)\b", t) is not None,
        "tokenized punctuation (' , ' / ' . ')": lambda t: " , " in t or " . " in t,
    }
    by_label = defaultdict(list)
    for label, text in inputs:
        by_label[label].append(text)
    lines = ["| Feature | ham | spam | P(spam \\| feature) | P(spam \\| no feature) |", "|---|---|---|---|---|"]
    for name, fn in features.items():
        h = sum(fn(t) for t in by_label["ham"])
        s = sum(fn(t) for t in by_label["spam"])
        with_f, without_f = h + s, len(inputs) - h - s
        p_with = f"{s / with_f:.0%}" if with_f else "n/a"
        p_without = f"{(len(by_label['spam']) - s) / without_f:.0%}" if without_f else "n/a"
        lines.append(f"| {name} | {h / len(by_label['ham']):.0%} | {s / len(by_label['spam']):.0%} | {p_with} | {p_without} |")
    med = {l: statistics.median(len(t) for t in ts) for l, ts in by_label.items()}
    lines.append(f"| median model-input length (chars) | {med['ham']:,.0f} | {med['spam']:,.0f} | | |")
    return lines


def top_tokens(train_rows, k=12):
    df = {"ham": Counter(), "spam": Counter()}
    n = Counter()
    for r in train_rows:
        df[r["label"]].update(set(TOKEN.findall(model_input_from_raw(r["text"]).lower())))
        n[r["label"]] += 1
    vocab = [t for t in set(df["ham"]) | set(df["spam"]) if df["ham"][t] + df["spam"][t] >= 30]

    def lo(t):
        return math.log((df["spam"][t] + 1) / (n["spam"] + 2)) - math.log((df["ham"][t] + 1) / (n["ham"] + 2))
    fmt = lambda t: f"`{t}` ({df['ham'][t] / n['ham']:.0%} ham / {df['spam'][t] / n['spam']:.0%} spam)"
    # Ties are broken by token so the report does not depend on set iteration order.
    spam_first = sorted(vocab, key=lambda t: (-lo(t), t))
    ham_first = sorted(vocab, key=lambda t: (lo(t), t))
    return [fmt(t) for t in spam_first[:k]], [fmt(t) for t in ham_first[:k]]


def combined_correlation():
    path = DATASETS / "combined_email_candidates.csv"
    if not path.exists():
        return ["- `combined_email_candidates.csv` not found; comparison skipped."]
    with open(path, "r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    by_source = Counter(r["source"] for r in rows)
    spam = Counter(r["source"] for r in rows if r["label"] == "spam")
    starts = [re.match(r"\s*subject\s*:", r["text"], re.I) is not None for r in rows]
    is_spam = [r["label"] == "spam" for r in rows]
    tp = sum(a and b for a, b in zip(starts, is_spam))
    lines = [f"- P(spam | `{s}`) = {spam[s] / n:.1%} ({n:,} rows)" for s, n in sorted(by_source.items())]
    lines.append(f"- Rule \"spam if the text starts with `Subject:`\": recall {tp / sum(is_spam):.0%}, "
                 f"precision {tp / sum(starts):.0%}, using format alone.")
    return lines


def main():
    existing = [p for p in [*OUTPUTS.values(), REPORT] if p.exists()]
    if existing:
        sys.exit("Stopping: output already exists, not overwriting: " + ", ".join(p.name for p in existing))

    csv.field_size_limit(2**31 - 1)
    inputs = [SOURCE, LEGACY_TRAIN, LEGACY_TEST]
    hashes = {p: sha256(p) for p in inputs}

    records = read_source()
    legacy_test = read_legacy(LEGACY_TEST)
    legacy_train_keys = set()
    for text in read_legacy(LEGACY_TRAIN):
        legacy_train_keys.add(("c", canonical_key(text)))
        legacy_train_keys.add(("t", template_key(text)))

    # 2. label-agnostic exclusions
    excluded = defaultdict(Counter)  # reason -> label counts
    usable = []
    for r in records:
        reason = exclusion_reason(r["text"])
        if reason:
            excluded[reason][r["label"]] += 1
        else:
            usable.append(r)

    # 3. grouping (legacy test texts join so their near-copies are caught)
    texts = [r["text"] for r in usable] + legacy_test
    uf, _, near_links = group_records(texts)
    members = defaultdict(list)
    for i in range(len(texts)):
        members[uf.find(i)].append(i)

    # 4/5. exclusions per group, one record per group
    kept, conflicts = [], []
    group_no = 0
    for root in sorted(members):
        idx = members[root]
        source_idx = [i for i in idx if i < len(usable)]
        if not source_idx:
            continue
        group_no += 1
        group_id = f"f{group_no:05d}"
        labels = Counter(usable[i]["label"] for i in source_idx)
        if len(source_idx) < len(idx):
            for label, n in labels.items():
                excluded["group overlaps legacy test.csv"][label] += n
            continue
        if len(labels) > 1:
            conflicts.append((group_id, dict(labels)))
            for label, n in labels.items():
                excluded["conflicting labels within group"][label] += n
            continue
        chosen = min((usable[i] for i in source_idx), key=lambda r: int(r["source_id"]))
        if len(source_idx) > 1:
            excluded["duplicate merged into its group's kept record"][chosen["label"]] += len(source_idx) - 1
        flagged = ({("c", canonical_key(chosen["text"])), ("t", template_key(chosen["text"]))} & legacy_train_keys)
        kept.append({**chosen, "group_id": group_id, "group_size": str(len(source_idx)),
                     "in_legacy_train": "yes" if flagged else "no"})

    assignment = split_groups(kept)
    rows_by_split = {name: sorted((r for r in kept if assignment[r["group_id"]] == name),
                                  key=lambda r: int(r["source_id"])) for name in OUTPUTS}
    for name, path in OUTPUTS.items():
        write_csv(path, rows_by_split[name])

    # 6. validation of the written files
    problems = []
    back = {}
    source_by_id = {r["source_id"]: r for r in records}
    for name, path in OUTPUTS.items():
        header, rows = read_back(path)
        back[name] = rows
        if header != OUTPUT_HEADER:
            problems.append(f"{path.name}: header {header!r}")
        if len(rows) != len(rows_by_split[name]):
            problems.append(f"{path.name}: row count differs")
        for r in rows:
            if r["label"] not in ("ham", "spam"):
                problems.append(f"{path.name}: label {r['label']!r}")
            src = source_by_id.get(r["source_id"])
            if src is None or src["text"] != r["text"] or src["label"] != r["label"]:
                problems.append(f"{path.name}: source_id {r['source_id']} differs from the source")
    where = {}
    for name, rows in back.items():
        for r in rows:
            for key in (("g", r["group_id"]), ("c", canonical_key(r["text"])), ("t", template_key(r["text"]))):
                if key[0] == "t" and len(key[1].split()) < TEMPLATE_MIN_WORDS:
                    continue
                if key in where and where[key] != name:
                    problems.append(f"{key[0]}-key shared by {where[key]} and {name}")
                where.setdefault(key, name)
    test_keys = {("c", canonical_key(t)) for t in legacy_test} | {("t", template_key(t)) for t in legacy_test
                                                                   if len(template_key(t).split()) >= TEMPLATE_MIN_WORDS}
    if test_keys & set(where):
        problems.append(f"{len(test_keys & set(where))} keys shared with legacy test.csv")
    split_of = [(name, shingles(r["text"])) for name, rows in back.items() for r in rows]
    index = defaultdict(list)
    for i, (_, s) in enumerate(split_of):
        for sh in s:
            index[sh].append(i)
    cross_near = 0
    for i, (name, s) in enumerate(split_of):
        cand = {j for sh in s if len(index[sh]) <= SHINGLE_DF_CAP for j in index[sh] if j > i and split_of[j][0] != name}
        cross_near += sum(1 for j in cand if jaccard(s, split_of[j][1]) >= JACCARD)
    if cross_near:
        problems.append(f"{cross_near} near-duplicate pairs cross splits")
    total_excluded = sum(sum(c.values()) for c in excluded.values())
    if total_excluded + len(kept) != len(records):
        problems.append("kept + excluded does not equal input rows")
    unchanged = all(sha256(p) == h for p, h in hashes.items())

    # Report
    counts = {name: Counter(r["label"] for r in rows) for name, rows in back.items()}
    legacy_flags = {name: sum(r["in_legacy_train"] == "yes" for r in rows) for name, rows in back.items()}
    spam_words, ham_words = top_tokens(back["train"])
    src_counts = Counter(r["label"] for r in records)
    lines = [
        "# Final ham/spam email dataset report",
        "",
        f"Generated {date.today().isoformat()} by `scripts/prepare_final_email_dataset.py` "
        f"(preprocessing version {PREPROCESSING_VERSION}, `scripts/email_preprocessing.py`). No model was trained.",
        "",
        "## Source decision",
        "",
        f"- **Primary source: `datasets/{SOURCE.name}`** ({len(records):,} rows: ham {src_counts['ham']:,}, "
        f"spam {src_counts['spam']:,}). `Mail` and `Label` agree on every row. It is the only email source "
        "with both classes in one format, so the source cannot predict the label.",
        "- **Rejected as primary: `datasets/combined_email_candidates.csv`.** All of its spam comes from one source:",
        *combined_correlation(),
        "- `suspicious` (from `Phishing Email`) is never mapped; `train.csv`/`test.csv` are used only to detect overlap.",
        "- Arabic tweets (`Dataset of Arabic Spam and Ham Tweets.zip`) and bilingual translations "
        "(`bilingual_experiment.csv`) are not used; they remain separate evaluation/experiment data.",
        "",
        "## Duplicate key and grouping",
        "",
        "- Canonical key: NFKC, leading `Subject:` label removed, punctuation removed, whitespace collapsed, case-folded.",
        f"- Template key: canonical key with digits removed (only linked when it has {TEMPLATE_MIN_WORDS}+ words).",
        f"- Near-duplicates: word 5-gram shingles, Jaccard >= {JACCARD} (candidate shingles in at most "
        f"{SHINGLE_DF_CAP} documents). Near-duplicate links made: {near_links:,}.",
        "- Grouping is union-find over all three, before splitting, with `test.csv` records included.",
        "",
        "## Exclusions",
        "",
        "| Reason | ham | spam | total |",
        "|---|---|---|---|",
    ]
    for reason, c in excluded.items():
        lines.append(f"| {reason} | {c['ham']:,} | {c['spam']:,} | {sum(c.values()):,} |")
    lines += [f"| **total excluded** | {sum(c['ham'] for c in excluded.values()):,} | "
              f"{sum(c['spam'] for c in excluded.values()):,} | {total_excluded:,} |", "",
              f"Conflicting-label groups: {len(conflicts)}" + (": " + ", ".join(f"`{g}` {l}" for g, l in conflicts) if conflicts else ""),
              "", "## Splits (group-aware, stratified by label, seed 42)", "",
              "| Split | File | Rows | ham | spam | spam share | also in legacy `train.csv` |",
              "|---|---|---|---|---|---|---|"]
    for name, path in OUTPUTS.items():
        c = counts[name]
        total = sum(c.values())
        lines.append(f"| {name} | `{path.relative_to(PROJECT_ROOT).as_posix()}` | {total:,} | {c['ham']:,} | "
                     f"{c['spam']:,} | {c['spam'] / total:.1%} | {legacy_flags[name]:,} |")
    lines += [
        "",
        "Columns: `text` (raw, unchanged), `label` (`ham`/`spam`), `source`, `source_id` (`ID` in the source), "
        "`group_id`, `group_size` (records merged into this one), `in_legacy_train` (`yes` if the text, by canonical "
        "or template key, is in the current model's `train.csv`; filter these out when comparing against the current model).",
        "",
        "## Preprocessing (training and inference)",
        "",
        "`email_preprocessing.model_input(subject, body)` builds `subject + \"\\n\" + body`, the same shape "
        "`emails/local_model.py` sends. For stored texts, `model_input_from_raw()` takes the subject from a leading "
        "`Subject:` line and drops only that label. It applies NFKC, unifies line endings, and collapses spaces. "
        "URLs, email addresses, footers, numbers, and names are kept; no source-specific cleanup is applied. "
        "Lower-casing is left to the vectorizer. At inference, the application must call the same function "
        "(not yet wired in; application code unchanged).",
        "",
        "## Artifact check on the final data (model input, all splits)",
        "",
        *artifact_table(back),
        "",
        "Tokens most associated with spam in the training split (document share):",
        "",
        "- " + ", ".join(spam_words),
        "",
        "Tokens most associated with ham in the training split:",
        "",
        "- " + ", ".join(ham_words),
        "",
        "## Validation",
        "",
        "- " + ("All checks passed: headers; ham/spam labels only; texts and labels identical to the source by "
                "`source_id`; no group, canonical key, or template key in more than one split; no near-duplicate "
                "pair across splits; no key shared with `test.csv`; kept + excluded = input rows."
                if not problems else f"{len(problems)} problem(s): " + "; ".join(problems[:10])),
        f"- Input files unchanged (SHA-256): {unchanged}.",
        "",
        "## Limitations",
        "",
        "- One corpus only (Enron-Spam style): ham is mostly Enron business mail. Enron vocabulary marks ham "
        "and never spam (see table), so a model may learn \"Enron-like means ham\" and generalize poorly to other "
        "legitimate mail.",
        "- The corpus contains no URLs or email addresses in either class, so a model trained on it learns nothing "
        "about links, which matters for real spam and phishing.",
        "- Ham and spam come from different years, so dates can act as a label clue.",
        "- Forwarded Enron messages carry inner header lines (`subject :`, `forwarded by`), so the word `subject` and "
        "forwarding markers appear mostly in ham. That is genuine message structure, but specific to this corpus.",
        "- Spam is the minority class; use class weighting or a validation-tuned threshold, and report spam "
        "precision/recall and macro F1, not accuracy alone.",
        "- No phishing class. `test.csv` is not a ham/spam benchmark: `suspicious` mixes spam and phishing.",
        "- Provenance and license of `Spam Email.csv` are unverified; internal experimentation only.",
        "",
    ]
    tmp = REPORT.with_name(REPORT.name + ".tmp")
    tmp.write_text("\n".join(lines), encoding="utf-8")
    os.rename(tmp, REPORT)

    for name in OUTPUTS:
        c = counts[name]
        print(f"{name:<10} {sum(c.values()):>5,} rows | ham {c['ham']:,} | spam {c['spam']:,} | in legacy train {legacy_flags[name]:,}")
    print("Excluded: " + "; ".join(f"{reason} {sum(c.values()):,} (ham {c['ham']}, spam {c['spam']})" for reason, c in excluded.items()))
    print(f"Conflicting groups: {len(conflicts)} | near-duplicate links: {near_links:,}")
    print("Validation: " + ("all checks passed" if not problems else "; ".join(problems[:10])) + f" | inputs unchanged: {unchanged}")
    print(f"Report: {REPORT}")
    return 0 if not problems and unchanged else 1


if __name__ == "__main__":
    sys.exit(main())
