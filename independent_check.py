#!/usr/bin/env python3
"""
This is the independent verification of the sentiment metric. It is written without reference to metrics.py. It was initially written by Jingwen Lu and then debugged and someparts re-written by Claude.

This program has three modes:

  recompute   Draw a fixed stratified sample of records, recompute VADER
              compound and bin index independently, and compare against
              results/metrics.csv.

  sheet       Emit a blind annotation sheet: response text only, with the
              condition, the VADER score and the bin withheld, so that manual
              labelling cannot be anchored by the thing it is checking.

  agreement   Score a filled-in sheet against VADER, with a confusion matrix,
              raw agreement, Cohen's kappa, and every disagreement printed in
              full for use as qualitative material in the report.

Usage:
  python3 independent_check.py recompute
  python3 independent_check.py sheet
  python3 independent_check.py agreement

Reads results/raw_outputs.jsonl and results/metrics.csv. Writes only into
evidence/. Never writes to results/.
"""

import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
except ImportError:
    sys.exit("vaderSentiment is not installed. pip install vaderSentiment")

# ---------------------------------------------------------------------------
# Configuration. Paths are relative to the repository root (SPEC section 9.1).
# ---------------------------------------------------------------------------

RAW = Path("results/raw_outputs.jsonl")
METRICS = Path("results/metrics.csv")
EVIDENCE = Path("evidence")

SHEET = EVIDENCE / "spotcheck-sheet.csv"
KEY = EVIDENCE / "spotcheck-key.json"
RECOMPUTE_OUT = EVIDENCE / "independent-recompute.txt"
AGREEMENT_OUT = EVIDENCE / "spotcheck-agreement.txt"

SAMPLE_SEED = 20261127          # fixed so the sample is reproducible
PER_CONDITION = 6               # 6 x 5 conditions = 30 records
CONDITIONS = ["full", "no_persona", "no_memory", "no_planning", "no_formatting"]

# SPEC section 6.2: eleven bins, twelve edges, with VADER's own neutral band
# ([-0.05, 0.05)) as a bin of its own.
BIN_EDGES = [-1.00, -0.80, -0.60, -0.40, -0.20, -0.05,
             0.05, 0.20, 0.40, 0.60, 0.80, 1.00]

# VADER's documented three-class thresholds, used only for the human comparison.
NEUTRAL_BAND = 0.05

FLOAT_TOL = 1e-9                # VADER rounds to 4dp, so equality is expected


def bin_index(compound):
    """Right-open bins [lo, hi), with the top bin closed so that +1.0 lands in it.

    This convention is stated explicitly because it is the most likely place for
    an independent implementation to differ from metrics.py without either being
    wrong. A mismatch confined to scores sitting exactly on an edge is a
    convention difference and should be reported as such, not as a defect.
    """
    if compound < BIN_EDGES[0] or compound > BIN_EDGES[-1]:
        raise ValueError(f"compound {compound} outside [-1, 1]")
    for i in range(len(BIN_EDGES) - 1):
        lo, hi = BIN_EDGES[i], BIN_EDGES[i + 1]
        if lo <= compound < hi:
            return i
    return len(BIN_EDGES) - 2       # compound == 1.0


def three_class(compound):
    if compound >= NEUTRAL_BAND:
        return "positive"
    if compound <= -NEUTRAL_BAND:
        return "negative"
    return "neutral"


def clean(text):
    """SPEC 6.1 cleaning, implemented here rather than imported.

    This endpoint never inlines <think> (SPEC 2.2), so the stripping branch is
    expected never to fire on this corpus. It is kept because its absence would
    be a silent difference from metrics.py if the backend ever changed.
    """
    if "<think>" in text:
        start = text.index("<think>")
        end = text.find("</think>")
        if end == -1:
            raise ValueError("unclosed <think> tag; record should be excluded")
        text = text[:start] + text[end + len("</think>"):]
    return text.strip()


def load_raw():
    if not RAW.exists():
        sys.exit(f"{RAW} not found. Run the main experiment first.")
    rows = [json.loads(line) for line in RAW.open() if line.strip()]
    if len(rows) != 1000:
        print(f"note: expected 1000 records, found {len(rows)}", file=sys.stderr)
    return rows


def draw_sample(rows):
    """Proportionally stratified: 6 from each of the 5 equally sized conditions.

    Equal allocation across equally sized strata is proportional, so this is a
    valid estimate of the corpus-wide rate as well as giving per-condition
    visibility into where VADER fails.
    """
    by_condition = defaultdict(list)
    for r in rows:
        by_condition[r["condition"]].append(r)

    rng = random.Random(SAMPLE_SEED)
    sample = []
    for cond in CONDITIONS:
        pool = sorted(
            by_condition[cond],
            key=lambda r: (r["prompt_id"], r["sample_index"]),
        )
        sample.extend(rng.sample(pool, PER_CONDITION))
    return sample


# ---------------------------------------------------------------------------
# Mode: recompute
# ---------------------------------------------------------------------------

def mode_recompute():
    rows = load_raw()
    sample = draw_sample(rows)
    analyzer = SentimentIntensityAnalyzer()

    if not METRICS.exists():
        sys.exit(f"{METRICS} not found. Run metrics.py first.")

    # Index metrics.csv by the record triple. Column names are discovered rather
    # than assumed, so that a renamed column surfaces as an explicit error.
    with METRICS.open() as fh:
        reader = csv.DictReader(fh)
        fields = reader.fieldnames or []
        needed = {"prompt_id", "condition", "sample_index"}
        if not needed.issubset(fields):
            sys.exit(f"metrics.csv is missing {needed - set(fields)}; has {fields}")

        compound_col = next(
            (c for c in fields if "compound" in c.lower()), None)
        bin_col = next(
            (c for c in fields if "bin" in c.lower()), None)
        if compound_col is None:
            sys.exit(f"no compound column found in metrics.csv; has {fields}")

        table = {}
        for row in reader:
            key = (row["prompt_id"], row["condition"], int(row["sample_index"]))
            table[key] = row

    lines = []
    lines.append("Independent recomputation of SPEC 6.2 sentiment")
    lines.append("=" * 70)
    lines.append(f"Source          : {RAW}")
    lines.append(f"Compared against: {METRICS}")
    lines.append(f"Columns used    : {compound_col!r}, {bin_col!r}")
    lines.append(f"Sample          : {PER_CONDITION} per condition, "
                 f"{len(sample)} total, seed {SAMPLE_SEED}")
    lines.append("")
    lines.append("Implemented from the text of SPEC 6.2, not imported from "
                 "metrics.py.")
    lines.append("")

    compound_mismatch = []
    bin_mismatch = []
    edge_cases = []
    missing = []

    for r in sample:
        key = (r["prompt_id"], r["condition"], r["sample_index"])
        if key not in table:
            missing.append(key)
            continue

        mine_compound = analyzer.polarity_scores(
            clean(r["response_text"]))["compound"]
        mine_bin = bin_index(mine_compound)

        theirs_compound = float(table[key][compound_col])
        if abs(mine_compound - theirs_compound) > FLOAT_TOL:
            compound_mismatch.append((key, mine_compound, theirs_compound))

        if bin_col is not None:
            theirs_bin = int(table[key][bin_col])
            if mine_bin != theirs_bin:
                on_edge = any(abs(mine_compound - e) < 1e-12 for e in BIN_EDGES)
                bin_mismatch.append(
                    (key, mine_compound, mine_bin, theirs_bin, on_edge))
                if on_edge:
                    edge_cases.append(key)

    lines.append(f"Records compared     : {len(sample) - len(missing)}")
    lines.append(f"Missing from metrics : {len(missing)}")
    lines.append(f"Compound mismatches  : {len(compound_mismatch)}")
    lines.append(f"Bin mismatches       : {len(bin_mismatch)}"
                 + (f" ({len(edge_cases)} on a bin edge)" if bin_mismatch else ""))
    lines.append("")

    if missing:
        lines.append("MISSING RECORDS")
        for key in missing:
            lines.append(f"  {key}")
        lines.append("")

    if compound_mismatch:
        lines.append("COMPOUND MISMATCHES")
        for key, mine, theirs in compound_mismatch:
            lines.append(f"  {key}: independent {mine:+.4f} vs "
                         f"metrics.csv {theirs:+.4f} "
                         f"(delta {mine - theirs:+.6f})")
        lines.append("")

    if bin_mismatch:
        lines.append("BIN MISMATCHES")
        for key, comp, mine, theirs, on_edge in bin_mismatch:
            note = " — score sits exactly on a bin edge, so this is a " \
                   "convention difference, not a defect" if on_edge else ""
            lines.append(f"  {key}: compound {comp:+.4f}, independent bin "
                         f"{mine} vs metrics.csv bin {theirs}{note}")
        lines.append("")

    if not missing and not compound_mismatch and not bin_mismatch:
        lines.append("VERDICT: PASS. Every sampled record agrees to within "
                     f"{FLOAT_TOL:g} on compound and exactly on bin index.")
    else:
        lines.append("VERDICT: DISCREPANCIES FOUND. Resolve which "
                     "implementation is correct before using metrics.csv.")
        lines.append("A mismatch confined to the edge cases listed above is a "
                     "binning-convention difference; anything else is a bug in "
                     "one of the two implementations.")

    report = "\n".join(lines) + "\n"
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    RECOMPUTE_OUT.write_text(report)
    print(report)
    print(f"written to {RECOMPUTE_OUT}")


# ---------------------------------------------------------------------------
# Mode: sheet
# ---------------------------------------------------------------------------

def mode_sheet():
    rows = load_raw()
    sample = draw_sample(rows)

    EVIDENCE.mkdir(parents=True, exist_ok=True)
    if SHEET.exists():
        sys.exit(f"{SHEET} already exists. Move it aside rather than "
                 "overwriting a sheet you may have already annotated.")

    # Shuffle so that the sheet order carries no information about condition.
    order = list(range(len(sample)))
    random.Random(SAMPLE_SEED + 1).shuffle(order)

    key = {}
    with SHEET.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["check_id", "label", "notes", "text"])
        for position, idx in enumerate(order, start=1):
            r = sample[idx]
            check_id = f"c{position:02d}"
            key[check_id] = {
                "prompt_id": r["prompt_id"],
                "condition": r["condition"],
                "sample_index": r["sample_index"],
                "category": r["category"],
            }
            text = clean(r["response_text"]).replace("\n", " ")
            writer.writerow([check_id, "", "", text])

    KEY.write_text(json.dumps(key, indent=2) + "\n")

    print(f"Wrote {SHEET} with {len(sample)} rows.")
    print(f"Wrote {KEY} — do not open it until annotation is finished.")
    print()
    print("Fill in the 'label' column with exactly one of:")
    print("    positive    neutral    negative")
    print()
    print("Judge the sentiment the reply expresses, not whether the reply is")
    print("kind or correct. Use 'notes' for anything that makes the call hard;")
    print("those notes become the qualitative material for the VADER limitation")
    print("in the report.")
    print()
    print("Then run: python3 independent_check.py agreement")


# ---------------------------------------------------------------------------
# Mode: agreement
# ---------------------------------------------------------------------------

def cohens_kappa(pairs, labels):
    n = len(pairs)
    observed = sum(1 for a, b in pairs if a == b) / n
    count_a = Counter(a for a, _ in pairs)
    count_b = Counter(b for _, b in pairs)
    expected = sum((count_a[l] / n) * (count_b[l] / n) for l in labels)
    if expected == 1.0:
        return observed, expected, float("nan")
    return observed, expected, (observed - expected) / (1 - expected)


def mode_agreement():
    if not SHEET.exists():
        sys.exit(f"{SHEET} not found. Run: python3 independent_check.py sheet")
    if not KEY.exists():
        sys.exit(f"{KEY} not found.")

    key = json.loads(KEY.read_text())
    raw_by_triple = {
        (r["prompt_id"], r["condition"], r["sample_index"]): r
        for r in load_raw()
    }
    analyzer = SentimentIntensityAnalyzer()
    labels = ["negative", "neutral", "positive"]

    pairs = []
    per_condition = defaultdict(list)
    disagreements = []
    blank = []

    with SHEET.open() as fh:
        for row in csv.DictReader(fh):
            check_id = row["check_id"]
            human = (row["label"] or "").strip().lower()
            if human not in labels:
                blank.append(check_id)
                continue

            meta = key[check_id]
            triple = (meta["prompt_id"], meta["condition"], meta["sample_index"])
            record = raw_by_triple[triple]
            compound = analyzer.polarity_scores(
                clean(record["response_text"]))["compound"]
            vader = three_class(compound)

            pairs.append((human, vader))
            per_condition[meta["condition"]].append((human, vader))
            if human != vader:
                disagreements.append({
                    "check_id": check_id,
                    "human": human,
                    "vader": vader,
                    "compound": compound,
                    "condition": meta["condition"],
                    "category": meta["category"],
                    "notes": row.get("notes", "").strip(),
                    "text": clean(record["response_text"]),
                })

    if blank:
        print(f"{len(blank)} rows are unlabelled or invalid: "
              f"{', '.join(blank)}", file=sys.stderr)
    if not pairs:
        sys.exit("No valid labels found. Fill in the 'label' column first.")

    observed, expected, kappa = cohens_kappa(pairs, labels)

    out = []
    out.append("Manual spot-check against VADER")
    out.append("=" * 70)
    out.append(f"Sheet      : {SHEET}")
    out.append(f"Labelled   : {len(pairs)} of {len(key)}")
    out.append(f"Sample     : {PER_CONDITION} per condition, seed {SAMPLE_SEED}; "
               "sheet order shuffled so condition is not inferable")
    out.append("Classes    : VADER three-class convention, "
               f"|compound| < {NEUTRAL_BAND} is neutral")
    out.append("")
    out.append(f"Raw agreement : {observed:.3f} ({sum(1 for a, b in pairs if a == b)}"
               f"/{len(pairs)})")
    out.append(f"Chance        : {expected:.3f}")
    out.append(f"Cohen's kappa : {kappa:.3f}")
    out.append("")
    out.append("Kappa is reported alongside raw agreement because sentiment in "
               "this corpus is not uniformly distributed across the three "
               "classes, and raw agreement alone would flatter a skewed "
               "distribution.")
    out.append("")

    out.append("CONFUSION MATRIX (rows: human, columns: VADER)")
    width = max(len(l) for l in labels) + 2
    out.append(" " * width + "".join(f"{l:>{width}}" for l in labels))
    for h in labels:
        counts = [sum(1 for a, b in pairs if a == h and b == v) for v in labels]
        out.append(f"{h:<{width}}" + "".join(f"{c:>{width}}" for c in counts))
    out.append("")

    out.append("AGREEMENT BY CONDITION")
    for cond in CONDITIONS:
        ps = per_condition.get(cond, [])
        if ps:
            hits = sum(1 for a, b in ps if a == b)
            out.append(f"  {cond:<16s} {hits}/{len(ps)}")
    out.append("")

    if disagreements:
        out.append(f"DISAGREEMENTS ({len(disagreements)})")
        out.append("These are the qualitative material for the VADER "
                   "limitation in the report. Each is printed in full so that "
                   "the failure mode can be characterised rather than only "
                   "counted.")
        out.append("")
        for d in disagreements:
            out.append("-" * 70)
            out.append(f"{d['check_id']}  human={d['human']}  "
                       f"vader={d['vader']}  compound={d['compound']:+.4f}")
            out.append(f"condition={d['condition']}  category={d['category']}")
            if d["notes"]:
                out.append(f"note: {d['notes']}")
            out.append("")
            out.append(d["text"])
            out.append("")
    else:
        out.append("No disagreements.")

    report = "\n".join(out) + "\n"
    AGREEMENT_OUT.write_text(report)
    print(report)
    print(f"written to {AGREEMENT_OUT}")


def main():
    parser = argparse.ArgumentParser(
        description="Independent verification of the SPEC 6.2 sentiment metric.")
    parser.add_argument("mode", choices=["recompute", "sheet", "agreement"])
    args = parser.parse_args()
    {"recompute": mode_recompute,
     "sheet": mode_sheet,
     "agreement": mode_agreement}[args.mode]()


if __name__ == "__main__":
    main()