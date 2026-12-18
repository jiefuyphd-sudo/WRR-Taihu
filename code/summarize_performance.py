"""Reproduce Tables 1, S7 and S8 from the released station-by-fold scores.

Run with Python 3.9 or later. No third-party packages are required.
This script summarizes archived scores. It does not align evaluation periods,
fit models or calculate scores from the original observations.
"""

import argparse
import csv
from decimal import Decimal, ROUND_HALF_UP
from fractions import Fraction
from pathlib import Path
from statistics import mean, median, stdev


ROOT = Path(__file__).resolve().parents[1]
METRICS = ("R2", "KGE", "RMSE_ug_L", "F1")
FULL = "STGCN-RR (with synthetic data)"
REPLICATION = "STGCN-RR (fine-tuned on replicated data)"
COMPARATORS = {
    "STGCN-RR (without synthetic data)": "STGCN-RR without augmentation",
    "RR branch": "Ridge regression branch",
    "STGCN alone": "STGCN branch",
    "Standalone RR": "Independent ridge regression",
    **{m: m for m in ("XGBoost", "LSTM", "LSTM-GNN", "DCRNN")},
}


def parse_score(metric, value):
    if metric != "F1":
        return Decimal(value)
    if not value.strip():
        return None  # Neither observed nor predicted blooms. Zero is a valid score.
    # F1 = 2 TP / (number observed + number predicted). Recover the exact
    # fraction to avoid rounding errors at half-cent boundaries. Each test
    # block spans at most 55 months (Supporting Information, Text S2).
    raw = Fraction(value)
    score = raw.limit_denominator(2 * 55)
    if not 0 <= raw <= 1 or abs(score - raw) > Fraction(1, 10**12):
        raise ValueError(f"Unexpected F1 score or precision: {value}")
    return score


def read_scores(path):
    scores, groups = {}, {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            station = int(row["Station_ID"])
            key = (station, int(row["Fold"]))
            model = scores.setdefault(row["Model"], {})
            if key in model:
                raise ValueError(f"Duplicate station and fold for {row['Model']}: {key}")
            if groups.setdefault(station, row["Chla_group"]) != row["Chla_group"]:
                raise ValueError(f"Inconsistent concentration group for station {station}")
            model[key] = {m: parse_score(m, row[m]) for m in METRICS}
    expected = {(s, f) for s in groups for f in range(1, 5)}
    if set(scores) != {FULL, REPLICATION, *COMPARATORS} or len(groups) != 29:
        raise ValueError("Check model names and station coverage against Table 1")
    if any(set(model) != expected for model in scores.values()):
        raise ValueError("Incomplete station-by-fold grid")
    return scores, groups


def rounded(number, digits):
    if isinstance(number, Fraction):
        number = Decimal(number.numerator) / Decimal(number.denominator)
    return Decimal(number).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)


def summarize(model, stations, by_group=False):
    """Mean and sample SD of the four within-fold station medians."""
    cells = []
    for metric in METRICS:
        medians = []
        for fold in range(1, 5):
            values = [model[station, fold][metric] for station in stations]
            defined = [x for x in values if x is not None]
            if defined:
                medians.append(median(defined))
        if len(medians) < 4:
            cells.append("—")
            continue
        digits = 1 if by_group and metric == "RMSE_ug_L" else 2
        cells.append(f"{rounded(mean(medians), digits)} ± {rounded(stdev(medians), digits)}")
    if by_group:
        n = sum(r["F1"] is not None for (s, _), r in model.items() if s in stations)
        cells.append(f"{n}/{4 * len(stations)}")
    return cells


def signed_rank(differences):
    """Exact two-sided Wilcoxon test for the nonzero, untied differences in S7."""
    ordered = sorted(differences, key=abs)
    if 0 in ordered or len(set(map(abs, ordered))) != len(ordered):
        raise ValueError("This calculation requires nonzero differences and no tied ranks")
    # Count every possible positive-rank sum under independent sign reversals.
    counts = [1]
    positive = 0
    for rank, value in enumerate(ordered, start=1):
        if value > 0:
            positive += rank
        counts.extend([0] * rank)
        for total in range(len(counts) - 1, rank - 1, -1):
            counts[total] += counts[total - rank]
    tail = min(positive, len(counts) - 1 - positive)
    return min(1, Fraction(2 * sum(counts[:tail + 1]), 2 ** len(ordered)))


def compare(full, other, stations):
    cells = []
    for metric in METRICS[:3]:
        sign = -1 if metric == "RMSE_ug_L" else 1
        differences = [
            sign * mean(full[s, f][metric] - other[s, f][metric] for f in range(1, 5))
            for s in stations
        ]
        p = signed_rank(differences)
        cells.extend([sum(x > 0 for x in differences),
                      "<0.001" if p < Fraction(1, 1000) else rounded(p, 4)])
    return cells


def write_table(path, header, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data" / "Model_performance.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "derived")
    args = parser.parse_args()
    scores, groups = read_scores(args.input)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    write_table(out / "Table_1.csv", ["Model", *METRICS],
                ([name, *summarize(model, groups)] for name, model in scores.items()))
    headers = [m + suffix for m in METRICS[:3] for suffix in ("_stations", "_p")]
    write_table(out / "Table_S7.csv", ["Comparator", *headers],
                ([label, *compare(scores[FULL], scores[name], groups)]
                 for name, label in COMPARATORS.items()))
    rows = []
    for group in ("High", "Intermediate", "Low"):
        stations = {s for s, label in groups.items() if label == group}
        for name, model in scores.items():
            if name != REPLICATION:
                rows.append([group, name, *summarize(model, stations, by_group=True)])
    write_table(out / "Table_S8.csv", ["Chla_group", "Model", *METRICS, "F1_n/N"], rows)


if __name__ == "__main__":
    main()
