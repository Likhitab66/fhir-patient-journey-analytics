"""Treatment-pattern mining over parsed FHIR data.

Computes:
- per-condition medication frequency (distinct patients per condition/med)
- common medication sequences (first-line -> second-line by prescription date)
- co-prescription pairs via a lightweight market-basket pass (support + lift)
- time-between-encounters statistics (overall and per condition)

Writes ``outputs/patterns.json`` and ``assets/treatment_patterns.png``.

Usage
-----
    python -m src.treatment_patterns --data data/fhir_bundle.json
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from src.parse_fhir import DEFAULT_DATA, FhirFrames, load_frames

DEFAULT_PATTERNS_OUT = Path("outputs") / "patterns.json"
DEFAULT_HEATMAP_OUT = Path("assets") / "treatment_patterns.png"

# Sequential single-hue blue ramp (light -> dark), validated for a light surface.
_SEQUENTIAL_BLUES = ["#fcfcfb", "#cde2fb", "#9ec5f4", "#5598e7", "#2a78d6", "#1c5cab", "#0d366b"]
_INK_PRIMARY = "#0b0b0b"
_INK_MUTED = "#52514e"
_SURFACE = "#fcfcfb"


def medications_with_condition(frames: FhirFrames) -> pd.DataFrame:
    """Medications joined to the condition they treat (via reasonReference)."""
    conditions = frames.conditions[["condition_id", "display"]].rename(
        columns={"display": "condition_display"}
    )
    return frames.medications.merge(conditions, on="condition_id", how="inner")


def condition_medication_frequency(frames: FhirFrames) -> pd.DataFrame:
    """Distinct-patient counts per (condition, medication). Rows=conditions."""
    meds = medications_with_condition(frames)
    grouped = (
        meds.groupby(["condition_display", "display"])["patient_id"]
        .nunique()
        .reset_index(name="n_patients")
    )
    return grouped.pivot_table(
        index="condition_display", columns="display", values="n_patients", fill_value=0
    ).astype(int)


def medication_sequences(frames: FhirFrames, top_n: int = 3) -> dict[str, list[dict[str, object]]]:
    """Most common medication transitions per condition.

    For each (patient, condition), order distinct medications by first
    prescription date and count adjacent transitions (line 1 -> line 2 ...).
    Same-day co-starts (e.g. a first-line combination) are not transitions,
    so a pair only counts when the second drug starts strictly later.
    """
    meds = medications_with_condition(frames).sort_values("authored_on")
    transitions: dict[str, Counter[tuple[str, str]]] = {}
    for (_pid, condition), group in meds.groupby(["patient_id", "condition_display"]):
        ordered = group.drop_duplicates(subset="display", keep="first")
        items = list(zip(ordered["display"], ordered["authored_on"]))
        counter = transitions.setdefault(str(condition), Counter())
        for (first, started_first), (second, started_second) in zip(items, items[1:]):
            if started_second > started_first:
                counter[(first, second)] += 1
    return {
        condition: [
            {"from": pair[0], "to": pair[1], "n_patients": count}
            for pair, count in counter.most_common(top_n)
        ]
        for condition, counter in sorted(transitions.items())
        if counter
    }


def co_prescription_pairs(
    frames: FhirFrames, min_pair_count: int = 5
) -> pd.DataFrame:
    """Market-basket over per-patient medication sets: support and lift.

    Basket = the set of distinct medications a patient was ever prescribed.
    support(A,B) = P(A and B); lift = support(A,B) / (support(A) * support(B)).
    """
    baskets = (
        frames.medications.groupby("patient_id")["display"].agg(lambda s: frozenset(s)).tolist()
    )
    n_baskets = len(baskets)
    if n_baskets == 0:
        return pd.DataFrame(columns=["med_a", "med_b", "pair_count", "support", "lift"])

    single_counts: Counter[str] = Counter()
    pair_counts: Counter[tuple[str, str]] = Counter()
    for basket in baskets:
        for med in basket:
            single_counts[med] += 1
        for med_a, med_b in combinations(sorted(basket), 2):
            pair_counts[(med_a, med_b)] += 1

    rows = []
    for (med_a, med_b), count in pair_counts.items():
        if count < min_pair_count:
            continue
        support = count / n_baskets
        support_a = single_counts[med_a] / n_baskets
        support_b = single_counts[med_b] / n_baskets
        rows.append(
            {
                "med_a": med_a,
                "med_b": med_b,
                "pair_count": count,
                "support": round(support, 4),
                "lift": round(support / (support_a * support_b), 3),
            }
        )
    result = pd.DataFrame(rows)
    if result.empty:
        return result
    return result.sort_values(["lift", "pair_count"], ascending=False).reset_index(drop=True)


def _interval_stats(days: pd.Series) -> dict[str, float]:
    return {
        "n_intervals": int(len(days)),
        "mean_days": round(float(days.mean()), 1),
        "median_days": round(float(days.median()), 1),
        "p25_days": round(float(days.quantile(0.25)), 1),
        "p75_days": round(float(days.quantile(0.75)), 1),
    }


def encounter_interval_stats(frames: FhirFrames) -> dict[str, object]:
    """Days between consecutive encounters, overall and per condition."""
    enc = frames.encounters.sort_values(["patient_id", "start"])
    overall = enc.groupby("patient_id")["start"].diff().dropna().dt.days
    per_condition: dict[str, dict[str, float]] = {}
    reason_enc = enc[enc["reason_display"].notna()]
    for condition, group in reason_enc.groupby("reason_display"):
        diffs = group.sort_values(["patient_id", "start"]).groupby("patient_id")["start"].diff()
        diffs = diffs.dropna().dt.days
        if len(diffs) >= 5:
            per_condition[str(condition)] = _interval_stats(diffs)
    return {
        "overall": _interval_stats(overall) if len(overall) else {},
        "per_condition": dict(sorted(per_condition.items())),
    }


def make_heatmap(freq: pd.DataFrame, out_path: Path, max_meds: int = 20) -> None:
    """Condition x medication frequency heatmap (single-hue sequential ramp).

    Columns are the union of each condition's top-2 medications (so no
    condition row is empty), ordered by overall frequency, capped at
    ``max_meds`` columns.
    """
    per_condition_top: set[str] = set()
    for _, row in freq.iterrows():
        per_condition_top.update(row.sort_values(ascending=False).head(2).index)
    totals = freq.sum(axis=0)
    columns = sorted(per_condition_top, key=lambda med: (-totals[med], med))[:max_meds]
    data = freq[columns]
    data = data.loc[data.sum(axis=1).sort_values(ascending=False, kind="stable").index]
    values = data.to_numpy()

    cmap = LinearSegmentedColormap.from_list("seq_blue", _SEQUENTIAL_BLUES)
    fig, ax = plt.subplots(figsize=(13.2, 6.0), dpi=140)
    fig.patch.set_facecolor(_SURFACE)
    ax.set_facecolor(_SURFACE)
    im = ax.imshow(values, cmap=cmap, aspect="auto", vmin=0)

    ax.set_xticks(np.arange(len(data.columns)))
    ax.set_xticklabels(
        [c.split(" oral")[0].split(" injection")[0].split(" extended")[0] for c in data.columns],
        rotation=40, ha="right", fontsize=8.5, color=_INK_PRIMARY,
    )
    ax.set_yticks(np.arange(len(data.index)))
    ax.set_yticklabels(data.index, fontsize=9, color=_INK_PRIMARY)
    ax.set_title(
        "Patients prescribed each medication, by condition (synthetic FHIR cohort)",
        fontsize=12, color=_INK_PRIMARY, pad=14, loc="left",
    )
    # Direct labels on non-zero cells; label ink flips for dark cells.
    threshold = values.max() * 0.55
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            if values[i, j] > 0:
                color = "#ffffff" if values[i, j] > threshold else _INK_PRIMARY
                ax.text(j, i, str(values[i, j]), ha="center", va="center",
                        fontsize=7.5, color=color)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)
    cbar = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.01)
    cbar.set_label("distinct patients", fontsize=9, color=_INK_MUTED)
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(labelsize=8, color=_INK_MUTED, labelcolor=_INK_MUTED)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor=_SURFACE, bbox_inches="tight")
    plt.close(fig)


def mine_patterns(frames: FhirFrames, min_pair_count: int = 5) -> dict[str, object]:
    """Run every miner and assemble the patterns payload."""
    freq = condition_medication_frequency(frames)
    pairs = co_prescription_pairs(frames, min_pair_count=min_pair_count)
    return {
        "n_patients": int(frames.patients["patient_id"].nunique()),
        "n_medication_requests": int(len(frames.medications)),
        "condition_medication_frequency": {
            condition: {
                med: int(count) for med, count in row.items() if count > 0
            }
            for condition, row in freq.iterrows()
        },
        "top_co_prescriptions": pairs.head(15).to_dict(orient="records"),
        "medication_sequences": medication_sequences(frames),
        "encounter_intervals": encounter_interval_stats(frames),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Mine treatment patterns from FHIR data.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA,
                        help="bundle path (default: %(default)s)")
    parser.add_argument("--out", type=Path, default=DEFAULT_PATTERNS_OUT,
                        help="patterns JSON path (default: %(default)s)")
    parser.add_argument("--heatmap", type=Path, default=DEFAULT_HEATMAP_OUT,
                        help="heatmap PNG path (default: %(default)s)")
    args = parser.parse_args(argv)

    frames = load_frames(args.data)
    patterns = mine_patterns(frames)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(patterns, indent=2), encoding="utf-8")
    make_heatmap(condition_medication_frequency(frames), args.heatmap)

    print(f"Wrote {args.out} and {args.heatmap}")
    print("\nTop 5 co-prescription pairs by lift:")
    for row in patterns["top_co_prescriptions"][:5]:
        print(
            f"  {row['med_a']}  +  {row['med_b']}"
            f"  (n={row['pair_count']}, support={row['support']}, lift={row['lift']})"
        )
    intervals = patterns["encounter_intervals"]["overall"]
    if intervals:
        print(
            f"\nTime between encounters: median {intervals['median_days']} days"
            f" (mean {intervals['mean_days']}, IQR {intervals['p25_days']}-"
            f"{intervals['p75_days']}, n={intervals['n_intervals']})"
        )


if __name__ == "__main__":
    main()
