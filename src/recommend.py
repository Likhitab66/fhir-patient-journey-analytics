"""Therapeutic recommendation prototype (cohort-similarity scoring).

Given a patient id from the dataset -- or an ad-hoc profile (age, sex,
conditions, current medications) -- ranks candidate therapies by how often
they are prescribed in a cohort of clinically similar patients, and explains
which cohort evidence supports each suggestion.

DISCLAIMER: This is a decision-support PROTOTYPE running on SYNTHETIC data.
It is not medical advice, it has not been clinically validated, and it must
never be used to make real prescribing decisions.

Usage
-----
    python -m src.recommend --patient-id pat-0007 --top 5
    python -m src.recommend --age 63 --sex female \
        --conditions "Type 2 diabetes mellitus,Essential hypertension" \
        --meds "Metformin 500 MG oral tablet"
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.parse_fhir import DEFAULT_DATA, FhirFrames, load_frames

DISCLAIMER = (
    "Decision-support prototype on synthetic data. NOT medical advice; "
    "not clinically validated; never use for real prescribing decisions."
)

DEFAULT_OUT = Path("outputs") / "recommendations_example.json"

AGE_BANDS: tuple[tuple[int, int, str], ...] = (
    (0, 34, "18-34"),
    (35, 49, "35-49"),
    (50, 64, "50-64"),
    (65, 79, "65-79"),
    (80, 200, "80+"),
)

_COND_WEIGHT = 0.70
_AGE_WEIGHT = 0.15
_SEX_WEIGHT = 0.15


@dataclass
class PatientProfile:
    """Minimal clinical profile used for cohort matching."""

    age_band: str
    sex: str
    conditions: frozenset[str]
    medications: frozenset[str]
    patient_id: str | None = None


@dataclass
class Recommendation:
    """One ranked therapy suggestion with its cohort evidence."""

    rank: int
    medication: str
    score: float
    supporting_patients: int
    cohort_size: int
    cohort_share: float
    explanation: str

    def to_dict(self) -> dict[str, object]:
        return {
            "rank": self.rank,
            "medication": self.medication,
            "score": self.score,
            "supporting_patients": self.supporting_patients,
            "cohort_size": self.cohort_size,
            "cohort_share": self.cohort_share,
            "explanation": self.explanation,
        }


def age_band(age: int) -> str:
    for low, high, label in AGE_BANDS:
        if low <= age <= high:
            return label
    return AGE_BANDS[-1][2]


def _band_index(band: str) -> int:
    return [label for _l, _h, label in AGE_BANDS].index(band)


def ingredient(med_display: str) -> str:
    """Normalize a medication display to its ingredient token.

    'Levothyroxine 50 MCG oral tablet' -> 'levothyroxine', so a dose change
    of a drug the patient already takes is never 'recommended'.
    """
    return med_display.split()[0].lower().rstrip(",")


def profile_from_patient(frames: FhirFrames, patient_id: str) -> PatientProfile:
    """Build a profile for an existing patient in the dataset."""
    row = frames.patients.loc[frames.patients["patient_id"] == patient_id]
    if row.empty:
        raise KeyError(f"patient '{patient_id}' not found")
    conditions = frozenset(
        frames.conditions.loc[frames.conditions["patient_id"] == patient_id, "display"]
    )
    medications = frozenset(
        frames.medications.loc[frames.medications["patient_id"] == patient_id, "display"]
    )
    return PatientProfile(
        age_band=age_band(int(row.iloc[0]["age"])),
        sex=str(row.iloc[0]["gender"]),
        conditions=conditions,
        medications=medications,
        patient_id=patient_id,
    )


def similarity(profile: PatientProfile, other_conditions: frozenset[str],
               other_band: str, other_sex: str) -> float:
    """Weighted similarity: condition Jaccard + age-band proximity + sex match."""
    union = profile.conditions | other_conditions
    jaccard = len(profile.conditions & other_conditions) / len(union) if union else 0.0
    band_gap = abs(_band_index(profile.age_band) - _band_index(other_band))
    age_sim = 1.0 if band_gap == 0 else (0.5 if band_gap == 1 else 0.0)
    sex_sim = 1.0 if profile.sex == other_sex else 0.0
    return _COND_WEIGHT * jaccard + _AGE_WEIGHT * age_sim + _SEX_WEIGHT * sex_sim


def _cohort_table(frames: FhirFrames, profile: PatientProfile) -> pd.DataFrame:
    """Per-patient similarity table (excludes the target patient)."""
    cond_sets = frames.conditions.groupby("patient_id")["display"].agg(frozenset).to_dict()
    patients = frames.patients.copy()
    patients["cond_set"] = [cond_sets.get(pid, frozenset()) for pid in patients["patient_id"]]
    patients["band"] = patients["age"].astype(int).map(age_band)
    if profile.patient_id is not None:
        patients = patients[patients["patient_id"] != profile.patient_id]
    patients["similarity"] = [
        similarity(profile, conds, band, sex)
        for conds, band, sex in zip(patients["cond_set"], patients["band"], patients["gender"])
    ]
    return patients[["patient_id", "similarity", "cond_set"]]


def _med_condition_map(frames: FhirFrames) -> dict[str, str]:
    """Most common condition each medication is prescribed for (evidence text)."""
    merged = frames.medications.merge(
        frames.conditions[["condition_id", "display"]].rename(
            columns={"display": "condition_display"}
        ),
        on="condition_id", how="inner",
    )
    if merged.empty:
        return {}
    top = (
        merged.groupby(["display", "condition_display"]).size().reset_index(name="n")
        .sort_values("n", ascending=False)
        .drop_duplicates(subset="display")
    )
    return dict(zip(top["display"], top["condition_display"]))


def recommend(
    frames: FhirFrames,
    profile: PatientProfile,
    top_n: int = 5,
    cohort_size: int = 75,
) -> list[Recommendation]:
    """Rank candidate therapies for a profile by cohort-similarity scoring.

    Never recommends a medication the patient already takes (matched at the
    ingredient level, so dose variants are excluded too).
    """
    table = _cohort_table(frames, profile)
    table = table[table["similarity"] > 0].sort_values(
        ["similarity", "patient_id"], ascending=[False, True]
    )
    cohort = table.head(cohort_size)
    if cohort.empty:
        return []

    cohort_ids = set(cohort["patient_id"])
    sim_by_patient = dict(zip(cohort["patient_id"], cohort["similarity"]))
    total_sim = float(cohort["similarity"].sum())

    cohort_meds = frames.medications[frames.medications["patient_id"].isin(cohort_ids)]
    taken_ingredients = {ingredient(m) for m in profile.medications}
    med_cond = _med_condition_map(frames)
    cond_sets = dict(zip(table["patient_id"], table["cond_set"]))

    recommendations: list[Recommendation] = []
    for med, group in cohort_meds.groupby("display"):
        med_name = str(med)
        if med_name in profile.medications or ingredient(med_name) in taken_ingredients:
            continue
        takers = set(group["patient_id"])
        score = sum(sim_by_patient[p] for p in takers) / total_sim
        shared: set[str] = set()
        for taker in takers:
            shared |= cond_sets.get(taker, frozenset()) & profile.conditions
        shared_text = ", ".join(sorted(shared)) if shared else "demographics only"
        linked = med_cond.get(med_name)
        linked_text = f" Most often prescribed for {linked} in this dataset." if linked else ""
        share = len(takers) / len(cohort)
        recommendations.append(
            Recommendation(
                rank=0,
                medication=med_name,
                score=round(float(score), 4),
                supporting_patients=len(takers),
                cohort_size=len(cohort),
                cohort_share=round(share, 3),
                explanation=(
                    f"Prescribed to {len(takers)} of {len(cohort)} cohort patients "
                    f"({share:.0%}) matched on: {shared_text}.{linked_text}"
                ),
            )
        )

    # Rank by score; keep only the strongest dose variant per ingredient so
    # the list never contains e.g. two strengths of the same statin.
    recommendations.sort(key=lambda r: (-r.score, r.medication))
    top: list[Recommendation] = []
    seen_ingredients: set[str] = set()
    for rec in recommendations:
        if ingredient(rec.medication) in seen_ingredients:
            continue
        seen_ingredients.add(ingredient(rec.medication))
        rec.rank = len(top) + 1
        top.append(rec)
        if len(top) == top_n:
            break
    return top


def _profile_from_args(args: argparse.Namespace, frames: FhirFrames) -> PatientProfile:
    if args.patient_id:
        return profile_from_patient(frames, args.patient_id)
    if args.age is None or args.sex is None or not args.conditions:
        raise SystemExit(
            "Provide --patient-id, or all of --age/--sex/--conditions (and optional --meds)."
        )
    conditions = frozenset(c.strip() for c in args.conditions.split(",") if c.strip())
    meds = frozenset(m.strip() for m in (args.meds or "").split(",") if m.strip())
    return PatientProfile(
        age_band=age_band(args.age), sex=args.sex, conditions=conditions, medications=meds
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Cohort-similarity therapy recommendations (synthetic prototype).",
        epilog=DISCLAIMER,
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA,
                        help="bundle path (default: %(default)s)")
    parser.add_argument("--patient-id", type=str, default=None,
                        help="existing patient id, e.g. pat-0007")
    parser.add_argument("--age", type=int, default=None, help="age for an ad-hoc profile")
    parser.add_argument("--sex", type=str, choices=("female", "male"), default=None,
                        help="sex for an ad-hoc profile")
    parser.add_argument("--conditions", type=str, default=None,
                        help="comma-separated condition names for an ad-hoc profile")
    parser.add_argument("--meds", type=str, default=None,
                        help="comma-separated current medications (excluded from suggestions)")
    parser.add_argument("--top", type=int, default=5, help="number of suggestions")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT,
                        help="write the run as JSON here (default: %(default)s)")
    args = parser.parse_args(argv)

    frames = load_frames(args.data)
    profile = _profile_from_args(args, frames)
    results = recommend(frames, profile, top_n=args.top)

    payload = {
        "disclaimer": DISCLAIMER,
        "profile": {
            "patient_id": profile.patient_id,
            "age_band": profile.age_band,
            "sex": profile.sex,
            "conditions": sorted(profile.conditions),
            "current_medications": sorted(profile.medications),
        },
        "recommendations": [rec.to_dict() for rec in results],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"DISCLAIMER: {DISCLAIMER}\n")
    who = profile.patient_id or "ad-hoc profile"
    print(f"Top {len(results)} suggestions for {who} "
          f"({profile.age_band}, {profile.sex}; {len(profile.conditions)} conditions):")
    for rec in results:
        print(f"  {rec.rank}. {rec.medication}  (score {rec.score})")
        print(f"     {rec.explanation}")
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
