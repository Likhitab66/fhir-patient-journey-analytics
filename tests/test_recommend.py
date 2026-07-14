"""Recommender tests: ranked output, explanations, exclusion invariant."""

from __future__ import annotations

import pytest

from src.parse_fhir import FhirFrames
from src.recommend import (
    PatientProfile,
    age_band,
    ingredient,
    profile_from_patient,
    recommend,
)


def _patients_with_history(frames: FhirFrames, minimum_conditions: int = 1) -> list[str]:
    counts = frames.conditions.groupby("patient_id").size()
    with_meds = set(frames.medications["patient_id"])
    return sorted(
        pid for pid, n in counts.items() if n >= minimum_conditions and pid in with_meds
    )


def test_returns_ranked_list_with_explanations(small_frames: FhirFrames) -> None:
    target = _patients_with_history(small_frames, minimum_conditions=2)[0]
    profile = profile_from_patient(small_frames, target)
    results = recommend(small_frames, profile, top_n=5)

    assert 0 < len(results) <= 5
    assert [rec.rank for rec in results] == list(range(1, len(results) + 1))
    scores = [rec.score for rec in results]
    assert scores == sorted(scores, reverse=True)
    for rec in results:
        assert rec.medication
        assert rec.supporting_patients > 0
        assert rec.cohort_size >= rec.supporting_patients
        assert "cohort" in rec.explanation


def test_never_recommends_current_medication(small_frames: FhirFrames) -> None:
    for target in _patients_with_history(small_frames)[:10]:
        profile = profile_from_patient(small_frames, target)
        taken_ingredients = {ingredient(med) for med in profile.medications}
        for rec in recommend(small_frames, profile, top_n=10):
            assert rec.medication not in profile.medications
            assert ingredient(rec.medication) not in taken_ingredients


def test_ad_hoc_profile_excludes_ingredient_dose_variants(small_frames: FhirFrames) -> None:
    profile = PatientProfile(
        age_band=age_band(63),
        sex="female",
        conditions=frozenset({"Type 2 diabetes mellitus", "Essential hypertension"}),
        medications=frozenset({"Metformin 500 MG oral tablet"}),
    )
    results = recommend(small_frames, profile, top_n=8)
    assert results, "expected suggestions for a common comorbidity profile"
    for rec in results:
        assert ingredient(rec.medication) != "metformin"


def test_unknown_patient_raises(small_frames: FhirFrames) -> None:
    with pytest.raises(KeyError):
        profile_from_patient(small_frames, "pat-9999")


def test_deterministic_ranking(small_frames: FhirFrames) -> None:
    target = _patients_with_history(small_frames)[0]
    profile = profile_from_patient(small_frames, target)
    first = [rec.medication for rec in recommend(small_frames, profile, top_n=5)]
    second = [rec.medication for rec in recommend(small_frames, profile, top_n=5)]
    assert first == second
