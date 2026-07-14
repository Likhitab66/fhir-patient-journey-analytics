"""Pattern-mining tests on a tiny hand-built fixture with known answers."""

from __future__ import annotations

import pandas as pd
import pytest

from src.parse_fhir import FhirFrames
from src.treatment_patterns import (
    co_prescription_pairs,
    condition_medication_frequency,
    encounter_interval_stats,
    medication_sequences,
)


def _frames(
    medications: pd.DataFrame | None = None,
    conditions: pd.DataFrame | None = None,
    encounters: pd.DataFrame | None = None,
) -> FhirFrames:
    empty = pd.DataFrame()
    return FhirFrames(
        patients=empty,
        encounters=encounters if encounters is not None else empty,
        conditions=conditions if conditions is not None else empty,
        medications=medications if medications is not None else empty,
        procedures=empty,
        practitioners=empty,
        organizations=empty,
        referrals=empty,
    )


@pytest.fixture()
def basket_frames() -> FhirFrames:
    """4 baskets: {A,B}, {A,B}, {A}, {B,C} -> known support/lift values."""
    medications = pd.DataFrame(
        {
            "patient_id": ["p1", "p1", "p2", "p2", "p3", "p4", "p4"],
            "display": ["DrugA", "DrugB", "DrugA", "DrugB", "DrugA", "DrugB", "DrugC"],
            "condition_id": ["c1"] * 7,
            "authored_on": pd.to_datetime(["2023-01-01"] * 7),
        }
    )
    return _frames(medications=medications)


def test_co_prescription_known_answer(basket_frames: FhirFrames) -> None:
    pairs = co_prescription_pairs(basket_frames, min_pair_count=1)
    by_pair = {(row["med_a"], row["med_b"]): row for _, row in pairs.iterrows()}

    ab = by_pair[("DrugA", "DrugB")]
    assert ab["pair_count"] == 2
    assert ab["support"] == pytest.approx(0.5)
    # lift = 0.5 / (0.75 * 0.75) = 0.888...
    assert ab["lift"] == pytest.approx(0.889, abs=1e-3)

    bc = by_pair[("DrugB", "DrugC")]
    assert bc["pair_count"] == 1
    # lift = 0.25 / (0.75 * 0.25) = 1.333... -> sorted above the A/B pair
    assert bc["lift"] == pytest.approx(1.333, abs=1e-3)
    assert pairs.iloc[0]["med_a"] == "DrugB" and pairs.iloc[0]["med_b"] == "DrugC"


def test_co_prescription_min_count_filter(basket_frames: FhirFrames) -> None:
    pairs = co_prescription_pairs(basket_frames, min_pair_count=2)
    keys = {(row["med_a"], row["med_b"]) for _, row in pairs.iterrows()}
    assert keys == {("DrugA", "DrugB")}


@pytest.fixture()
def sequence_frames() -> FhirFrames:
    """Two patients both stepped DrugA -> DrugB for Hypertension."""
    conditions = pd.DataFrame(
        {
            "condition_id": ["c1", "c2"],
            "patient_id": ["p1", "p2"],
            "display": ["Hypertension", "Hypertension"],
        }
    )
    medications = pd.DataFrame(
        {
            "patient_id": ["p1", "p1", "p2", "p2"],
            "condition_id": ["c1", "c1", "c2", "c2"],
            "display": ["DrugA", "DrugB", "DrugA", "DrugB"],
            "authored_on": pd.to_datetime(
                ["2023-01-01", "2023-02-01", "2023-01-05", "2023-03-01"]
            ),
        }
    )
    return _frames(medications=medications, conditions=conditions)


def test_medication_sequences_known_answer(sequence_frames: FhirFrames) -> None:
    sequences = medication_sequences(sequence_frames)
    assert sequences == {
        "Hypertension": [{"from": "DrugA", "to": "DrugB", "n_patients": 2}]
    }


def test_condition_medication_frequency(sequence_frames: FhirFrames) -> None:
    freq = condition_medication_frequency(sequence_frames)
    assert freq.loc["Hypertension", "DrugA"] == 2
    assert freq.loc["Hypertension", "DrugB"] == 2


def test_encounter_interval_stats_known_answer() -> None:
    encounters = pd.DataFrame(
        {
            "patient_id": ["p1", "p1", "p1"],
            "start": pd.to_datetime(["2023-01-01", "2023-01-11", "2023-01-31"]),
            "reason_display": [None, None, None],
        }
    )
    stats = encounter_interval_stats(_frames(encounters=encounters))
    assert stats["overall"]["n_intervals"] == 2
    assert stats["overall"]["mean_days"] == pytest.approx(15.0)
    assert stats["overall"]["median_days"] == pytest.approx(15.0)
    assert stats["per_condition"] == {}
