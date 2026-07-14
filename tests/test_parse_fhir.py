"""Parser tests: round-trip counts and validation behavior."""

from __future__ import annotations

import copy

import pytest

from src.parse_fhir import FhirFrames, bundle_to_frames, validate_bundle


def _count(bundle: dict, resource_type: str) -> int:
    return sum(
        1 for e in bundle["entry"] if e["resource"]["resourceType"] == resource_type
    )


def test_round_trip_counts(small_bundle: dict, small_frames: FhirFrames) -> None:
    assert len(small_frames.patients) == _count(small_bundle, "Patient")
    assert len(small_frames.encounters) == _count(small_bundle, "Encounter")
    assert len(small_frames.conditions) == _count(small_bundle, "Condition")
    assert len(small_frames.medications) == _count(small_bundle, "MedicationRequest")
    assert len(small_frames.procedures) == _count(small_bundle, "Procedure")
    assert len(small_frames.practitioners) == _count(small_bundle, "Practitioner")
    assert len(small_frames.organizations) == _count(small_bundle, "Organization")


def test_referrals_match_ref_participants(small_bundle: dict, small_frames: FhirFrames) -> None:
    n_ref_encounters = 0
    for entry in small_bundle["entry"]:
        resource = entry["resource"]
        if resource["resourceType"] != "Encounter":
            continue
        codes = {
            coding.get("code")
            for participant in resource.get("participant", [])
            for ptype in participant.get("type", [])
            for coding in ptype.get("coding", [])
        }
        if "REF" in codes and "ATND" in codes:
            n_ref_encounters += 1
    assert len(small_frames.referrals) == n_ref_encounters
    assert len(small_frames.referrals) > 0
    assert (
        small_frames.referrals["from_practitioner"]
        != small_frames.referrals["to_practitioner"]
    ).all()


def test_valid_bundle_has_no_issues(small_bundle: dict) -> None:
    assert validate_bundle(small_bundle) == []


def test_broken_reference_is_reported(small_bundle: dict) -> None:
    corrupted = copy.deepcopy(small_bundle)
    for entry in corrupted["entry"]:
        if entry["resource"]["resourceType"] == "Encounter":
            entry["resource"]["subject"]["reference"] = "Patient/does-not-exist"
            break
    issues = validate_bundle(corrupted)
    assert any("does-not-exist" in issue for issue in issues)
    with pytest.raises(ValueError, match="failed validation"):
        bundle_to_frames(corrupted, strict=True)


def test_missing_required_field_is_reported(small_bundle: dict) -> None:
    corrupted = copy.deepcopy(small_bundle)
    for entry in corrupted["entry"]:
        if entry["resource"]["resourceType"] == "Patient":
            del entry["resource"]["gender"]
            break
    issues = validate_bundle(corrupted)
    assert any("gender" in issue for issue in issues)


def test_patient_ages_are_plausible(small_frames: FhirFrames) -> None:
    assert small_frames.patients["age"].between(18, 95).all()
