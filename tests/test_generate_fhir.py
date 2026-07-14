"""Generator tests: FHIR shape, reference integrity, determinism."""

from __future__ import annotations

import json
from typing import Any

from src.generate_fhir import build_bundle
from src.parse_fhir import REQUIRED_FIELDS

from .conftest import N_TEST_PATIENTS, TEST_SEED


def _collect_references(obj: Any, found: list[str]) -> None:
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key == "reference" and isinstance(value, str):
                found.append(value)
            else:
                _collect_references(value, found)
    elif isinstance(obj, list):
        for item in obj:
            _collect_references(item, found)


def test_bundle_envelope(small_bundle: dict) -> None:
    assert small_bundle["resourceType"] == "Bundle"
    assert small_bundle["type"] == "collection"
    assert len(small_bundle["entry"]) > 0
    for entry in small_bundle["entry"]:
        assert "fullUrl" in entry and "resource" in entry


def test_required_fields_present(small_bundle: dict) -> None:
    for entry in small_bundle["entry"]:
        resource = entry["resource"]
        assert resource.get("resourceType"), "resource missing resourceType"
        assert resource.get("id"), "resource missing id"
        for field_name in REQUIRED_FIELDS.get(resource["resourceType"], ()):
            assert field_name in resource, (
                f"{resource['resourceType']}/{resource['id']} missing '{field_name}'"
            )


def test_every_reference_resolves(small_bundle: dict) -> None:
    ids_by_type: dict[str, set[str]] = {}
    for entry in small_bundle["entry"]:
        resource = entry["resource"]
        ids_by_type.setdefault(resource["resourceType"], set()).add(resource["id"])

    for entry in small_bundle["entry"]:
        refs: list[str] = []
        _collect_references(entry["resource"], refs)
        for ref in refs:
            target_type, _, target_id = ref.partition("/")
            assert target_id, f"malformed reference {ref}"
            assert target_id in ids_by_type.get(target_type, set()), (
                f"{entry['resource']['resourceType']}/{entry['resource']['id']} "
                f"references missing {ref}"
            )


def test_expected_resource_types_present(small_bundle: dict) -> None:
    types = {entry["resource"]["resourceType"] for entry in small_bundle["entry"]}
    assert {
        "Patient", "Practitioner", "Organization", "Encounter",
        "Condition", "MedicationRequest", "Procedure",
    } <= types
    n_patients = sum(
        1 for e in small_bundle["entry"] if e["resource"]["resourceType"] == "Patient"
    )
    assert n_patients == N_TEST_PATIENTS


def test_codings_have_system_code_display(small_bundle: dict) -> None:
    for entry in small_bundle["entry"]:
        resource = entry["resource"]
        if resource["resourceType"] == "Condition":
            coding = resource["code"]["coding"][0]
            assert coding["system"].startswith("http")
            assert coding["code"] and coding["display"]
        if resource["resourceType"] == "MedicationRequest":
            coding = resource["medicationCodeableConcept"]["coding"][0]
            assert "rxnorm" in coding["system"]
            assert coding["code"] and coding["display"]


def test_deterministic_for_same_seed(small_bundle: dict) -> None:
    again = build_bundle(n_patients=N_TEST_PATIENTS, seed=TEST_SEED)
    assert json.dumps(small_bundle, sort_keys=True) == json.dumps(again, sort_keys=True)


def test_different_seed_differs() -> None:
    a = build_bundle(n_patients=10, seed=1)
    b = build_bundle(n_patients=10, seed=2)
    assert json.dumps(a, sort_keys=True) != json.dumps(b, sort_keys=True)
