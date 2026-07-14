"""Shared data layer: FHIR R4 bundle -> tidy pandas DataFrames.

Loads a FHIR R4 collection bundle, validates required fields and reference
integrity, and produces tidy DataFrames for patients, encounters, conditions,
medications, procedures, practitioners, organizations and derived referrals.

Usage
-----
    python -m src.parse_fhir --data data/fhir_bundle.json
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

DEFAULT_DATA = Path("data") / "fhir_bundle.json"
REFERENCE_DATE = date(2026, 1, 1)  # fixed "as of" date so ages are deterministic

PRIMARY_ORG_EXTENSION = (
    "https://synthetic.example.com/fhir/StructureDefinition/primary-organization"
)

# Required fields per resource type (validation is spot-check, not full profile).
REQUIRED_FIELDS: dict[str, tuple[str, ...]] = {
    "Patient": ("gender", "birthDate", "name"),
    "Practitioner": ("name",),
    "Organization": ("name",),
    "Encounter": ("status", "class", "subject", "period"),
    "Condition": ("code", "subject"),
    "MedicationRequest": ("status", "intent", "medicationCodeableConcept", "subject"),
    "Procedure": ("status", "code", "subject"),
}


@dataclass
class FhirFrames:
    """Tidy DataFrames extracted from one FHIR bundle."""

    patients: pd.DataFrame
    encounters: pd.DataFrame
    conditions: pd.DataFrame
    medications: pd.DataFrame
    procedures: pd.DataFrame
    practitioners: pd.DataFrame
    organizations: pd.DataFrame
    referrals: pd.DataFrame

    def summary(self) -> dict[str, int]:
        return {
            "patients": len(self.patients),
            "encounters": len(self.encounters),
            "conditions": len(self.conditions),
            "medications": len(self.medications),
            "procedures": len(self.procedures),
            "practitioners": len(self.practitioners),
            "organizations": len(self.organizations),
            "referrals": len(self.referrals),
        }


def load_bundle(path: Path | str) -> dict[str, Any]:
    """Load a bundle JSON file."""
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _ref_id(reference: dict[str, Any] | None) -> str | None:
    """'Practitioner/prac-01' -> 'prac-01' (None-safe)."""
    if not reference or "reference" not in reference:
        return None
    return reference["reference"].split("/")[-1]


def _first_coding(concept: dict[str, Any] | None) -> tuple[str | None, str | None]:
    """Return (code, display) of the first coding in a CodeableConcept."""
    if not concept:
        return None, None
    codings = concept.get("coding") or []
    if not codings:
        return None, concept.get("text")
    return codings[0].get("code"), codings[0].get("display") or concept.get("text")


def _iter_references(obj: Any) -> list[str]:
    """Collect every FHIR reference string anywhere in a resource."""
    found: list[str] = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key == "reference" and isinstance(value, str):
                found.append(value)
            else:
                found.extend(_iter_references(value))
    elif isinstance(obj, list):
        for item in obj:
            found.extend(_iter_references(item))
    return found


def validate_bundle(bundle: dict[str, Any]) -> list[str]:
    """Spot-validate FHIR shape. Returns a list of human-readable issues.

    Checks: bundle envelope, resourceType/id presence, per-type required
    fields, and reference integrity (every Type/id reference resolves to a
    resource in the bundle).
    """
    issues: list[str] = []
    if bundle.get("resourceType") != "Bundle":
        issues.append("root resourceType is not 'Bundle'")
        return issues
    entries = bundle.get("entry") or []
    if not entries:
        issues.append("bundle has no entries")
        return issues

    ids_by_type: dict[str, set[str]] = {}
    resources: list[dict[str, Any]] = []
    for i, entry in enumerate(entries):
        resource = entry.get("resource")
        if not isinstance(resource, dict):
            issues.append(f"entry[{i}] has no resource")
            continue
        rt = resource.get("resourceType")
        rid = resource.get("id")
        if not rt:
            issues.append(f"entry[{i}] resource missing resourceType")
            continue
        if not rid:
            issues.append(f"entry[{i}] ({rt}) missing id")
            continue
        ids_by_type.setdefault(rt, set()).add(rid)
        resources.append(resource)

    for resource in resources:
        rt, rid = resource["resourceType"], resource["id"]
        for field_name in REQUIRED_FIELDS.get(rt, ()):
            if field_name not in resource:
                issues.append(f"{rt}/{rid} missing required field '{field_name}'")
        for ref in _iter_references(resource):
            parts = ref.split("/")
            if len(parts) != 2:
                issues.append(f"{rt}/{rid} has malformed reference '{ref}'")
                continue
            target_type, target_id = parts
            if target_id not in ids_by_type.get(target_type, set()):
                issues.append(f"{rt}/{rid} references missing resource '{ref}'")
    return issues


def _by_type(bundle: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for entry in bundle.get("entry", []):
        resource = entry.get("resource", {})
        grouped.setdefault(resource.get("resourceType", "?"), []).append(resource)
    return grouped


def _patients_frame(resources: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for res in resources:
        birth = date.fromisoformat(res["birthDate"])
        age = (
            REFERENCE_DATE.year - birth.year
            - ((REFERENCE_DATE.month, REFERENCE_DATE.day) < (birth.month, birth.day))
        )
        name = (res.get("name") or [{}])[0]
        address = (res.get("address") or [{}])[0]
        rows.append(
            {
                "patient_id": res["id"],
                "family_name": name.get("family"),
                "given_name": (name.get("given") or [None])[0],
                "gender": res["gender"],
                "birth_date": res["birthDate"],
                "age": age,
                "city": address.get("city"),
                "state": address.get("state"),
                "pcp_id": _ref_id((res.get("generalPractitioner") or [None])[0]),
            }
        )
    return pd.DataFrame(rows)


def _participant_by_code(encounter: dict[str, Any], code: str) -> str | None:
    for participant in encounter.get("participant", []):
        for ptype in participant.get("type", []):
            for coding in ptype.get("coding", []):
                if coding.get("code") == code:
                    return _ref_id(participant.get("individual"))
    return None


def _encounters_frame(resources: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for res in resources:
        reason_code, reason_display = _first_coding((res.get("reasonCode") or [None])[0])
        type_code, type_display = _first_coding((res.get("type") or [None])[0])
        rows.append(
            {
                "encounter_id": res["id"],
                "patient_id": _ref_id(res.get("subject")),
                "status": res.get("status"),
                "class_code": (res.get("class") or {}).get("code"),
                "type_display": type_display,
                "start": pd.Timestamp(res["period"]["start"]),
                "end": pd.Timestamp(res["period"].get("end", res["period"]["start"])),
                "attending_id": _participant_by_code(res, "ATND"),
                "referrer_id": _participant_by_code(res, "REF"),
                "service_provider_org": _ref_id(res.get("serviceProvider")),
                "reason_code": reason_code,
                "reason_display": reason_display,
            }
        )
    return pd.DataFrame(rows).sort_values(["patient_id", "start"]).reset_index(drop=True)


def _conditions_frame(resources: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for res in resources:
        code, display = _first_coding(res.get("code"))
        rows.append(
            {
                "condition_id": res["id"],
                "patient_id": _ref_id(res.get("subject")),
                "encounter_id": _ref_id(res.get("encounter")),
                "code": code,
                "display": display,
                "onset": pd.Timestamp(res.get("onsetDateTime")),
            }
        )
    return pd.DataFrame(rows)


def _medications_frame(resources: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for res in resources:
        code, display = _first_coding(res.get("medicationCodeableConcept"))
        rows.append(
            {
                "medication_request_id": res["id"],
                "patient_id": _ref_id(res.get("subject")),
                "encounter_id": _ref_id(res.get("encounter")),
                "condition_id": _ref_id((res.get("reasonReference") or [None])[0]),
                "code": code,
                "display": display,
                "authored_on": pd.Timestamp(res.get("authoredOn")),
                "requester_id": _ref_id(res.get("requester")),
                "status": res.get("status"),
            }
        )
    return pd.DataFrame(rows)


def _procedures_frame(resources: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for res in resources:
        code, display = _first_coding(res.get("code"))
        performers = res.get("performer") or [{}]
        rows.append(
            {
                "procedure_id": res["id"],
                "patient_id": _ref_id(res.get("subject")),
                "encounter_id": _ref_id(res.get("encounter")),
                "code": code,
                "display": display,
                "performed_on": pd.Timestamp(res.get("performedDateTime")),
                "performer_id": _ref_id(performers[0].get("actor")),
            }
        )
    return pd.DataFrame(rows)


def _practitioners_frame(resources: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for res in resources:
        name = (res.get("name") or [{}])[0]
        qualification = (res.get("qualification") or [{}])[0]
        _code, specialty = _first_coding(qualification.get("code"))
        org_id = None
        for ext in res.get("extension", []):
            if ext.get("url") == PRIMARY_ORG_EXTENSION:
                org_id = _ref_id(ext.get("valueReference"))
        rows.append(
            {
                "practitioner_id": res["id"],
                "name": f"Dr. {(name.get('given') or [''])[0]} {name.get('family', '')}".strip(),
                "specialty": specialty,
                "org_id": org_id,
            }
        )
    return pd.DataFrame(rows)


def _organizations_frame(resources: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for res in resources:
        address = (res.get("address") or [{}])[0]
        _code, type_display = _first_coding((res.get("type") or [None])[0])
        rows.append(
            {
                "org_id": res["id"],
                "name": res.get("name"),
                "type": type_display,
                "city": address.get("city"),
            }
        )
    return pd.DataFrame(rows)


def _referrals_frame(encounters: pd.DataFrame, practitioners: pd.DataFrame) -> pd.DataFrame:
    """Derive referral events: encounters with both a referrer and an attender."""
    mask = (
        encounters["referrer_id"].notna()
        & encounters["attending_id"].notna()
        & (encounters["referrer_id"] != encounters["attending_id"])
    )
    referred = encounters.loc[
        mask,
        [
            "encounter_id", "patient_id", "start", "referrer_id",
            "attending_id", "service_provider_org", "reason_display",
        ],
    ].copy()
    prac_info = practitioners.set_index("practitioner_id")
    referred["from_practitioner"] = referred["referrer_id"]
    referred["to_practitioner"] = referred["attending_id"]
    referred["from_org"] = referred["referrer_id"].map(prac_info["org_id"])
    referred["to_org"] = referred["service_provider_org"]
    referred["specialty"] = referred["attending_id"].map(prac_info["specialty"])
    return referred[
        [
            "encounter_id", "patient_id", "start", "from_practitioner",
            "to_practitioner", "from_org", "to_org", "specialty", "reason_display",
        ]
    ].reset_index(drop=True)


def bundle_to_frames(bundle: dict[str, Any], strict: bool = True) -> FhirFrames:
    """Convert a bundle into tidy DataFrames, validating first.

    With ``strict=True`` (default) any validation issue raises ``ValueError``.
    """
    issues = validate_bundle(bundle)
    if issues and strict:
        preview = "; ".join(issues[:5])
        raise ValueError(f"bundle failed validation ({len(issues)} issues): {preview}")

    grouped = _by_type(bundle)
    encounters = _encounters_frame(grouped.get("Encounter", []))
    practitioners = _practitioners_frame(grouped.get("Practitioner", []))
    return FhirFrames(
        patients=_patients_frame(grouped.get("Patient", [])),
        encounters=encounters,
        conditions=_conditions_frame(grouped.get("Condition", [])),
        medications=_medications_frame(grouped.get("MedicationRequest", [])),
        procedures=_procedures_frame(grouped.get("Procedure", [])),
        practitioners=practitioners,
        organizations=_organizations_frame(grouped.get("Organization", [])),
        referrals=_referrals_frame(encounters, practitioners),
    )


def load_frames(path: Path | str = DEFAULT_DATA, strict: bool = True) -> FhirFrames:
    """Load bundle from disk and convert to DataFrames."""
    return bundle_to_frames(load_bundle(path), strict=strict)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Parse a FHIR bundle into DataFrames.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA,
                        help="bundle path (default: %(default)s)")
    args = parser.parse_args(argv)

    frames = load_frames(args.data)
    print(f"Parsed {args.data} (validation passed)")
    for name, count in frames.summary().items():
        print(f"  {name:<15} {count}")


if __name__ == "__main__":
    main()
