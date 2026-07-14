"""Synthetic FHIR R4 bundle generator.

Generates a deterministic, seeded FHIR R4 ``Bundle`` (type ``collection``)
containing Patient, Practitioner, Organization, Encounter, Condition,
MedicationRequest and Procedure resources for ~500 synthetic patients.

Clinical content models ten conditions across cardiology, oncology and
endocrinology with condition-appropriate medication lines (first-line ->
second-line -> third-line), comorbidity correlations, and referral chains
(PCP -> specialist across organizations) encoded via ``Encounter.participant``
(ATND = attending, REF = referrer) plus ``Encounter.serviceProvider``.

All codes are fictional-but-plausible SNOMED / RxNorm style codings on
synthetic people. Nothing here is real patient data or medical guidance.

Usage
-----
    python -m src.generate_fhir --patients 500 --seed 42 --out data/fhir_bundle.json
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

SNOMED = "http://snomed.info/sct"
RXNORM = "http://www.nlm.nih.gov/research/umls/rxnorm"
V3_PARTICIPATION = "http://terminology.hl7.org/CodeSystem/v3-ParticipationType"
V3_ACT_CODE = "http://terminology.hl7.org/CodeSystem/v3-ActCode"
CONDITION_CLINICAL = "http://terminology.hl7.org/CodeSystem/condition-clinical"
CONDITION_VERIFICATION = "http://terminology.hl7.org/CodeSystem/condition-ver-status"
CONDITION_CATEGORY = "http://terminology.hl7.org/CodeSystem/condition-category"
ORG_TYPE = "http://terminology.hl7.org/CodeSystem/organization-type"
PRIMARY_ORG_EXTENSION = (
    "https://synthetic.example.com/fhir/StructureDefinition/primary-organization"
)
FULL_URL_BASE = "https://synthetic.example.com/fhir"

DEFAULT_SEED = 42
DEFAULT_PATIENTS = 500
DEFAULT_OUT = Path("data") / "fhir_bundle.json"

OBSERVATION_START = date(2022, 1, 1)
OBSERVATION_END = date(2025, 6, 30)


@dataclass(frozen=True)
class ConditionSpec:
    """Clinical model for one synthetic condition."""

    name: str
    code: str
    specialty: str  # managing specialty for referrals
    prevalence: float
    referral_prob: float  # probability the PCP refers to the managing specialty
    med_lines: tuple[tuple[tuple[str, str], ...], ...]  # lines of (rxnorm, display)
    first_line_combo: int  # how many first-line meds are started together
    procedures: tuple[tuple[str, str], ...]  # (snomed, display)
    female_multiplier: float = 1.0  # prevalence multiplier when patient is female
    age_curve: tuple[float, float, float] = (1.0, 1.0, 1.0)  # <50, 50-64, >=65


CONDITIONS: tuple[ConditionSpec, ...] = (
    ConditionSpec(
        name="Obesity",
        code="414916001",
        specialty="Endocrinology",
        prevalence=0.16,
        referral_prob=0.35,
        med_lines=(
            (("2553501", "Semaglutide 2.4 MG injection"),),
            (("826919", "Phentermine 37.5 MG oral tablet"),),
            (("312301", "Orlistat 120 MG oral capsule"),),
        ),
        first_line_combo=1,
        procedures=(("698094009", "Body composition assessment"),),
        age_curve=(1.1, 1.1, 0.8),
    ),
    ConditionSpec(
        name="Essential hypertension",
        code="59621000",
        specialty="Cardiology",
        prevalence=0.32,
        referral_prob=0.22,
        med_lines=(
            (
                ("314076", "Lisinopril 10 MG oral tablet"),
                ("197361", "Amlodipine 5 MG oral tablet"),
            ),
            (
                ("979467", "Losartan 50 MG oral tablet"),
                ("310798", "Hydrochlorothiazide 25 MG oral tablet"),
            ),
            (("197500", "Chlorthalidone 25 MG oral tablet"),),
        ),
        first_line_combo=1,
        procedures=(("46973005", "Blood pressure monitoring"),),
        age_curve=(0.7, 1.1, 1.3),
    ),
    ConditionSpec(
        name="Type 2 diabetes mellitus",
        code="44054006",
        specialty="Endocrinology",
        prevalence=0.20,
        referral_prob=0.55,
        med_lines=(
            (("860975", "Metformin 500 MG oral tablet"),),
            (
                ("1545653", "Empagliflozin 10 MG oral tablet"),
                ("1991302", "Semaglutide 0.5 MG injection"),
            ),
            (("285018", "Insulin glargine 100 UNT/ML injection"),),
        ),
        first_line_combo=1,
        procedures=(
            ("401191002", "Diabetic foot examination"),
            ("170757007", "Retinal screening"),
        ),
        age_curve=(0.7, 1.2, 1.2),
    ),
    ConditionSpec(
        name="Hyperlipidemia",
        code="55822004",
        specialty="Cardiology",
        prevalence=0.28,
        referral_prob=0.12,
        med_lines=(
            (
                ("617312", "Atorvastatin 20 MG oral tablet"),
                ("859751", "Rosuvastatin 10 MG oral tablet"),
            ),
            (("349556", "Ezetimibe 10 MG oral tablet"),),
            (("1659155", "Evolocumab 140 MG injection"),),
        ),
        first_line_combo=1,
        procedures=(("121868005", "Lipid panel"),),
        age_curve=(0.8, 1.2, 1.2),
    ),
    ConditionSpec(
        name="Coronary artery disease",
        code="53741008",
        specialty="Cardiology",
        prevalence=0.085,
        referral_prob=0.85,
        med_lines=(
            (
                ("243670", "Aspirin 81 MG oral tablet"),
                ("617311", "Atorvastatin 40 MG oral tablet"),
            ),
            (("309362", "Clopidogrel 75 MG oral tablet"),),
            (("721562", "Ranolazine 500 MG oral tablet"),),
        ),
        first_line_combo=2,
        procedures=(
            ("33367005", "Coronary angiography"),
            ("415070008", "Percutaneous coronary intervention"),
        ),
        age_curve=(0.4, 1.0, 1.6),
    ),
    ConditionSpec(
        name="Atrial fibrillation",
        code="49436004",
        specialty="Cardiology",
        prevalence=0.07,
        referral_prob=0.90,
        med_lines=(
            (
                ("1364445", "Apixaban 5 MG oral tablet"),
                ("866514", "Metoprolol succinate 50 MG oral tablet"),
            ),
            (
                ("830861", "Diltiazem 120 MG extended release capsule"),
                ("197604", "Digoxin 125 MCG oral tablet"),
            ),
            (("835570", "Amiodarone 200 MG oral tablet"),),
        ),
        first_line_combo=2,
        procedures=(
            ("29303009", "Electrocardiogram"),
            ("18286008", "Catheter ablation of cardiac tissue"),
        ),
        age_curve=(0.3, 0.9, 1.8),
    ),
    ConditionSpec(
        name="Congestive heart failure",
        code="42343007",
        specialty="Cardiology",
        prevalence=0.055,
        referral_prob=0.90,
        med_lines=(
            (
                ("310429", "Furosemide 40 MG oral tablet"),
                ("200033", "Carvedilol 12.5 MG oral tablet"),
            ),
            (("1656349", "Sacubitril/Valsartan 49-51 MG oral tablet"),),
            (("313096", "Spironolactone 25 MG oral tablet"),),
        ),
        first_line_combo=2,
        procedures=(("40701008", "Echocardiography"),),
        age_curve=(0.3, 0.9, 1.8),
    ),
    ConditionSpec(
        name="Hypothyroidism",
        code="40930008",
        specialty="Endocrinology",
        prevalence=0.11,
        referral_prob=0.40,
        med_lines=(
            (("966224", "Levothyroxine 50 MCG oral tablet"),),
            (("966282", "Levothyroxine 100 MCG oral tablet"),),
            (("313396", "Liothyronine 25 MCG oral tablet"),),
        ),
        first_line_combo=1,
        procedures=(("35650009", "Thyroid function panel"),),
        female_multiplier=2.2,
        age_curve=(0.9, 1.1, 1.1),
    ),
    ConditionSpec(
        name="Malignant neoplasm of breast",
        code="254837009",
        specialty="Oncology",
        prevalence=0.045,
        referral_prob=1.0,
        med_lines=(
            (
                ("198240", "Tamoxifen 20 MG oral tablet"),
                ("151124", "Anastrozole 1 MG oral tablet"),
            ),
            (("583214", "Paclitaxel 100 MG injection"),),
            (("1658084", "Trastuzumab 150 MG injection"),),
        ),
        first_line_combo=1,
        procedures=(
            ("392021009", "Lumpectomy of breast"),
            ("447365002", "Sentinel lymph node biopsy"),
        ),
        female_multiplier=9.0,
        age_curve=(0.5, 1.3, 1.3),
    ),
    ConditionSpec(
        name="Non-small cell lung cancer",
        code="254637007",
        specialty="Oncology",
        prevalence=0.032,
        referral_prob=1.0,
        med_lines=(
            (
                ("597195", "Carboplatin 150 MG injection"),
                ("544557", "Pemetrexed 500 MG injection"),
            ),
            (("1547545", "Pembrolizumab 100 MG injection"),),
            (("1721560", "Osimertinib 80 MG oral tablet"),),
        ),
        first_line_combo=2,
        procedures=(
            ("173171007", "Biopsy of lung"),
            ("399208008", "Chest CT for staging"),
        ),
        age_curve=(0.2, 1.0, 1.9),
    ),
)

# If a patient already has <key>, add <value> to the probability of the other
# condition. Evaluated in CONDITIONS order, so drivers are listed first above.
COMORBIDITY_BOOSTS: dict[str, dict[str, float]] = {
    "Obesity": {"Type 2 diabetes mellitus": 0.18, "Essential hypertension": 0.12},
    "Essential hypertension": {
        "Hyperlipidemia": 0.15,
        "Coronary artery disease": 0.08,
        "Atrial fibrillation": 0.05,
        "Congestive heart failure": 0.05,
    },
    "Type 2 diabetes mellitus": {
        "Hyperlipidemia": 0.12,
        "Coronary artery disease": 0.10,
        "Congestive heart failure": 0.04,
    },
    "Hyperlipidemia": {"Coronary artery disease": 0.08},
    "Coronary artery disease": {"Congestive heart failure": 0.10},
    "Atrial fibrillation": {"Congestive heart failure": 0.12},
}

SPECIALTY_CODES: dict[str, str] = {
    "Primary Care": "408443003",
    "Cardiology": "394579002",
    "Endocrinology": "394583002",
    "Oncology": "394593009",
}

# (org_id, name, city, specialty served)
ORGANIZATIONS: tuple[tuple[str, str, str, str], ...] = (
    ("org-01", "Maple Grove Family Medicine", "Riverton", "Primary Care"),
    ("org-02", "Cedar Park Community Clinic", "Cedar Falls", "Primary Care"),
    ("org-03", "Northgate Family Health", "Northgate", "Primary Care"),
    ("org-04", "Lakeview Internal Medicine", "Lakeview", "Primary Care"),
    ("org-05", "Riverside Primary Care", "Riverton", "Primary Care"),
    ("org-06", "Summit Heart and Vascular Institute", "Riverton", "Cardiology"),
    ("org-07", "Harborview Cardiology Center", "Lakeview", "Cardiology"),
    ("org-08", "Prairie Endocrine and Diabetes Center", "Cedar Falls", "Endocrinology"),
    ("org-09", "Metabolic Health Institute", "Northgate", "Endocrinology"),
    ("org-10", "Beacon Cancer Center", "Riverton", "Oncology"),
    ("org-11", "Horizon Oncology Institute", "Lakeview", "Oncology"),
)

# (practitioner_id, family, given, specialty, org_id)
PRACTITIONERS: tuple[tuple[str, str, str, str, str], ...] = (
    ("prac-01", "Whitfield", "Nora", "Primary Care", "org-01"),
    ("prac-02", "Okafor", "Chidi", "Primary Care", "org-01"),
    ("prac-03", "Marsh", "Elena", "Primary Care", "org-02"),
    ("prac-04", "Delgado", "Ruben", "Primary Care", "org-02"),
    ("prac-05", "Lindqvist", "Astrid", "Primary Care", "org-03"),
    ("prac-06", "Boateng", "Kwame", "Primary Care", "org-03"),
    ("prac-07", "Kowalski", "Marta", "Primary Care", "org-04"),
    ("prac-08", "Nair", "Devika", "Primary Care", "org-04"),
    ("prac-09", "Fontaine", "Luc", "Primary Care", "org-05"),
    ("prac-10", "Herrera", "Camila", "Primary Care", "org-05"),
    ("prac-11", "Aldridge", "Simon", "Primary Care", "org-01"),
    ("prac-12", "Tanaka", "Yuki", "Primary Care", "org-03"),
    ("prac-13", "Vasquez", "Mariana", "Cardiology", "org-06"),
    ("prac-14", "Osei", "Kofi", "Cardiology", "org-06"),
    ("prac-15", "Brandt", "Ingrid", "Cardiology", "org-06"),
    ("prac-16", "Callahan", "Rory", "Cardiology", "org-07"),
    ("prac-17", "Iyer", "Priya", "Cardiology", "org-07"),
    ("prac-18", "Novak", "Tomas", "Cardiology", "org-07"),
    ("prac-19", "Ferreira", "Beatriz", "Endocrinology", "org-08"),
    ("prac-20", "Haugen", "Erik", "Endocrinology", "org-08"),
    ("prac-21", "Choudhury", "Ayesha", "Endocrinology", "org-09"),
    ("prac-22", "Petrov", "Dmitri", "Endocrinology", "org-09"),
    ("prac-23", "Salinas", "Ines", "Endocrinology", "org-08"),
    ("prac-24", "Mwangi", "Grace", "Oncology", "org-10"),
    ("prac-25", "Bergstrom", "Nils", "Oncology", "org-10"),
    ("prac-26", "Rahman", "Farah", "Oncology", "org-11"),
    ("prac-27", "Castellano", "Marco", "Oncology", "org-11"),
    ("prac-28", "Adeyemi", "Folake", "Oncology", "org-10"),
)

GIVEN_NAMES_FEMALE = (
    "Amara", "Bianca", "Clara", "Daniela", "Esther", "Freya", "Gwen", "Halima",
    "Iris", "Jasmine", "Katya", "Leona", "Maren", "Naomi", "Odette", "Paloma",
    "Quinn", "Rosa", "Sofia", "Talia", "Uma", "Vera", "Willa", "Ximena", "Yara", "Zoe",
)
GIVEN_NAMES_MALE = (
    "Anders", "Bruno", "Caleb", "Dario", "Emil", "Felix", "Gideon", "Hassan",
    "Ivan", "Jonas", "Kenji", "Lorenzo", "Mateo", "Noel", "Owen", "Pavel",
    "Quentin", "Rafael", "Silas", "Theo", "Ulric", "Victor", "Wesley", "Xavier",
    "Yusuf", "Zane",
)
FAMILY_NAMES = (
    "Albright", "Bakker", "Castellanos", "Dupont", "Eriksen", "Fujimoto",
    "Galloway", "Hartmann", "Ibarra", "Jansen", "Kaminski", "Lindstrom",
    "Moreau", "Nakamura", "Oyelaran", "Pemberton", "Quintero", "Rasmussen",
    "Sandoval", "Takahashi", "Ueda", "Villanueva", "Wexler", "Yamada",
    "Zielinski", "Ashworth", "Beaumont", "Carmichael", "Densmore", "Ellington",
)
CITIES = ("Riverton", "Cedar Falls", "Northgate", "Lakeview", "Fairhaven", "Westbrook")

ENCOUNTER_TYPES = {
    "wellness": ("410620009", "Well child/adult visit"),
    "office": ("185349003", "Encounter for check up"),
    "consult": ("11429006", "Specialist consultation"),
    "followup": ("185389009", "Follow-up visit"),
}


@dataclass
class _State:
    """Mutable generation state: rng, counters and accumulated resources."""

    rng: random.Random
    resources: list[dict[str, Any]] = field(default_factory=list)
    counters: dict[str, int] = field(default_factory=dict)

    def next_id(self, prefix: str) -> str:
        self.counters[prefix] = self.counters.get(prefix, 0) + 1
        return f"{prefix}-{self.counters[prefix]:05d}"

    def add(self, resource: dict[str, Any]) -> None:
        self.resources.append(resource)


def _codeable(system: str, code: str, display: str) -> dict[str, Any]:
    return {"coding": [{"system": system, "code": code, "display": display}], "text": display}


def _iso(day: date) -> str:
    return day.isoformat()


def _iso_dt(day: date, hour: int = 9) -> str:
    return datetime(day.year, day.month, day.day, hour, 0, 0).isoformat() + "Z"


def _age_band_index(age: int) -> int:
    if age < 50:
        return 0
    if age < 65:
        return 1
    return 2


def _make_organizations(state: _State) -> None:
    for org_id, name, city, _specialty in ORGANIZATIONS:
        state.add(
            {
                "resourceType": "Organization",
                "id": org_id,
                "active": True,
                "name": name,
                "type": [
                    {
                        "coding": [
                            {"system": ORG_TYPE, "code": "prov", "display": "Healthcare Provider"}
                        ]
                    }
                ],
                "address": [{"city": city, "state": "CO", "country": "US"}],
            }
        )


def _make_practitioners(state: _State) -> None:
    for prac_id, family, given, specialty, org_id in PRACTITIONERS:
        state.add(
            {
                "resourceType": "Practitioner",
                "id": prac_id,
                "active": True,
                "name": [{"use": "official", "family": family, "given": [given], "prefix": ["Dr."]}],
                "qualification": [
                    {"code": _codeable(SNOMED, SPECIALTY_CODES[specialty], specialty)}
                ],
                "extension": [
                    {
                        "url": PRIMARY_ORG_EXTENSION,
                        "valueReference": {"reference": f"Organization/{org_id}"},
                    }
                ],
            }
        )


def _preferred_specialists(rng: random.Random) -> dict[str, dict[str, str]]:
    """Assign each PCP a preferred specialist per specialty (weighted -> hubs)."""
    by_specialty: dict[str, list[str]] = {}
    for prac_id, _f, _g, specialty, _o in PRACTITIONERS:
        by_specialty.setdefault(specialty, []).append(prac_id)
    pcp_ids = by_specialty["Primary Care"]
    preferred: dict[str, dict[str, str]] = {}
    for pcp in pcp_ids:
        preferred[pcp] = {}
        for specialty in ("Cardiology", "Endocrinology", "Oncology"):
            pool = by_specialty[specialty]
            # Front-loaded weights concentrate referrals on a few hub specialists.
            weights = [4.0, 3.0] + [1.0] * (len(pool) - 2)
            preferred[pcp][specialty] = rng.choices(pool, weights=weights, k=1)[0]
    return preferred


def _pick_conditions(rng: random.Random, sex: str, age: int) -> list[ConditionSpec]:
    chosen: list[ConditionSpec] = []
    chosen_names: set[str] = set()
    band = _age_band_index(age)
    for spec in CONDITIONS:
        prob = spec.prevalence * spec.age_curve[band]
        if sex == "female":
            prob *= spec.female_multiplier
        else:
            # Keep overall prevalence roughly stable for sex-biased conditions.
            prob *= max(0.05, 2.0 - spec.female_multiplier) if spec.female_multiplier > 1 else 1.0
        for driver, boosts in COMORBIDITY_BOOSTS.items():
            if driver in chosen_names and spec.name in boosts:
                prob += boosts[spec.name]
        if rng.random() < min(prob, 0.95):
            chosen.append(spec)
            chosen_names.add(spec.name)
    return chosen


def _encounter(
    state: _State,
    patient_id: str,
    day: date,
    enc_type: str,
    attending: str,
    service_org: str,
    referrer: str | None = None,
    reason: ConditionSpec | None = None,
) -> str:
    enc_id = state.next_id("enc")
    type_code, type_display = ENCOUNTER_TYPES[enc_type]
    participants: list[dict[str, Any]] = [
        {
            "type": [
                {"coding": [{"system": V3_PARTICIPATION, "code": "ATND", "display": "attender"}]}
            ],
            "individual": {"reference": f"Practitioner/{attending}"},
        }
    ]
    if referrer is not None:
        participants.append(
            {
                "type": [
                    {"coding": [{"system": V3_PARTICIPATION, "code": "REF", "display": "referrer"}]}
                ],
                "individual": {"reference": f"Practitioner/{referrer}"},
            }
        )
    resource: dict[str, Any] = {
        "resourceType": "Encounter",
        "id": enc_id,
        "status": "finished",
        "class": {"system": V3_ACT_CODE, "code": "AMB", "display": "ambulatory"},
        "type": [_codeable(SNOMED, type_code, type_display)],
        "subject": {"reference": f"Patient/{patient_id}"},
        "participant": participants,
        "period": {"start": _iso_dt(day), "end": _iso_dt(day, hour=10)},
        "serviceProvider": {"reference": f"Organization/{service_org}"},
    }
    if reason is not None:
        resource["reasonCode"] = [_codeable(SNOMED, reason.code, reason.name)]
    state.add(resource)
    return enc_id


def _condition(
    state: _State, patient_id: str, enc_id: str, spec: ConditionSpec, onset: date
) -> str:
    cond_id = state.next_id("cond")
    state.add(
        {
            "resourceType": "Condition",
            "id": cond_id,
            "clinicalStatus": {
                "coding": [{"system": CONDITION_CLINICAL, "code": "active", "display": "Active"}]
            },
            "verificationStatus": {
                "coding": [
                    {"system": CONDITION_VERIFICATION, "code": "confirmed", "display": "Confirmed"}
                ]
            },
            "category": [
                {
                    "coding": [
                        {
                            "system": CONDITION_CATEGORY,
                            "code": "encounter-diagnosis",
                            "display": "Encounter Diagnosis",
                        }
                    ]
                }
            ],
            "code": _codeable(SNOMED, spec.code, spec.name),
            "subject": {"reference": f"Patient/{patient_id}"},
            "encounter": {"reference": f"Encounter/{enc_id}"},
            "onsetDateTime": _iso_dt(onset),
            "recordedDate": _iso_dt(onset),
        }
    )
    return cond_id


def _medication_request(
    state: _State,
    patient_id: str,
    enc_id: str,
    cond_id: str,
    prescriber: str,
    med: tuple[str, str],
    day: date,
) -> str:
    med_id = state.next_id("med")
    code, display = med
    state.add(
        {
            "resourceType": "MedicationRequest",
            "id": med_id,
            "status": "active",
            "intent": "order",
            "medicationCodeableConcept": _codeable(RXNORM, code, display),
            "subject": {"reference": f"Patient/{patient_id}"},
            "encounter": {"reference": f"Encounter/{enc_id}"},
            "authoredOn": _iso_dt(day),
            "requester": {"reference": f"Practitioner/{prescriber}"},
            "reasonReference": [{"reference": f"Condition/{cond_id}"}],
            "dosageInstruction": [{"text": "Take as directed by prescriber"}],
        }
    )
    return med_id


def _procedure(
    state: _State,
    patient_id: str,
    enc_id: str,
    performer: str,
    proc: tuple[str, str],
    day: date,
) -> str:
    proc_id = state.next_id("proc")
    code, display = proc
    state.add(
        {
            "resourceType": "Procedure",
            "id": proc_id,
            "status": "completed",
            "code": _codeable(SNOMED, code, display),
            "subject": {"reference": f"Patient/{patient_id}"},
            "encounter": {"reference": f"Encounter/{enc_id}"},
            "performedDateTime": _iso_dt(day),
            "performer": [{"actor": {"reference": f"Practitioner/{performer}"}}],
        }
    )
    return proc_id


def _specialists_by_specialty() -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for prac_id, _f, _g, specialty, _o in PRACTITIONERS:
        out.setdefault(specialty, []).append(prac_id)
    return out


def _org_of(prac_id: str) -> str:
    for pid, _f, _g, _s, org_id in PRACTITIONERS:
        if pid == prac_id:
            return org_id
    raise KeyError(prac_id)


def _simulate_condition_journey(
    state: _State,
    patient_id: str,
    spec: ConditionSpec,
    pcp: str,
    pcp_org: str,
    preferred: dict[str, dict[str, str]],
    specialists: dict[str, list[str]],
    prior_specialist: tuple[str, str] | None,
) -> tuple[str, str] | None:
    """Generate encounters/condition/meds/procedures for one condition.

    Returns the (specialist, specialist_org) managing this condition when a
    referral happened, so a later condition can be referred specialist ->
    specialist (cross-specialty referral chains), else ``None``.
    """
    rng = state.rng
    onset_offset = rng.randint(0, (OBSERVATION_END - OBSERVATION_START).days - 240)
    onset = OBSERVATION_START + timedelta(days=onset_offset)

    # Index encounter with the PCP where the condition is recorded.
    index_enc = _encounter(state, patient_id, onset, "office", pcp, pcp_org, reason=spec)
    cond_id = _condition(state, patient_id, index_enc, spec, onset)

    referred = rng.random() < spec.referral_prob
    if referred:
        # Referral source: usually the PCP; sometimes a specialist already
        # managing this patient refers across specialties (chain referrals).
        referrer, referrer_kind = pcp, "pcp"
        if prior_specialist is not None and rng.random() < 0.35:
            referrer, referrer_kind = prior_specialist[0], "specialist"
        pool = specialists[spec.specialty]
        if referrer_kind == "pcp" and rng.random() < 0.70:
            specialist = preferred[pcp][spec.specialty]
        else:
            specialist = rng.choice(pool)
        if specialist == referrer:  # a specialist never refers to themselves
            specialist = rng.choice([s for s in pool if s != referrer])
        specialist_org = _org_of(specialist)
        consult_day = onset + timedelta(days=rng.randint(7, 45))
        treat_enc = _encounter(
            state, patient_id, consult_day, "consult", specialist,
            specialist_org, referrer=referrer, reason=spec,
        )
        prescriber, treat_org, treat_day = specialist, specialist_org, consult_day
    else:
        treat_enc = index_enc
        prescriber, treat_org, treat_day = pcp, pcp_org, onset
        specialist = None
        specialist_org = None

    # First-line medications (combos are started together -> co-prescriptions).
    line1 = list(spec.med_lines[0])
    n_first = min(spec.first_line_combo, len(line1))
    first_meds = line1 if n_first == len(line1) else rng.sample(line1, n_first)
    for med in first_meds:
        _medication_request(state, patient_id, treat_enc, cond_id, prescriber, med, treat_day)
    if rng.random() < 0.65:
        _procedure(state, patient_id, treat_enc, prescriber, rng.choice(list(spec.procedures)),
                   treat_day)

    # Follow-up encounters with possible escalation to later lines of therapy.
    n_followups = rng.randint(1, 4)
    current_line = 1
    day = treat_day
    for _ in range(n_followups):
        day = day + timedelta(days=rng.randint(60, 180))
        if day > OBSERVATION_END:
            break
        enc = _encounter(
            state, patient_id, day, "followup", prescriber, treat_org, reason=spec
        )
        escalate = current_line < len(spec.med_lines) and rng.random() < 0.40
        if escalate:
            next_line = list(spec.med_lines[current_line])
            med = rng.choice(next_line)
            _medication_request(state, patient_id, enc, cond_id, prescriber, med, day)
            current_line += 1
        if rng.random() < 0.15:
            _procedure(state, patient_id, enc, prescriber, rng.choice(list(spec.procedures)), day)

    if referred and specialist is not None and specialist_org is not None:
        return specialist, specialist_org
    return None


def _make_patient(state: _State, index: int, preferred: dict[str, dict[str, str]],
                  specialists: dict[str, list[str]]) -> None:
    rng = state.rng
    patient_id = f"pat-{index:04d}"
    sex = rng.choice(("female", "male"))
    # Age skews middle-aged/older, as in a chronic-disease panel.
    age = int(rng.triangular(18, 92, 62))
    birth_year = 2026 - age
    birth = date(birth_year, rng.randint(1, 12), rng.randint(1, 28))
    given = rng.choice(GIVEN_NAMES_FEMALE if sex == "female" else GIVEN_NAMES_MALE)
    family = rng.choice(FAMILY_NAMES)
    city = rng.choice(CITIES)
    pcp = rng.choice(specialists["Primary Care"])
    pcp_org = _org_of(pcp)

    state.add(
        {
            "resourceType": "Patient",
            "id": patient_id,
            "active": True,
            "name": [{"use": "official", "family": family, "given": [given]}],
            "gender": sex,
            "birthDate": _iso(birth),
            "address": [{"city": city, "state": "CO", "country": "US"}],
            "generalPractitioner": [{"reference": f"Practitioner/{pcp}"}],
        }
    )

    # Everyone gets at least one wellness visit with their PCP.
    for _ in range(rng.randint(1, 2)):
        wellness_offset = rng.randint(0, (OBSERVATION_END - OBSERVATION_START).days)
        _encounter(
            state, patient_id, OBSERVATION_START + timedelta(days=wellness_offset),
            "wellness", pcp, pcp_org,
        )

    prior_specialist: tuple[str, str] | None = None
    for spec in _pick_conditions(rng, sex, age):
        managed_by = _simulate_condition_journey(
            state, patient_id, spec, pcp, pcp_org, preferred, specialists, prior_specialist
        )
        if managed_by is not None:
            prior_specialist = managed_by


def build_bundle(n_patients: int = DEFAULT_PATIENTS, seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Build the full synthetic FHIR R4 collection bundle (deterministic per seed)."""
    state = _State(rng=random.Random(seed))
    _make_organizations(state)
    _make_practitioners(state)
    preferred = _preferred_specialists(state.rng)
    specialists = _specialists_by_specialty()
    for i in range(1, n_patients + 1):
        _make_patient(state, i, preferred, specialists)
    return {
        "resourceType": "Bundle",
        "id": "synthetic-patient-journeys",
        "type": "collection",
        "timestamp": "2026-01-01T00:00:00Z",
        "entry": [
            {
                "fullUrl": f"{FULL_URL_BASE}/{res['resourceType']}/{res['id']}",
                "resource": res,
            }
            for res in state.resources
        ],
    }


def write_bundle(bundle: dict[str, Any], out_path: Path) -> None:
    """Write the bundle as compact JSON (the file is large; keep it lean)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(bundle, fh, separators=(",", ":"), ensure_ascii=False)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate a synthetic FHIR R4 bundle.")
    parser.add_argument("--patients", type=int, default=DEFAULT_PATIENTS,
                        help="number of synthetic patients (default: %(default)s)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help="random seed (default: %(default)s)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT,
                        help="output bundle path (default: %(default)s)")
    args = parser.parse_args(argv)

    bundle = build_bundle(n_patients=args.patients, seed=args.seed)
    write_bundle(bundle, args.out)
    counts: dict[str, int] = {}
    for entry in bundle["entry"]:
        rt = entry["resource"]["resourceType"]
        counts[rt] = counts.get(rt, 0) + 1
    total = sum(counts.values())
    print(f"Wrote {total} resources to {args.out}")
    for rt in sorted(counts):
        print(f"  {rt:<20} {counts[rt]}")


if __name__ == "__main__":
    main()
