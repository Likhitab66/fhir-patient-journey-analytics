# FHIR Patient Journey Analytics

Treatment-pattern mining, a therapeutic-recommendation prototype, and HCP/HCO referral-network analysis over synthetic FHIR R4 bundles.

![Python 3.11](https://img.shields.io/badge/python-3.11-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![FHIR R4](https://img.shields.io/badge/FHIR-R4-red)
![Tests](https://img.shields.io/badge/tests-pytest-yellowgreen)

> **Medical disclaimer** — everything in this repository runs on **synthetic data** and is a
> **decision-support prototype**. It is *not* medical advice, it has not been clinically
> validated, and it must never be used for real prescribing or referral decisions.

## Overview

Real-world patient-journey analytics starts from messy interoperability data. This project
builds the whole path on a self-contained scale:

1. **Generate** a deterministic synthetic FHIR R4 bundle: 500 patients, 10 conditions across
   cardiology / oncology / endocrinology, condition-appropriate medication lines
   (first-line → second-line → third-line), comorbidity correlations, and PCP → specialist
   referral chains encoded the FHIR way (`Encounter.participant` ATND/REF +
   `Encounter.serviceProvider`).
2. **Parse** the bundle into tidy pandas DataFrames with validation of required FHIR fields
   and full reference-integrity checking.
3. **Analyze** three angles: treatment patterns (frequencies, sequences, market-basket
   co-prescriptions), cohort-similarity therapy recommendations with per-suggestion evidence,
   and the practitioner/organization referral network (centrality, hubs, communities).

Everything is seeded (`seed=42`), so every number below is reproducible; figures regenerate with identical content.

## Architecture

```mermaid
flowchart LR
    A["src/generate_fhir.py<br/>synthetic FHIR R4 generator"] --> B[("data/fhir_bundle.json<br/>8,478 resources")]
    B --> C["src/parse_fhir.py<br/>validation + tidy DataFrames"]
    C --> D["src/treatment_patterns.py<br/>frequency / sequences / market basket"]
    C --> E["src/recommend.py<br/>cohort-similarity recommender"]
    C --> F["src/referral_network.py<br/>networkx graph analysis"]
    D --> G["outputs/patterns.json<br/>assets/treatment_patterns.png"]
    E --> H["outputs/recommendations_example.json"]
    F --> I["outputs/referral_network.html<br/>outputs/network_metrics.csv<br/>assets/referral_network.png"]
```

## FHIR resource coverage

| Resource | Count in bundle | Key fields used |
|---|---:|---|
| `Patient` | 500 | `name`, `gender`, `birthDate`, `address`, `generalPractitioner` |
| `Encounter` | 4,279 | `class`, `type`, `participant` (ATND/REF), `period`, `serviceProvider`, `reasonCode` |
| `Condition` | 907 | `code` (SNOMED-style), `clinicalStatus`, `verificationStatus`, `onsetDateTime`, `encounter` |
| `MedicationRequest` | 1,866 | `medicationCodeableConcept` (RxNorm-style), `authoredOn`, `requester`, `reasonReference` |
| `Procedure` | 887 | `code`, `performedDateTime`, `performer` |
| `Practitioner` | 28 | `name`, `qualification` (specialty), primary-organization extension |
| `Organization` | 11 | `name`, `type`, `address` |

All codings are fictional-but-plausible SNOMED / RxNorm style codes on synthetic people.

## Quickstart

```bash
git clone https://github.com/Likhitab66/fhir-patient-journey-analytics.git
cd fhir-patient-journey-analytics
python -m venv .venv
```

Activate the virtual environment:

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

```bash
# Windows Git Bash
source .venv/Scripts/activate
# macOS/Linux
source .venv/bin/activate
```

Then install and run the full pipeline:

```bash
python -m pip install -r requirements.txt
python -m src.generate_fhir --patients 500 --seed 42   # regenerates data/fhir_bundle.json
python -m src.parse_fhir                               # validation + row counts
python -m src.treatment_patterns                       # outputs/patterns.json + heatmap
python -m src.recommend --patient-id pat-0005 --top 5  # outputs/recommendations_example.json
python -m src.referral_network                         # metrics CSV + PNG + interactive HTML
python -m pytest                                       # 27 tests, ~2 s
```

The generated bundle is committed under `data/`, so the analysis modules work immediately
even if you skip the generation step. Runtime artifacts land in `outputs/` (gitignored) —
including `outputs/referral_network.html`, an interactive pyvis view you can open in any
browser after running `python -m src.referral_network`.

## Usage

### `src.generate_fhir` — synthetic bundle generator

```bash
python -m src.generate_fhir --patients 500 --seed 42 --out data/fhir_bundle.json
```

Deterministic per seed. Models comorbidity correlations (e.g. obesity boosts T2DM risk,
atrial fibrillation boosts heart failure), sex/age prevalence effects, first-line combination
starts (e.g. platinum doublets, DOAC + beta-blocker), therapy escalation at follow-ups, and
referral chains including specialist → specialist referrals.

### `src.parse_fhir` — shared data layer

```bash
python -m src.parse_fhir --data data/fhir_bundle.json
```

Validates the bundle (required fields per resource type + every `Type/id` reference must
resolve) and produces DataFrames: `patients`, `encounters`, `conditions`, `medications`,
`procedures`, `practitioners`, `organizations`, and derived `referrals`.

### `src.treatment_patterns` — pattern mining

```bash
python -m src.treatment_patterns [--data ...] [--out outputs/patterns.json] [--heatmap assets/treatment_patterns.png]
```

Per-condition medication frequency, medication sequences (same-day co-starts excluded, so a
transition is a genuine line-of-therapy step), co-prescription pairs via a dependency-free
market-basket pass (support + lift), and time-between-encounter statistics.

### `src.recommend` — therapeutic recommendation prototype

```bash
python -m src.recommend --patient-id pat-0005 --top 5
python -m src.recommend --age 63 --sex female \
    --conditions "Type 2 diabetes mellitus,Essential hypertension" \
    --meds "Metformin 500 MG oral tablet"
```

Scores candidates by prescription frequency in a similarity-weighted cohort (condition
Jaccard 70% + age band 15% + sex 15%), explains the cohort evidence behind each suggestion,
and **never suggests anything the patient already takes** — matched at the ingredient level,
so dose variants are excluded too, and the ranked list keeps only the strongest variant per
ingredient. Both CLI forms write to `outputs/recommendations_example.json` by default; pass
`--out` if you want to keep more than one run.

### `src.referral_network` — HCP/HCO network analysis

```bash
python -m src.referral_network [--data ...] [--html ...] [--png ...] [--metrics ...]
```

Directed graph of practitioner → practitioner and organization → organization referral
volume; weighted degree and betweenness centrality, top hub identification, and greedy
modularity communities.

## Results (actual run: 500 patients, seed 42)

### Cohort shape

- 8,478 resources; 907 condition diagnoses; 1,866 medication requests; 481 referral events.
- Time between encounters: median **65 days** (mean 90.1, IQR 26–113, n=3,779 intervals);
  T2DM follow-ups run at a median of 102 days, breast-cancer visits at 89 days.

### Treatment patterns

![Condition x medication frequency heatmap](assets/treatment_patterns.png)

Top co-prescription pairs by lift (per-patient baskets, pair count ≥ 5):

| Medication A | Medication B | Patients | Support | Lift |
|---|---|---:|---:|---:|
| Carboplatin 150 MG | Pemetrexed 500 MG | 18 | 0.044 | **22.78** |
| Carboplatin 150 MG | Pembrolizumab 100 MG | 12 | 0.029 | **22.78** |
| Pembrolizumab 100 MG | Pemetrexed 500 MG | 12 | 0.029 | **22.78** |
| Apixaban 5 MG | Metoprolol succinate 50 MG | 30 | 0.073 | **13.67** |
| Apixaban 5 MG | Diltiazem 120 MG ER | 12 | 0.029 | **13.67** |

The chemotherapy doublet and the DOAC + rate-control pairing surface exactly as designed
into the generator — a useful end-to-end sanity check of the mining code.

Most common line-of-therapy transitions (patients stepping from one drug to a later one):

- Hyperlipidemia: Atorvastatin 20 MG → Ezetimibe 10 MG (58 patients)
- Type 2 diabetes: Metformin 500 MG → Semaglutide 0.5 MG (41) / → Empagliflozin 10 MG (37)
- Hypothyroidism: Levothyroxine 50 MCG → Levothyroxine 100 MCG (40, dose titration)
- Hypertension: Lisinopril 10 MG → Losartan 50 MG (31)
- Heart failure: Carvedilol 12.5 MG → Sacubitril/Valsartan (17)

### Recommendation example (`pat-0005`, male 50–64: hypertension + T2DM + hyperlipidemia)

| # | Suggestion | Score | Cohort evidence |
|---|---|---:|---|
| 1 | Atorvastatin 20 MG | 0.578 | 43 of 75 similar patients (57%) |
| 2 | Amlodipine 5 MG | 0.403 | 30 of 75 (40%) |
| 3 | Losartan 50 MG | 0.346 | 26 of 75 (35%) |
| 4 | Aspirin 81 MG | 0.211 | 16 of 75 (21%) |
| 5 | Evolocumab 140 MG | 0.149 | 11 of 75 (15%) |

Full run with per-suggestion explanations: `outputs/recommendations_example.json`.

### Referral network

![Referral network](assets/referral_network.png)

39 nodes, 211 weighted edges, 481 referral events, 3 communities (greedy modularity).
Top referral hubs by inbound volume:

| Hub | Specialty | Referrals in | Betweenness |
|---|---|---:|---:|
| Dr. Beatriz Ferreira | Endocrinology | 77 | 0.0462 |
| Dr. Mariana Vasquez | Cardiology | 63 | 0.0127 |
| Dr. Nils Bergstrom | Oncology | 58 | 0.0078 |
| Dr. Rory Callahan | Cardiology | 42 | 0.0174 |
| Dr. Tomas Novak | Cardiology | 36 | 0.0173 |

Busiest receiving organization: Summit Heart and Vascular Institute (125 inbound referrals).
Dr. Ferreira also tops betweenness because specialists sometimes originate cross-specialty
referrals (e.g. an endocrinologist sending a diabetic patient with new CAD to cardiology),
placing her on many PCP → specialist → specialist paths. Full table:
`outputs/network_metrics.csv`; interactive view: `outputs/referral_network.html`.

## FHIR notes

Referral chains are encoded on the specialist encounter itself: the attending specialist is
an `ATND` participant, the referring physician a `REF` participant, and `serviceProvider`
points at the receiving organization — so the network module needs nothing outside standard
Encounter semantics. A sample generated resource:

```json
{
  "resourceType": "MedicationRequest",
  "id": "med-00001",
  "status": "active",
  "intent": "order",
  "medicationCodeableConcept": {
    "coding": [{
      "system": "http://www.nlm.nih.gov/research/umls/rxnorm",
      "code": "860975",
      "display": "Metformin 500 MG oral tablet"
    }],
    "text": "Metformin 500 MG oral tablet"
  },
  "subject": { "reference": "Patient/pat-0002" },
  "encounter": { "reference": "Encounter/enc-00004" },
  "authoredOn": "2024-11-04T09:00:00Z",
  "requester": { "reference": "Practitioner/prac-22" },
  "reasonReference": [{ "reference": "Condition/cond-00001" }],
  "dosageInstruction": [{ "text": "Take as directed by prescriber" }]
}
```

`reasonReference` ties each prescription to the condition it treats, which is what lets the
pattern miner compute per-condition frequencies without guessing.

## Project structure

```
fhir-patient-journey-analytics/
├── assets/
│   ├── referral_network.png
│   └── treatment_patterns.png
├── data/
│   └── fhir_bundle.json          # committed synthetic bundle (8,478 resources)
├── outputs/                      # runtime artifacts (gitignored)
├── src/
│   ├── __init__.py
│   ├── generate_fhir.py          # synthetic FHIR R4 generator
│   ├── parse_fhir.py             # validation + tidy DataFrames
│   ├── treatment_patterns.py     # frequency / sequences / market basket
│   ├── recommend.py              # cohort-similarity recommender
│   └── referral_network.py       # networkx referral-graph analysis
├── tests/
│   ├── conftest.py
│   ├── test_generate_fhir.py
│   ├── test_parse_fhir.py
│   ├── test_treatment_patterns.py
│   ├── test_recommend.py
│   └── test_referral_network.py
├── LICENSE
├── pytest.ini
├── README.md
└── requirements.txt
```

## Testing

```bash
python -m pytest
```

27 tests cover: FHIR shape + reference integrity + determinism of the generator, parser
round-trip counts and validation failure modes, pattern mining against a hand-built fixture
with known support/lift/sequence answers, the recommender's ranking and
never-recommend-current-medication invariant, and network centrality on a fixture graph
with a known winner.

## License

MIT — see [LICENSE](LICENSE).

---

Built by **Likhita Burada** · synthetic data only · not medical advice
