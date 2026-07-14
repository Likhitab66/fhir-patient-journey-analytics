"""FHIR R4 patient-journey analytics on synthetic data.

Modules
-------
- ``generate_fhir``      -- synthetic FHIR R4 bundle generator
- ``parse_fhir``         -- bundle -> tidy pandas DataFrames (shared data layer)
- ``treatment_patterns`` -- medication frequency / sequence / co-prescription mining
- ``recommend``          -- cohort-similarity therapeutic recommendation prototype
- ``referral_network``   -- HCP/HCO referral network analysis with networkx
"""

__all__ = [
    "generate_fhir",
    "parse_fhir",
    "treatment_patterns",
    "recommend",
    "referral_network",
]
