"""Shared fixtures: one small deterministic bundle reused across tests."""

from __future__ import annotations

import pytest

from src.generate_fhir import build_bundle
from src.parse_fhir import FhirFrames, bundle_to_frames

N_TEST_PATIENTS = 60
TEST_SEED = 42


@pytest.fixture(scope="session")
def small_bundle() -> dict:
    """A 60-patient bundle, generated once per test session."""
    return build_bundle(n_patients=N_TEST_PATIENTS, seed=TEST_SEED)


@pytest.fixture(scope="session")
def small_frames(small_bundle: dict) -> FhirFrames:
    return bundle_to_frames(small_bundle)
