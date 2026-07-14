"""Referral-network tests on a fixture graph with a known centrality winner."""

from __future__ import annotations

import pandas as pd
import pytest

from src.parse_fhir import FhirFrames
from src.referral_network import build_graph, compute_metrics, top_hubs


@pytest.fixture()
def chain_frames() -> FhirFrames:
    """pcp-a -> spec-b (3 referrals), spec-b -> spec-c (2 referrals).

    spec-b is the known winner: highest inbound volume AND the only
    practitioner on a shortest path between two others (betweenness > 0).
    """
    referrals = pd.DataFrame(
        {
            "from_practitioner": ["pcp-a", "pcp-a", "pcp-a", "spec-b", "spec-b"],
            "to_practitioner": ["spec-b", "spec-b", "spec-b", "spec-c", "spec-c"],
            "from_org": ["org-a", "org-a", "org-a", "org-b", "org-b"],
            "to_org": ["org-b", "org-b", "org-b", "org-c", "org-c"],
        }
    )
    practitioners = pd.DataFrame(
        {
            "practitioner_id": ["pcp-a", "spec-b", "spec-c"],
            "name": ["Dr. A", "Dr. B", "Dr. C"],
            "specialty": ["Primary Care", "Cardiology", "Oncology"],
            "org_id": ["org-a", "org-b", "org-c"],
        }
    )
    organizations = pd.DataFrame(
        {
            "org_id": ["org-a", "org-b", "org-c"],
            "name": ["Org A", "Org B", "Org C"],
            "type": ["Healthcare Provider"] * 3,
            "city": ["X", "Y", "Z"],
        }
    )
    empty = pd.DataFrame()
    return FhirFrames(
        patients=empty, encounters=empty, conditions=empty, medications=empty,
        procedures=empty, practitioners=practitioners, organizations=organizations,
        referrals=referrals,
    )


def test_graph_structure(chain_frames: FhirFrames) -> None:
    graph = build_graph(chain_frames)
    assert graph.number_of_nodes() == 6  # 3 practitioners + 3 organizations
    assert graph["pcp-a"]["spec-b"]["weight"] == 3
    assert graph["spec-b"]["spec-c"]["weight"] == 2
    assert graph["org-a"]["org-b"]["weight"] == 3
    assert graph.nodes["spec-b"]["specialty"] == "Cardiology"
    assert graph.nodes["org-b"]["kind"] == "organization"


def test_known_centrality_winner(chain_frames: FhirFrames) -> None:
    graph = build_graph(chain_frames)
    metrics = compute_metrics(graph)
    by_node = metrics.set_index("node_id")

    # spec-b receives the most referrals and is the only practitioner
    # bridging pcp-a -> spec-c, so it wins both degree and betweenness.
    practitioners = metrics[metrics["kind"] == "practitioner"]
    assert practitioners.sort_values("referrals_in", ascending=False).iloc[0][
        "node_id"
    ] == "spec-b"
    assert practitioners.sort_values("betweenness", ascending=False).iloc[0][
        "node_id"
    ] == "spec-b"
    assert by_node.loc["spec-b", "betweenness"] > 0
    assert by_node.loc["pcp-a", "betweenness"] == 0
    assert by_node.loc["spec-b", "referrals_in"] == 3
    assert by_node.loc["spec-b", "referrals_out"] == 2

    hubs = top_hubs(metrics, n=1)
    assert hubs.iloc[0]["node_id"] == "spec-b"


def test_metrics_cover_all_nodes(chain_frames: FhirFrames) -> None:
    graph = build_graph(chain_frames)
    metrics = compute_metrics(graph)
    assert set(metrics["node_id"]) == set(graph.nodes)
    assert metrics["community"].ge(0).all()


def test_generated_data_network(small_frames: FhirFrames) -> None:
    """End-to-end sanity on generated data: hubs exist and are specialists."""
    graph = build_graph(small_frames)
    assert graph.number_of_nodes() > 0
    metrics = compute_metrics(graph)
    hubs = top_hubs(metrics, n=3)
    assert (hubs["specialty"] != "Primary Care").all()
    assert (hubs["referrals_in"] > 0).all()
