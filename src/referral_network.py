"""HCP/HCO referral-network analysis with networkx.

Builds a directed graph from derived referral events: practitioner nodes
(colored by specialty) plus organization nodes, edges weighted by referral
volume. Computes weighted degree and betweenness centrality, identifies top
referral hubs, and detects communities (greedy modularity).

Writes:
- ``outputs/referral_network.html``  (interactive pyvis view)
- ``assets/referral_network.png``    (static matplotlib view)
- ``outputs/network_metrics.csv``    (per-node metrics)

Usage
-----
    python -m src.referral_network --data data/fhir_bundle.json
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
from matplotlib.lines import Line2D

from src.parse_fhir import DEFAULT_DATA, FhirFrames, load_frames

DEFAULT_HTML_OUT = Path("outputs") / "referral_network.html"
DEFAULT_PNG_OUT = Path("assets") / "referral_network.png"
DEFAULT_METRICS_OUT = Path("outputs") / "network_metrics.csv"

# Categorical slots in fixed order (validated palette); orgs use muted ink.
SPECIALTY_COLORS: dict[str, str] = {
    "Primary Care": "#2a78d6",   # blue
    "Cardiology": "#1baf7a",     # aqua
    "Endocrinology": "#eda100",  # yellow
    "Oncology": "#008300",       # green
}
ORG_COLOR = "#898781"
_SURFACE = "#fcfcfb"
_INK_PRIMARY = "#0b0b0b"
_INK_MUTED = "#52514e"


def build_graph(frames: FhirFrames) -> nx.DiGraph:
    """Directed referral graph: practitioner->practitioner and org->org edges.

    Edge attribute ``weight`` is the referral volume; ``distance`` (1/weight)
    is the shortest-path cost used for betweenness centrality.
    """
    graph = nx.DiGraph()
    prac = frames.practitioners.set_index("practitioner_id")
    org = frames.organizations.set_index("org_id")

    prac_edges = (
        frames.referrals.groupby(["from_practitioner", "to_practitioner"])
        .size().reset_index(name="weight")
    )
    org_referrals = frames.referrals.dropna(subset=["from_org", "to_org"])
    org_referrals = org_referrals[org_referrals["from_org"] != org_referrals["to_org"]]
    org_edges = (
        org_referrals.groupby(["from_org", "to_org"]).size().reset_index(name="weight")
    )

    for node_id in sorted(set(prac_edges["from_practitioner"]) | set(prac_edges["to_practitioner"])):
        info = prac.loc[node_id]
        graph.add_node(
            node_id, kind="practitioner", label=str(info["name"]),
            specialty=str(info["specialty"]),
        )
    for node_id in sorted(set(org_edges["from_org"]) | set(org_edges["to_org"])):
        info = org.loc[node_id]
        graph.add_node(node_id, kind="organization", label=str(info["name"]), specialty="HCO")

    for _, row in prac_edges.iterrows():
        graph.add_edge(
            row["from_practitioner"], row["to_practitioner"],
            weight=int(row["weight"]), distance=1.0 / int(row["weight"]),
        )
    for _, row in org_edges.iterrows():
        graph.add_edge(
            row["from_org"], row["to_org"],
            weight=int(row["weight"]), distance=1.0 / int(row["weight"]),
        )
    return graph


def detect_communities(graph: nx.DiGraph) -> dict[str, int]:
    """Greedy-modularity communities on the undirected weighted projection."""
    undirected = graph.to_undirected()
    communities = nx.community.greedy_modularity_communities(undirected, weight="weight")
    membership: dict[str, int] = {}
    for idx, community in enumerate(communities):
        for node in community:
            membership[node] = idx
    return membership


def compute_metrics(graph: nx.DiGraph) -> pd.DataFrame:
    """Per-node metrics: weighted in/out referrals, centralities, community."""
    betweenness = nx.betweenness_centrality(graph, weight="distance", normalized=True)
    degree_centrality = nx.degree_centrality(graph)
    communities = detect_communities(graph)
    rows = []
    for node, attrs in graph.nodes(data=True):
        rows.append(
            {
                "node_id": node,
                "label": attrs["label"],
                "kind": attrs["kind"],
                "specialty": attrs["specialty"],
                "referrals_in": int(graph.in_degree(node, weight="weight")),
                "referrals_out": int(graph.out_degree(node, weight="weight")),
                "degree_centrality": round(degree_centrality[node], 4),
                "betweenness": round(betweenness[node], 4),
                "community": communities.get(node, -1),
            }
        )
    return (
        pd.DataFrame(rows)
        .sort_values(
            ["referrals_in", "betweenness", "node_id"],
            ascending=[False, False, True],
        )
        .reset_index(drop=True)
    )


def top_hubs(metrics: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """Top practitioner referral hubs by inbound referral volume."""
    practitioners = metrics[metrics["kind"] == "practitioner"]
    return practitioners.sort_values(
        ["referrals_in", "betweenness", "node_id"],
        ascending=[False, False, True],
    ).head(n)


def plot_static(graph: nx.DiGraph, out_path: Path) -> None:
    """Static matplotlib rendering: specialty-colored nodes, volume-scaled edges."""
    prac_nodes = [n for n, a in graph.nodes(data=True) if a["kind"] == "practitioner"]
    org_nodes = [n for n, a in graph.nodes(data=True) if a["kind"] == "organization"]
    pos = nx.spring_layout(graph, seed=42, k=1.1, weight="weight")

    fig, ax = plt.subplots(figsize=(12.0, 8.5), dpi=105)
    fig.patch.set_facecolor(_SURFACE)
    ax.set_facecolor(_SURFACE)

    weights = [d["weight"] for _u, _v, d in graph.edges(data=True)]
    max_weight = max(weights) if weights else 1
    nx.draw_networkx_edges(
        graph, pos, ax=ax, arrows=True, arrowstyle="-|>", arrowsize=9,
        width=[0.6 + 3.4 * w / max_weight for w in weights],
        edge_color="#c3c2b7", alpha=0.75, connectionstyle="arc3,rad=0.08",
    )
    in_volume = {n: graph.in_degree(n, weight="weight") for n in graph.nodes}
    max_in = max(in_volume.values()) or 1
    nx.draw_networkx_nodes(
        graph, pos, nodelist=prac_nodes, ax=ax,
        node_color=[SPECIALTY_COLORS[graph.nodes[n]["specialty"]] for n in prac_nodes],
        node_size=[160 + 900 * in_volume[n] / max_in for n in prac_nodes],
        edgecolors=_SURFACE, linewidths=1.5,
    )
    nx.draw_networkx_nodes(
        graph, pos, nodelist=org_nodes, ax=ax, node_shape="s",
        node_color=ORG_COLOR,
        node_size=[140 + 700 * in_volume[n] / max_in for n in org_nodes],
        edgecolors=_SURFACE, linewidths=1.5,
    )
    # Direct-label the highest-volume hubs only (selective labeling).
    top_receivers = sorted(graph.nodes, key=lambda n: -in_volume[n])[:8]
    nx.draw_networkx_labels(
        graph, pos, ax=ax, font_size=7.5, font_color=_INK_PRIMARY,
        labels={n: graph.nodes[n]["label"] for n in top_receivers},
    )
    handles = [
        Line2D([0], [0], marker="o", linestyle="", markersize=9,
               markerfacecolor=color, markeredgecolor=_SURFACE, label=specialty)
        for specialty, color in SPECIALTY_COLORS.items()
    ]
    handles.append(
        Line2D([0], [0], marker="s", linestyle="", markersize=9,
               markerfacecolor=ORG_COLOR, markeredgecolor=_SURFACE, label="Organization (HCO)")
    )
    ax.legend(handles=handles, loc="lower left", frameon=False, fontsize=8.5,
              labelcolor=_INK_PRIMARY)
    ax.set_title(
        "HCP/HCO referral network - node size scales with inbound referral volume",
        fontsize=12, color=_INK_PRIMARY, loc="left", pad=12,
    )
    ax.axis("off")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor=_SURFACE, bbox_inches="tight")
    plt.close(fig)


def export_interactive(graph: nx.DiGraph, metrics: pd.DataFrame, out_path: Path) -> None:
    """Interactive pyvis rendering with hover tooltips per node/edge."""
    from pyvis.network import Network  # imported lazily; pulls in ipython

    net = Network(height="750px", width="100%", directed=True,
                  bgcolor="#fcfcfb", font_color="#0b0b0b", cdn_resources="in_line")
    by_node = metrics.set_index("node_id")
    in_volume = {n: graph.in_degree(n, weight="weight") for n in graph.nodes}
    max_in = max(in_volume.values()) or 1
    for node, attrs in graph.nodes(data=True):
        row = by_node.loc[node]
        color = ORG_COLOR if attrs["kind"] == "organization" else SPECIALTY_COLORS[
            attrs["specialty"]
        ]
        net.add_node(
            node,
            label=attrs["label"],
            color=color,
            shape="square" if attrs["kind"] == "organization" else "dot",
            size=12 + 28 * in_volume[node] / max_in,
            title=(
                f"{attrs['label']} ({attrs['specialty']})\n"
                f"referrals in: {row['referrals_in']}, out: {row['referrals_out']}\n"
                f"betweenness: {row['betweenness']}, community: {row['community']}"
            ),
        )
    for source, target, data in graph.edges(data=True):
        net.add_edge(source, target, value=data["weight"],
                     title=f"{data['weight']} referrals")
    net.barnes_hut(gravity=-12000, central_gravity=0.25, spring_length=160)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    html = net.generate_html(notebook=False)
    out_path.write_text(html, encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Analyze the HCP/HCO referral network.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA,
                        help="bundle path (default: %(default)s)")
    parser.add_argument("--html", type=Path, default=DEFAULT_HTML_OUT,
                        help="interactive HTML path (default: %(default)s)")
    parser.add_argument("--png", type=Path, default=DEFAULT_PNG_OUT,
                        help="static PNG path (default: %(default)s)")
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS_OUT,
                        help="metrics CSV path (default: %(default)s)")
    args = parser.parse_args(argv)

    frames = load_frames(args.data)
    graph = build_graph(frames)
    metrics = compute_metrics(graph)
    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(args.metrics, index=False)
    plot_static(graph, args.png)
    export_interactive(graph, metrics, args.html)

    n_communities = metrics.loc[metrics["community"] >= 0, "community"].nunique()
    print(f"Graph: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges, "
          f"{int(frames.referrals.shape[0])} referral events, {n_communities} communities")
    print(f"Wrote {args.metrics}, {args.png}, {args.html}\n")
    print("Top 5 referral hubs (inbound volume):")
    for _, row in top_hubs(metrics).iterrows():
        print(
            f"  {row['label']:<24} {row['specialty']:<14} in={row['referrals_in']}"
            f"  betweenness={row['betweenness']}"
        )


if __name__ == "__main__":
    main()
