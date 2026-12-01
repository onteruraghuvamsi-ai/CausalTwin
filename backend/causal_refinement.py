
import json
from collections import Counter

import pandas as pd
import networkx as nx
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from causal_discovery import (
    DATA_DIR,
    ARTIFACT_DIR,
    VARIABLES,
    load_data,
    discover_causal_relationships,
    extract_edges
)

WINDOW_COUNT = 4
MIN_STABILITY = 0.75

EXTERNAL_INPUTS = {
    "request_rate",
    "cpu_capacity",
    "db_capacity",
    "network_latency"
}


def edge_key(edge):

    return (
        edge["source"],
        edge["target"],
        edge["lag"]
    )


def edge_sign(edge):

    return 1 if edge["strength"] > 0 else -1


def calculate_stability(df):

    occurrence = Counter()
    signed_occurrence = Counter()

    window_size = len(df) // WINDOW_COUNT

    print("\nTEMPORAL STABILITY ANALYSIS")
    print("=" * 60)

    for index in range(WINDOW_COUNT):

        start = index * window_size

        end = (
            len(df)
            if index == WINDOW_COUNT - 1
            else (index + 1) * window_size
        )

        window = df.iloc[start:end].copy()

        print(
            f"\nWindow {index + 1}/{WINDOW_COUNT}: "
            f"{len(window)} observations",
            flush=True
        )

        results = discover_causal_relationships(window)

        edges = extract_edges(results, window)

        for edge in edges:

            key = edge_key(edge)

            occurrence[key] += 1

            signed_occurrence[
                (key, edge_sign(edge))
            ] += 1

        print(f"Discovered edges: {len(edges)}")

    return occurrence, signed_occurrence


def domain_constraint(source, target):

    if source == target:
        return True

    # External inputs are treated as externally controlled
    # or externally generated in this operational model.
    if target in EXTERNAL_INPUTS:
        return False

    # Alert score is assumed to be monitoring-only.
    if source == "alert_score":
        return False

    # Failure can affect monitoring outputs.
    # Automated recovery feedback is outside this scope.
    if source == "service_failure":
        return target == "alert_score"

    return True


def refine_edges(
    raw_edges,
    occurrence,
    signed_occurrence
):

    stable_edges = []
    refined_edges = []
    audit = []

    for original_edge in raw_edges:

        edge = original_edge.copy()

        key = edge_key(edge)

        stability = occurrence[key] / WINDOW_COUNT

        same_sign_support = (
            signed_occurrence[
                (key, edge_sign(edge))
            ] / WINDOW_COUNT
        )

        allowed = domain_constraint(
            edge["source"],
            edge["target"]
        )

        edge["stability"] = stability

        edge["same_sign_support"] = same_sign_support

        edge["domain_allowed"] = allowed

        stable = (
            stability >= MIN_STABILITY
            and same_sign_support >= MIN_STABILITY
        )

        if stable:
            stable_edges.append(edge)

        if not stable:

            edge["status"] = "rejected"

            edge["reason"] = "Insufficient temporal stability"

        elif not allowed:

            edge["status"] = "rejected"

            edge["reason"] = "Operational domain constraint"

        else:

            edge["status"] = "retained"

            edge["reason"] = "Stable and domain-consistent"

            refined_edges.append(edge)

        audit.append(edge)

    return stable_edges, refined_edges, audit


def evaluate(edges, reference):

    predicted = {
        edge_key(edge)
        for edge in edges
        if edge["source"] != edge["target"]
    }

    tp = len(predicted & reference)
    fp = len(predicted - reference)
    fn = len(reference - predicted)

    precision = tp / (tp + fp) if tp + fp else 0.0

    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    return {
        "cross_variable_edges": len(predicted),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "structural_hamming_distance": fp + fn,
        "missing_edges": sorted(reference - predicted),
        "extra_edges": sorted(predicted - reference)
    }


def visualize_refined_graph(edges):

    graph = nx.DiGraph()

    graph.add_nodes_from(VARIABLES)

    sorted_edges = sorted(
        edges,
        key=lambda e: abs(e["strength"]),
        reverse=True
    )

    for edge in sorted_edges:

        source = edge["source"]
        target = edge["target"]

        if source == target:
            continue

        if graph.has_edge(source, target):
            continue

        graph.add_edge(
            source,
            target,
            strength=edge["strength"],
            stability=edge["stability"]
        )

    positions = {
        "request_rate": (0, 3),
        "cpu_capacity": (0, 2),
        "db_capacity": (0, 1),
        "network_latency": (0, 0),

        "cpu_usage": (2, 3),
        "memory_usage": (2, 1.5),
        "db_utilization": (2, 0),

        "response_time": (4, 2.5),
        "timeout_rate": (4, 0.5),

        "service_failure": (6, 1.5),

        "alert_score": (8, 1.5)
    }

    labels = {
        node: node.replace("_", "\n").title()
        for node in VARIABLES
    }

    colors = []

    for node in graph.nodes():

        if node in EXTERNAL_INPUTS:
            colors.append("#0d9488")

        elif node == "service_failure":
            colors.append("#dc2626")

        elif node == "alert_score":
            colors.append("#64748b")

        else:
            colors.append("#2563eb")

    plt.figure(figsize=(19, 10))

    nx.draw_networkx_nodes(
        graph,
        positions,
        node_size=4300,
        node_color=colors
    )

    nx.draw_networkx_labels(
        graph,
        positions,
        labels=labels,
        font_color="white",
        font_size=10,
        font_weight="bold"
    )

    edge_colors = [
        "#16a34a" if data["strength"] > 0
        else "#dc2626"
        for _, _, data in graph.edges(data=True)
    ]

    widths = [
        0.8 + 3.5 * abs(data["strength"])
        for _, _, data in graph.edges(data=True)
    ]

    nx.draw_networkx_edges(
        graph,
        positions,
        edge_color=edge_colors,
        width=widths,
        arrows=True,
        arrowsize=23,
        node_size=4300,
        connectionstyle="arc3,rad=0.08",
        alpha=0.8
    )

    plt.title(
        "CausalTwin - Refined Operational Causal Graph",
        fontsize=22,
        fontweight="bold",
        pad=30
    )

    plt.figtext(
        0.5,
        0.05,
        "Green: positive association | "
        "Red: negative association | "
        "Stable temporal links with domain constraints",
        ha="center",
        fontsize=12
    )

    plt.axis("off")
    plt.margins(0.15)
    plt.tight_layout()

    plt.savefig(
        ARTIFACT_DIR / "refined_causal_graph.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()


def main():

    print("=" * 60)
    print("CAUSALTWIN - CAUSAL GRAPH REFINEMENT")
    print("=" * 60)

    df = load_data()

    with open(
        ARTIFACT_DIR / "causal_graph.json"
    ) as file:

        raw_graph = json.load(file)

    raw_edges = raw_graph["edges"]

    occurrence, signed_occurrence = (
        calculate_stability(df)
    )

    stable_edges, refined_edges, audit = refine_edges(
        raw_edges,
        occurrence,
        signed_occurrence
    )

    payload = {
        **raw_graph,
        "refinement_method": (
            "Temporal stability and domain constraints"
        ),
        "window_count": WINDOW_COUNT,
        "minimum_stability": MIN_STABILITY,
        "raw_edge_count": len(raw_edges),
        "stable_edge_count": len(stable_edges),
        "refined_edge_count": len(refined_edges),
        "domain_constraints": {
            "external_inputs": sorted(EXTERNAL_INPUTS),
            "alert_score_is_monitoring_only": True,
            "automated_recovery_feedback": False
        },
        "edges": refined_edges
    }

    with open(
        ARTIFACT_DIR / "refined_causal_graph.json", "w"
    ) as file:

        json.dump(payload, file, indent=4)

    pd.DataFrame(audit).to_csv(
        ARTIFACT_DIR / "edge_stability_audit.csv",
        index=False
    )

    pd.DataFrame(refined_edges).to_csv(
        ARTIFACT_DIR / "refined_causal_edges.csv",
        index=False
    )

    # Reference graph is used only for evaluation,
    # after graph refinement has been completed.

    with open(
        DATA_DIR / "ground_truth.json"
    ) as file:

        reference = {
            tuple(edge)
            for edge in json.load(file)
        }

    metrics = {
        "raw_pcmci": evaluate(raw_edges, reference),
        "stability_only": evaluate(
            stable_edges, reference
        ),
        "refined_operational": evaluate(
            refined_edges, reference
        )
    }

    with open(
        ARTIFACT_DIR / "refinement_metrics.json", "w"
    ) as file:

        json.dump(metrics, file, indent=4)

    print("\nGRAPH PERFORMANCE COMPARISON")
    print("=" * 60)

    comparison = pd.DataFrame(metrics).T

    print(
        comparison[
            [
                "cross_variable_edges",
                "true_positives",
                "false_positives",
                "false_negatives",
                "precision",
                "recall",
                "f1_score"
            ]
        ].to_string()
    )

    print("\nRETAINED CROSS-VARIABLE RELATIONSHIPS")
    print("-" * 60)

    for edge in refined_edges:

        if edge["source"] == edge["target"]:
            continue

        print(
            f"{edge['source']:18s} --> "
            f"{edge['target']:18s} | "
            f"Lag={edge['lag']} | "
            f"Stability={edge['stability']:.0%}"
        )

    visualize_refined_graph(refined_edges)

    print("\n" + "=" * 60)
    print("CAUSAL GRAPH REFINEMENT COMPLETED")
    print("=" * 60)

    print(f"Raw temporal edges     : {len(raw_edges)}")
    print(f"Stable temporal edges  : {len(stable_edges)}")
    print(f"Refined temporal edges : {len(refined_edges)}")

    print(f"\nArtifacts saved in: {ARTIFACT_DIR}")


if __name__ == "__main__":
    main()
