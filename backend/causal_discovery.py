
from pathlib import Path
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from tigramite import data_processing as pp
from tigramite.pcmci import PCMCI
from tigramite.independence_tests.parcorr import ParCorr

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ARTIFACT_DIR = ROOT / "artifacts"

ARTIFACT_DIR.mkdir(exist_ok=True)

VARIABLES = [
    "request_rate",
    "cpu_capacity",
    "db_capacity",
    "cpu_usage",
    "memory_usage",
    "db_utilization",
    "network_latency",
    "response_time",
    "timeout_rate",
    "service_failure",
    "alert_score"
]

TAU_MAX = 2
ALPHA = 0.05


def load_data():

    df = pd.read_csv(
        DATA_DIR / "cloud_metrics.csv",
        parse_dates=["timestamp"]
    )

    df = df.sort_values("timestamp").reset_index(drop=True)

    # Use only the historical training period.
    df = df.iloc[:int(len(df) * 0.70)].copy()

    print("\nDATA OVERVIEW")
    print("-" * 60)
    print(f"Observations : {len(df)}")
    print(f"Variables    : {len(VARIABLES)}")
    print(f"Maximum lag  : {TAU_MAX} minutes")

    return df


def discover_causal_relationships(df):

    print("\nRUNNING PCMCI CAUSAL DISCOVERY")
    print("-" * 60, flush=True)

    dataframe = pp.DataFrame(
        df[VARIABLES].to_numpy(dtype=float),
        var_names=VARIABLES
    )

    independence_test = ParCorr(
        significance="analytic"
    )

    pcmci = PCMCI(
        dataframe=dataframe,
        cond_ind_test=independence_test,
        verbosity=0
    )

    results = pcmci.run_pcmci(
        tau_min=1,
        tau_max=TAU_MAX,
        pc_alpha=0.05,
        alpha_level=ALPHA,
        fdr_method="fdr_bh"
    )

    print("PCMCI completed successfully!")

    return results


def extract_edges(results, df):

    graph = results["graph"]
    p_matrix = results["p_matrix"]
    val_matrix = results["val_matrix"]

    edges = []

    for source_idx, source in enumerate(VARIABLES):

        for target_idx, target in enumerate(VARIABLES):

            for lag in range(1, TAU_MAX + 1):

                if graph[source_idx, target_idx, lag] != "-->":
                    continue

                strength = float(
                    val_matrix[source_idx, target_idx, lag]
                )

                p_value = float(
                    p_matrix[source_idx, target_idx, lag]
                )

                correlation = float(
                    df[source].shift(lag).corr(df[target])
                )

                edges.append({
                    "source": source,
                    "target": target,
                    "lag": lag,
                    "strength": strength,
                    "adjusted_p_value": p_value,
                    "correlation": correlation,
                    "direction": (
                        "positive" if strength > 0
                        else "negative"
                    )
                })

    edges.sort(
        key=lambda edge: abs(edge["strength"]),
        reverse=True
    )

    return edges


def evaluate_graph(edges):

    with open(DATA_DIR / "ground_truth.json") as file:
        ground_truth = json.load(file)

    actual = {
        (source, target, int(lag))
        for source, target, lag in ground_truth
    }

    # The reference graph contains cross-variable
    # relationships, not autoregressive self-links.
    predicted = {
        (edge["source"], edge["target"], edge["lag"])
        for edge in edges
        if edge["source"] != edge["target"]
    }

    true_positives = actual & predicted
    false_positives = predicted - actual
    false_negatives = actual - predicted

    tp = len(true_positives)
    fp = len(false_positives)
    fn = len(false_negatives)

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    metrics = {
        "reference_edges": len(actual),
        "discovered_cross_variable_edges": len(predicted),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "structural_hamming_distance": fp + fn,
        "matched_edges": sorted(true_positives),
        "extra_edges": sorted(false_positives),
        "missing_edges": sorted(false_negatives)
    }

    print("\nCAUSAL GRAPH EVALUATION")
    print("=" * 60)

    for key, value in metrics.items():

        if isinstance(value, float):
            print(f"{key:35s}: {value:.4f}")

        elif isinstance(value, int):
            print(f"{key:35s}: {value}")

    print("\nMATCHED REFERENCE RELATIONSHIPS")

    for source, target, lag in sorted(true_positives):
        print(f"{source} --> {target} (lag={lag})")

    print("\nMISSING REFERENCE RELATIONSHIPS")

    for source, target, lag in sorted(false_negatives):
        print(f"{source} --> {target} (lag={lag})")

    return metrics


def compare_correlation(edges, df):

    discovered = {
        (edge["source"], edge["target"], edge["lag"]): edge
        for edge in edges
    }

    comparison = []

    for source in VARIABLES:

        for target in VARIABLES:

            if source == target:
                continue

            for lag in range(1, TAU_MAX + 1):

                correlation = float(
                    df[source].shift(lag).corr(df[target])
                )

                edge = discovered.get(
                    (source, target, lag)
                )

                comparison.append({
                    "source": source,
                    "target": target,
                    "lag": lag,
                    "correlation": correlation,
                    "causal_candidate": edge is not None,
                    "conditional_strength": (
                        edge["strength"] if edge else None
                    ),
                    "adjusted_p_value": (
                        edge["adjusted_p_value"]
                        if edge else None
                    )
                })

    comparison_df = pd.DataFrame(comparison)

    comparison_df.to_csv(
        ARTIFACT_DIR / "correlation_vs_causation.csv",
        index=False
    )

    print("\nHIGH CORRELATION WITHOUT DISCOVERED LINK")
    print("-" * 60)

    candidates = comparison_df[
        (comparison_df["correlation"].abs() >= 0.5)
        & (~comparison_df["causal_candidate"])
    ]

    candidates = candidates.sort_values(
        "correlation",
        key=lambda values: values.abs(),
        ascending=False
    )

    if candidates.empty:
        print("No candidates found at this threshold.")
    else:
        print(
            candidates[
                ["source", "target", "lag", "correlation"]
            ].head(10).to_string(index=False)
        )


def visualize_graph(edges):

    graph = nx.DiGraph()
    graph.add_nodes_from(VARIABLES)

    # Display the strongest discovered lag per pair.
    # Full lag information is preserved in JSON and CSV.
    for edge in edges:

        source = edge["source"]
        target = edge["target"]

        if source == target:
            continue

        if graph.has_edge(source, target):
            continue

        graph.add_edge(
            source,
            target,
            weight=edge["strength"],
            lag=edge["lag"]
        )

    pos = nx.spring_layout(
        graph,
        seed=42,
        k=1.8,
        iterations=150
    )

    node_colors = []

    for node in graph.nodes():

        if node == "service_failure":
            node_colors.append("#ef4444")

        elif node == "alert_score":
            node_colors.append("#94a3b8")

        elif node in [
            "request_rate",
            "cpu_capacity",
            "db_capacity",
            "network_latency"
        ]:
            node_colors.append("#14b8a6")

        else:
            node_colors.append("#3b82f6")

    plt.figure(figsize=(18, 12))

    nx.draw_networkx_nodes(
        graph,
        pos,
        node_color=node_colors,
        node_size=3600,
        alpha=0.95
    )

    nx.draw_networkx_labels(
        graph,
        pos,
        font_size=9,
        font_weight="bold",
        font_color="white"
    )

    edge_colors = [
        "#16a34a" if data["weight"] > 0
        else "#dc2626"
        for _, _, data in graph.edges(data=True)
    ]

    widths = [
        1 + 4 * abs(data["weight"])
        for _, _, data in graph.edges(data=True)
    ]

    nx.draw_networkx_edges(
        graph,
        pos,
        edge_color=edge_colors,
        width=widths,
        arrows=True,
        arrowsize=22,
        node_size=3600,
        connectionstyle="arc3,rad=0.08"
    )

    edge_labels = {
        (source, target):
            f"{data['weight']:.2f} | t-{data['lag']}"
        for source, target, data in graph.edges(data=True)
    }

    nx.draw_networkx_edge_labels(
        graph,
        pos,
        edge_labels=edge_labels,
        font_size=8
    )

    plt.title(
        "CausalTwin - Discovered Temporal Causal Graph",
        fontsize=20,
        fontweight="bold"
    )

    plt.axis("off")
    plt.tight_layout()

    plt.savefig(
        ARTIFACT_DIR / "causal_graph.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()


def save_results(edges, metrics):

    payload = {
        "algorithm": "PCMCI",
        "independence_test": "ParCorr",
        "maximum_lag": TAU_MAX,
        "significance_level": ALPHA,
        "multiple_testing_correction": "fdr_bh",
        "nodes": VARIABLES,
        "edges": edges
    }

    with open(
        ARTIFACT_DIR / "causal_graph.json", "w"
    ) as file:

        json.dump(payload, file, indent=4)

    with open(
        ARTIFACT_DIR / "causal_metrics.json", "w"
    ) as file:

        json.dump(metrics, file, indent=4)

    pd.DataFrame(edges).to_csv(
        ARTIFACT_DIR / "causal_edges.csv",
        index=False
    )


def main():

    print("=" * 60)
    print("CAUSALTWIN - CAUSAL DISCOVERY ENGINE")
    print("=" * 60)

    df = load_data()

    results = discover_causal_relationships(df)

    edges = extract_edges(results, df)

    print("\nDISCOVERED CAUSAL CANDIDATES")
    print("=" * 60)
    print(f"Total temporal edges: {len(edges)}")

    print("\nTOP 20 RELATIONSHIPS")

    for edge in edges[:20]:

        print(
            f"{edge['source']:18s} --> "
            f"{edge['target']:18s} | "
            f"Lag={edge['lag']} | "
            f"Strength={edge['strength']:+.4f}"
        )

    metrics = evaluate_graph(edges)

    compare_correlation(edges, df)

    save_results(edges, metrics)

    visualize_graph(edges)

    print("\n" + "=" * 60)
    print("CAUSAL DISCOVERY ENGINE READY")
    print("=" * 60)

    print(f"Artifacts saved in: {ARTIFACT_DIR}")


if __name__ == "__main__":
    main()
