
from pathlib import Path
from collections import defaultdict

import json
import numpy as np
import pandas as pd

from intervention_engine import (
    load_model,
    simulate
)

from intervention_optimizer import (
    load_demo_context,
    WARMUP,
    SEED
)

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = ROOT / "artifacts"

TARGET = "service_failure"

LABELS = {
    "request_rate": "Incoming traffic",
    "cpu_capacity": "CPU capacity",
    "db_capacity": "Database capacity",
    "cpu_usage": "CPU utilization",
    "memory_usage": "Memory utilization",
    "db_utilization": "Database utilization",
    "network_latency": "Network latency",
    "response_time": "Response time",
    "timeout_rate": "Timeout rate",
    "service_failure": "Service failure",
    "alert_score": "Alert score"
}

UNITS = {
    "request_rate": "requests/sec",
    "cpu_capacity": "capacity units",
    "db_capacity": "capacity units",
    "cpu_usage": "%",
    "memory_usage": "%",
    "db_utilization": "%",
    "network_latency": "ms",
    "response_time": "ms",
    "timeout_rate": "%",
    "alert_score": "score"
}


def display_name(variable):

    return LABELS.get(variable, variable)


def find_causal_paths(
    graph,
    source,
    target=TARGET,
    max_hops=6
):

    adjacency = defaultdict(list)

    for edge in graph["edges"]:

        if edge["source"] == edge["target"]:
            continue

        if int(edge["lag"]) < 1:
            continue

        adjacency[edge["source"]].append(edge)

    paths = []

    def search(current, visited, edges):

        if current == target:

            paths.append({
                "nodes": visited.copy(),

                "path": " -> ".join(
                    display_name(node)
                    for node in visited
                ),

                "total_lag_minutes": sum(
                    int(edge["lag"])
                    for edge in edges
                ),

                "minimum_edge_stability": min(
                    float(edge.get("stability", 0))
                    for edge in edges
                ),

                "edge_evidence": [
                    {
                        "source": edge["source"],
                        "target": edge["target"],
                        "lag": edge["lag"],
                        "conditional_strength":
                            edge["strength"],
                        "stability":
                            edge.get("stability", 0)
                    }
                    for edge in edges
                ]
            })

            return

        if len(edges) >= max_hops:
            return

        for edge in adjacency[current]:

            next_node = edge["target"]

            if next_node in visited:
                continue

            search(
                next_node,
                visited + [next_node],
                edges + [edge]
            )

    if source != target:
        search(source, [source], [])

    paths.sort(
        key=lambda path: (
            -path["minimum_edge_stability"],
            path["total_lag_minutes"]
        )
    )

    unique_paths = {}

    for path in paths:

        key = tuple(path["nodes"])

        if key not in unique_paths:
            unique_paths[key] = path

    return list(unique_paths.values())


def calculate_downstream_effects(
    baseline,
    intervention,
    warmup=WARMUP
):

    before = baseline["summary"].iloc[warmup:]
    after = intervention["summary"].iloc[warmup:]

    effects = []

    for variable, unit in UNITS.items():

        baseline_value = float(
            before[variable].mean()
        )

        modified_value = float(
            after[variable].mean()
        )

        absolute_change = (
            modified_value - baseline_value
        )

        relative_change = (
            absolute_change
            / abs(baseline_value)
            * 100
            if abs(baseline_value) > 1e-8
            else None
        )

        effects.append({
            "variable": variable,
            "label": display_name(variable),
            "baseline": baseline_value,
            "after_intervention": modified_value,
            "absolute_change": absolute_change,
            "relative_change_pct": relative_change,
            "unit": unit
        })

    return effects


def analyze_uncertainty(
    baseline,
    intervention,
    safety_margin,
    target_risk
):

    before = baseline[
        "probability_paths"
    ][:, WARMUP:]

    after = intervention[
        "probability_paths"
    ][:, WARMUP:]

    baseline_risks = before.mean(axis=1) * 100
    intervention_risks = after.mean(axis=1) * 100

    reductions = (
        baseline_risks - intervention_risks
    )

    p90 = float(
        np.quantile(intervention_risks, 0.90)
    )

    conservative_risk = p90 + safety_margin

    return {
        "baseline_mean_risk_pct":
            float(baseline_risks.mean()),

        "intervention_mean_risk_pct":
            float(intervention_risks.mean()),

        "mean_risk_reduction_pp":
            float(reductions.mean()),

        "risk_p05_pct": float(
            np.quantile(intervention_risks, 0.05)
        ),

        "risk_p95_pct": float(
            np.quantile(intervention_risks, 0.95)
        ),

        "reduction_p05_pp": float(
            np.quantile(reductions, 0.05)
        ),

        "reduction_p95_pp": float(
            np.quantile(reductions, 0.95)
        ),

        "risk_p90_pct": p90,

        "safety_margin_pp": safety_margin,

        "conservative_risk_pct":
            conservative_risk,

        "target_risk_pct": target_risk,

        "simulated_target_attainment_pct":
            float(
                np.mean(
                    intervention_risks
                    <= target_risk
                ) * 100
            ),

        "conservative_target_met":
            bool(conservative_risk <= target_risk),

        "monte_carlo_paths":
            int(len(intervention_risks))
    }


def build_explanation(
    bundle,
    history,
    future_inputs,
    optimization,
    seed=SEED
):

    recommendation = optimization["recommendation"]

    if recommendation is None:

        return {
            "status": "no_feasible_intervention",
            "explanation": (
                "No supported candidate satisfied "
                "the conservative risk target. "
                "Human review is required."
            )
        }

    actions = recommendation["actions"]

    n_paths = optimization[
        "configuration"
    ]["monte_carlo_paths"]

    baseline = simulate(
        bundle,
        history,
        future_inputs,
        interventions=[],
        n_paths=n_paths,
        seed=seed
    )

    modified = simulate(
        bundle,
        history,
        future_inputs,
        interventions=actions,
        n_paths=n_paths,
        seed=seed
    )

    effects = calculate_downstream_effects(
        baseline,
        modified
    )

    uncertainty = analyze_uncertainty(
        baseline,
        modified,
        optimization["safety_margin_pp"],
        optimization["target_risk_pct"]
    )

    causal_paths = []

    for action in actions:

        paths = find_causal_paths(
            bundle["graph"],
            action["variable"]
        )

        causal_paths.append({
            "action": action,
            "path_count": len(paths),
            "paths": paths[:8]
        })

    warnings = modified["range_warnings"]

    reproduced = bool(
        np.isclose(
            uncertainty[
                "intervention_mean_risk_pct"
            ],
            recommendation["mean_risk_pct"],
            atol=1e-6,
            rtol=0
        )
    )

    explanation = (
        f"The optimizer recommends "
        f"{recommendation['intervention']}. "
        f"The learned digital twin estimates a "
        f"reduction in average failure probability "
        f"from "
        f"{uncertainty['baseline_mean_risk_pct']:.2f}% "
        f"to "
        f"{uncertainty['intervention_mean_risk_pct']:.2f}%, "
        f"equivalent to "
        f"{uncertainty['mean_risk_reduction_pp']:.2f} "
        f"percentage points. "
        f"The conservative risk estimate is "
        f"{uncertainty['conservative_risk_pct']:.2f}%, "
        f"against a requested target of "
        f"{uncertainty['target_risk_pct']:.2f}%. "
        f"The selected action is the lowest-cost "
        f"feasible candidate encountered in the "
        f"configured cost-ordered search."
    )

    return {
        "status": (
            "recommendation_explained"
            if actions
            else "no_action_required"
        ),

        "recommendation":
            recommendation["intervention"],

        "actions": actions,

        "intervention_cost":
            recommendation["cost"],

        "explanation": explanation,

        "causal_paths": causal_paths,

        "downstream_effects": effects,

        "uncertainty": uncertainty,

        "training_range_warnings": warnings,

        "checks": {
            "optimizer_result_reproduced":
                reproduced,

            "marginal_training_support_passed":
                not bool(warnings),

            "conservative_target_met":
                uncertainty[
                    "conservative_target_met"
                ]
        },

        "limitations": [
            "Causal paths are graph-supported candidates, "
            "not independently identified path effects.",

            "Edge stability is historical consistency, "
            "not probability of causality.",

            "Monte Carlo intervals represent variability "
            "conditional on the fitted model.",

            "The safety margin is an engineering assumption, "
            "not a statistically calibrated guarantee.",

            "Training-range checks do not establish "
            "joint distribution support.",

            "Results are validated on synthetic data, "
            "not production infrastructure."
        ]
    }


def main():

    print("=" * 65)
    print("CAUSALTWIN - EXPLAINABLE AI ENGINE")
    print("=" * 65)

    bundle = load_model()

    with open(
        ARTIFACT_DIR / "optimization_results.json"
    ) as file:

        optimization = json.load(file)

    history, future_inputs = load_demo_context(
        bundle
    )

    report = build_explanation(
        bundle,
        history,
        future_inputs,
        optimization
    )

    with open(
        ARTIFACT_DIR / "explanation_report.json", "w"
    ) as file:

        json.dump(report, file, indent=4)

    print("\nAI-GENERATED DECISION EXPLANATION")
    print("=" * 65)

    print(report["explanation"])

    if "downstream_effects" not in report:
        return

    effects = pd.DataFrame(
        report["downstream_effects"]
    )

    effects.to_csv(
        ARTIFACT_DIR / "downstream_effects.csv",
        index=False
    )

    print("\nDOWNSTREAM EFFECT ANALYSIS")
    print("=" * 65)

    print(
        effects[
            [
                "label",
                "baseline",
                "after_intervention",
                "absolute_change",
                "unit"
            ]
        ].round(2).to_string(index=False)
    )

    print("\nDISCOVERED CAUSAL PATHS")
    print("=" * 65)

    for action in report["causal_paths"]:

        print(
            f"\nIntervention: "
            f"{action['action']['variable']}"
        )

        print(
            f"Total unique candidate paths: "
            f"{action['path_count']}"
        )

        for index, path in enumerate(
            action["paths"], start=1
        ):

            print(f"\nPath {index}: {path['path']}")

            print(
                f"  Propagation lag: "
                f"{path['total_lag_minutes']} minutes"
            )

            print(
                f"  Minimum edge stability: "
                f"{path['minimum_edge_stability']:.0%}"
            )

    print("\nUNCERTAINTY ANALYSIS")
    print("=" * 65)

    for name, value in report[
        "uncertainty"
    ].items():

        if isinstance(value, float):

            print(f"{name:40s}: {value:.2f}")

        else:

            print(f"{name:40s}: {value}")

    print("\nDECISION VERIFICATION")
    print("=" * 65)

    for name, value in report["checks"].items():

        print(f"{name:40s}: {value}")

    print("\nMODEL LIMITATIONS")
    print("=" * 65)

    for limitation in report["limitations"]:

        print(f"- {limitation}")

    print("\n" + "=" * 65)
    print("EXPLAINABLE AI ENGINE READY")
    print("=" * 65)

    print(f"Artifacts saved in: {ARTIFACT_DIR}")


if __name__ == "__main__":
    main()
