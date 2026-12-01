
from pathlib import Path
import json

from intervention_engine import (
    load_model,
    simulate as twin_simulate
)

from simulator import simulate as oracle_simulate

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = ROOT / "artifacts"

SEEDS = [4101, 4102, 4103]

N_PATHS = 128
FORECAST_START = 140
HORIZON = 40
WARMUP = 10

FORECAST_END = FORECAST_START + HORIZON

SCENARIOS = {
    "traffic_surge": [
        "traffic_surge"
    ],

    "cpu_shortage": [
        "cpu_shortage"
    ],

    "database_bottleneck": [
        "db_bottleneck"
    ],

    "network_congestion": [
        "network_congestion"
    ],

    "traffic_cpu_shortage": [
        "traffic_surge",
        "cpu_shortage"
    ],

    "traffic_database_bottleneck": [
        "traffic_surge",
        "db_bottleneck"
    ]
}

INTERVENTIONS = {
    "baseline": None,

    "traffic_minus_15": {
        "variable": "request_rate",
        "percent": -15
    },

    "traffic_minus_30": {
        "variable": "request_rate",
        "percent": -30
    },

    "cpu_plus_20": {
        "variable": "cpu_capacity",
        "percent": 20
    },

    "database_plus_10": {
        "variable": "db_capacity",
        "percent": 10
    },

    "suppress_alerts": {
        "variable": "alert_score",
        "percent": -90
    }
}


def calculate_risk(result):

    probabilities = result[
        "probability_paths"
    ][:, WARMUP:]

    return float(
        probabilities.mean() * 100
    )


def calculate_oracle_risk(data):

    return float(
        data["failure_probability"]
        .iloc[
            FORECAST_START + WARMUP:
            FORECAST_END
        ]
        .mean() * 100
    )


def evaluate_incident(
    bundle,
    scenario,
    active_events,
    seed
):

    baseline_data, _ = oracle_simulate(
        n=400,
        seed=seed,
        forced_events=active_events
    )

    history = baseline_data.iloc[
        :FORECAST_START
    ].tail(
        bundle["maximum_lag"]
    )

    future_inputs = baseline_data.iloc[
        FORECAST_START:FORECAST_END
    ][
        bundle["external_inputs"]
    ].reset_index(drop=True)

    baseline_result = twin_simulate(
        bundle,
        history,
        future_inputs,
        interventions=[],
        n_paths=N_PATHS,
        seed=90000 + seed
    )

    baseline_predicted = calculate_risk(
        baseline_result
    )

    baseline_oracle = calculate_oracle_risk(
        baseline_data
    )

    baseline_supported = not bool(
        baseline_result["range_warnings"]
    )

    rows = []

    for intervention_name, action in (
        INTERVENTIONS.items()
    ):

        if action is None:

            result = baseline_result
            reference = baseline_data

        else:

            result = twin_simulate(
                bundle,
                history,
                future_inputs,
                interventions=[action],
                n_paths=N_PATHS,
                seed=90000 + seed
            )

            reference, _ = oracle_simulate(
                n=400,
                seed=seed,
                forced_events=active_events,

                intervention={
                    **action,
                    "start": FORECAST_START,
                    "end": FORECAST_END
                }
            )

        predicted_risk = calculate_risk(result)

        oracle_risk = calculate_oracle_risk(
            reference
        )

        predicted_effect = (
            baseline_predicted - predicted_risk
        )

        oracle_effect = (
            baseline_oracle - oracle_risk
        )

        supported = (
            baseline_supported
            and not bool(result["range_warnings"])
        )

        rows.append({
            "scenario": scenario,
            "seed": seed,

            "intervention": intervention_name,

            "predicted_risk_pct": predicted_risk,

            "oracle_risk_pct": oracle_risk,

            "predicted_reduction_pp":
                predicted_effect,

            "oracle_reduction_pp":
                oracle_effect,

            "risk_error_pp": abs(
                predicted_risk - oracle_risk
            ),

            "effect_error_pp": abs(
                predicted_effect - oracle_effect
            ),

            "training_support_passed": supported,

            "range_warnings": json.dumps(
                result["range_warnings"]
            )
        })

    return pd.DataFrame(rows)


def evaluate_best_action(frame):

    predicted_best = frame.loc[
        frame["predicted_risk_pct"].idxmin()
    ]

    oracle_best = frame.loc[
        frame["oracle_risk_pct"].idxmin()
    ]

    regret = max(
        0.0,
        float(
            predicted_best["oracle_risk_pct"]
            - oracle_best["oracle_risk_pct"]
        )
    )

    return {
        "predicted_best":
            str(predicted_best["intervention"]),

        "oracle_best":
            str(oracle_best["intervention"]),

        "exact_match": bool(
            predicted_best["intervention"]
            == oracle_best["intervention"]
        ),

        "within_0_1_pp_of_oracle_best":
            bool(regret <= 0.1),

        "regret_pp": regret
    }


def evaluate_rankings(results):

    rows = []

    for (scenario, seed), frame in results.groupby(
        ["scenario", "seed"],
        sort=False
    ):

        unrestricted = evaluate_best_action(
            frame
        )

        supported = frame[
            frame["training_support_passed"]
        ]

        row = {
            "scenario": scenario,
            "seed": seed,

            "predicted_best":
                unrestricted["predicted_best"],

            "oracle_best":
                unrestricted["oracle_best"],

            "exact_match":
                unrestricted["exact_match"],

            "near_optimal":
                unrestricted[
                    "within_0_1_pp_of_oracle_best"
                ],

            "regret_pp":
                unrestricted["regret_pp"],

            "supported_candidates": len(supported),

            "supported_predicted_best": None,
            "supported_oracle_best": None,
            "supported_exact_match": None,
            "supported_near_optimal": None,
            "supported_regret_pp": None
        }

        if not supported.empty:

            supported_result = evaluate_best_action(
                supported
            )

            row.update({
                "supported_predicted_best":
                    supported_result["predicted_best"],

                "supported_oracle_best":
                    supported_result["oracle_best"],

                "supported_exact_match":
                    supported_result["exact_match"],

                "supported_near_optimal":
                    supported_result[
                        "within_0_1_pp_of_oracle_best"
                    ],

                "supported_regret_pp":
                    supported_result["regret_pp"]
            })

        rows.append(row)

    return pd.DataFrame(rows)


def create_visualizations(results, summary):

    interventions = results[
        results["intervention"] != "baseline"
    ]

    fig, ax = plt.subplots(figsize=(9, 8))

    for scenario, frame in interventions.groupby(
        "scenario"
    ):

        ax.scatter(
            frame["oracle_reduction_pp"],
            frame["predicted_reduction_pp"],
            label=scenario.replace("_", " "),
            alpha=0.75,
            s=50
        )

    lower = min(
        interventions["oracle_reduction_pp"].min(),
        interventions["predicted_reduction_pp"].min(),
        0
    ) - 5

    upper = max(
        interventions["oracle_reduction_pp"].max(),
        interventions["predicted_reduction_pp"].max(),
        0
    ) + 5

    ax.plot(
        [lower, upper],
        [lower, upper],
        "--",
        color="#64748b",
        label="Perfect prediction"
    )

    ax.set_xlim(lower, upper)
    ax.set_ylim(lower, upper)

    ax.set_xlabel(
        "Reference intervention effect (pp)"
    )

    ax.set_ylabel(
        "Predicted intervention effect (pp)"
    )

    ax.set_title(
        "CausalTwin - Multi-Scenario Validation",
        fontsize=16,
        fontweight="bold"
    )

    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)
    ax.set_aspect("equal", adjustable="box")

    plt.tight_layout()

    plt.savefig(
        ARTIFACT_DIR
        / "advanced_validation_scatter.png",
        dpi=200
    )

    plt.close()

    fig, ax = plt.subplots(figsize=(12, 7))

    labels = [
        name.replace("_", " ").title()
        for name in summary.index
    ]

    bars = ax.barh(
        labels,
        summary["mean_effect_error_pp"],
        color="#2563eb"
    )

    ax.bar_label(
        bars,
        fmt="%.2f",
        padding=5
    )

    ax.axvline(
        10,
        linestyle="--",
        color="#dc2626",
        label="Development target: 10 pp"
    )

    ax.set_xlabel(
        "Mean absolute intervention effect error (pp)"
    )

    ax.set_title(
        "Intervention Error Across Incident Types",
        fontsize=16,
        fontweight="bold"
    )

    ax.grid(axis="x", alpha=0.2)
    ax.legend()
    ax.margins(x=0.15)

    plt.tight_layout()

    plt.savefig(
        ARTIFACT_DIR
        / "scenario_effect_errors.png",
        dpi=200
    )

    plt.close()


def mean_or_none(series):

    values = series.dropna()

    return (
        float(values.mean())
        if len(values)
        else None
    )


def main():

    print("=" * 70)
    print("CAUSALTWIN - ADVANCED SCIENTIFIC VALIDATION")
    print("=" * 70)

    bundle = load_model()

    all_results = []

    total_cases = len(SCENARIOS) * len(SEEDS)

    completed = 0

    print(f"\nIncident types     : {len(SCENARIOS)}")
    print(f"Independent seeds  : {len(SEEDS)}")
    print(f"Total test cases   : {total_cases}")
    print(f"Monte Carlo paths  : {N_PATHS}")
    print(f"Forecast horizon   : {HORIZON}")
    print("Model retraining   : DISABLED")

    print("\nRUNNING INDEPENDENT EXPERIMENTS")
    print("=" * 70)

    for scenario, active_events in SCENARIOS.items():

        for seed in SEEDS:

            completed += 1

            print(
                f"\n[{completed}/{total_cases}] "
                f"{scenario} | Seed={seed}",
                flush=True
            )

            frame = evaluate_incident(
                bundle,
                scenario,
                active_events,
                seed
            )

            all_results.append(frame)

            print(
                frame[
                    [
                        "intervention",
                        "predicted_risk_pct",
                        "oracle_risk_pct",
                        "effect_error_pp",
                        "training_support_passed"
                    ]
                ].round(2).to_string(index=False)
            )

    results = pd.concat(
        all_results,
        ignore_index=True
    )

    alternatives = results[
        results["intervention"] != "baseline"
    ]

    supported = alternatives[
        alternatives["training_support_passed"]
    ]

    rankings = evaluate_rankings(results)

    summary = alternatives.groupby(
        "scenario"
    ).agg(
        mean_effect_error_pp=(
            "effect_error_pp", "mean"
        ),

        mean_risk_error_pp=(
            "risk_error_pp", "mean"
        ),

        maximum_effect_error_pp=(
            "effect_error_pp", "max"
        ),

        training_support_rate=(
            "training_support_passed", "mean"
        )
    )

    alerts = alternatives[
        alternatives["intervention"]
        == "suppress_alerts"
    ]

    alert_invariance = bool(
        np.allclose(
            alerts["predicted_reduction_pp"],
            0,
            atol=1e-8
        )
        and np.allclose(
            alerts["oracle_reduction_pp"],
            0,
            atol=1e-8
        )
    )

    metrics = {
        "incident_types": len(SCENARIOS),

        "independent_seeds": len(SEEDS),

        "incident_test_cases": total_cases,

        "scenario_simulations": len(results),

        "intervention_evaluations":
            len(alternatives),

        "mean_risk_error_pp": float(
            results["risk_error_pp"].mean()
        ),

        "mean_intervention_effect_error_pp":
            float(
                alternatives["effect_error_pp"].mean()
            ),

        "maximum_intervention_effect_error_pp":
            float(
                alternatives["effect_error_pp"].max()
            ),

        "supported_intervention_count":
            len(supported),

        "training_support_rate_pct":
            float(
                alternatives[
                    "training_support_passed"
                ].mean() * 100
            ),

        "supported_effect_error_pp":
            mean_or_none(
                supported["effect_error_pp"]
            ),

        "best_action_match_rate_pct":
            float(
                rankings["exact_match"].mean() * 100
            ),

        "near_optimal_action_rate_pct":
            float(
                rankings["near_optimal"].mean() * 100
            ),

        "mean_action_regret_pp":
            float(rankings["regret_pp"].mean()),

        "supported_ranking_cases":
            int(
                rankings[
                    "supported_regret_pp"
                ].notna().sum()
            ),

        "supported_mean_regret_pp":
            mean_or_none(
                rankings["supported_regret_pp"]
            ),

        "alert_suppression_invariance":
            alert_invariance,

        "model_retrained": False,

        "validation_mode":
            "Independent synthetic incident seeds"
    }

    results.to_csv(
        ARTIFACT_DIR
        / "advanced_validation_results.csv",
        index=False
    )

    rankings.to_csv(
        ARTIFACT_DIR
        / "advanced_action_rankings.csv",
        index=False
    )

    summary.to_csv(
        ARTIFACT_DIR
        / "advanced_scenario_summary.csv"
    )

    with open(
        ARTIFACT_DIR
        / "advanced_validation_metrics.json",
        "w"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4,
            allow_nan=False
        )

    create_visualizations(
        results,
        summary
    )

    print("\nINCIDENT PERFORMANCE SUMMARY")
    print("=" * 70)

    print(
        summary.round(4).to_string()
    )

    print("\nBEST INTERVENTION SELECTION")
    print("=" * 70)

    print(
        rankings[
            [
                "scenario",
                "seed",
                "predicted_best",
                "oracle_best",
                "regret_pp"
            ]
        ].round(3).to_string(index=False)
    )

    print("\nOVERALL SCIENTIFIC VALIDATION")
    print("=" * 70)

    for key, value in metrics.items():

        if isinstance(value, float):
            print(f"{key:42s}: {value:.4f}")

        else:
            print(f"{key:42s}: {value}")

    print("\n" + "=" * 70)
    print("ADVANCED SCIENTIFIC VALIDATION COMPLETED")
    print("=" * 70)

    print(
        f"Artifacts saved in: {ARTIFACT_DIR}"
    )


if __name__ == "__main__":
    main()
