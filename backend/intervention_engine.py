
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from structural_model import (
    make_features,
    predict_mechanism,
    constrain_prediction
)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ARTIFACT_DIR = ROOT / "artifacts"

N_PATHS = 128
SEED = 731
BLOCK_SIZE = 10

INCIDENT_START = 100
INCIDENT_END = 240
WARMUP = 10


def load_model():

    return joblib.load(
        ARTIFACT_DIR / "structural_causal_model.pkl"
    )


def create_random_disturbances(
    bundle,
    horizon,
    n_paths,
    seed
):

    rng = np.random.default_rng(seed)

    residual_bank = bundle["residual_bank"]

    bank_size = min(
        len(values)
        for values in residual_bank.values()
    )

    block_count = int(
        np.ceil(horizon / BLOCK_SIZE)
    )

    starts = rng.integers(
        0,
        bank_size,
        size=(n_paths, block_count)
    )

    indices = (
        starts[:, :, None]
        + np.arange(BLOCK_SIZE)
    ) % bank_size

    indices = indices.reshape(
        n_paths, -1
    )[:, :horizon]

    residuals = {
        node: np.asarray(bank)[indices]
        for node, bank in residual_bank.items()
    }

    failure_draws = rng.random(
        (n_paths, horizon)
    )

    return residuals, failure_draws


def validate_interventions(
    bundle,
    interventions,
    horizon
):

    allowed = set(
        bundle["external_inputs"]
    ) | {"alert_score"}

    for action in interventions:

        variable = action["variable"]
        percent = float(action["percent"])

        if variable not in allowed:

            raise ValueError(
                f"Unsupported intervention: {variable}"
            )

        if not np.isfinite(percent):

            raise ValueError(
                "Intervention must be finite."
            )

        if not -100 < percent <= 200:

            raise ValueError(
                "Intervention percentage out of bounds."
            )

        start = action.get("start", 0)
        end = action.get("end", horizon)

        if not 0 <= start < end <= horizon:

            raise ValueError(
                "Invalid intervention time range."
            )


def intervention_factor(
    variable,
    time_step,
    interventions,
    horizon
):

    factor = 1.0

    for action in interventions:

        start = action.get("start", 0)
        end = action.get("end", horizon)

        if (
            action["variable"] == variable
            and start <= time_step < end
        ):

            factor *= (
                1 + action["percent"] / 100
            )

    return factor


def simulate(
    bundle,
    history,
    future_inputs,
    interventions=None,
    n_paths=N_PATHS,
    seed=SEED
):

    interventions = interventions or []

    nodes = bundle["nodes"]
    lag = bundle["maximum_lag"]
    horizon = len(future_inputs)

    external = bundle["external_inputs"]
    internal = bundle["internal_nodes"]

    if horizon < 1 or n_paths < 1:

        raise ValueError(
            "Horizon and path count must be positive."
        )

    if len(history) < lag:

        raise ValueError(
            f"At least {lag} historical rows required."
        )

    validate_interventions(
        bundle,
        interventions,
        horizon
    )

    values = {
        node: np.zeros(
            (n_paths, horizon + lag)
        )
        for node in nodes
    }

    for node in nodes:

        values[node][:, :lag] = (
            history[node]
            .iloc[-lag:]
            .to_numpy(dtype=float)
        )

    residuals, failure_draws = (
        create_random_disturbances(
            bundle,
            horizon,
            n_paths,
            seed
        )
    )

    probabilities = np.zeros(
        (n_paths, horizon)
    )

    range_warnings = {}

    for variable in external:

        original = future_inputs[
            variable
        ].to_numpy(dtype=float)

        if not np.isfinite(original).all():

            raise ValueError(
                f"Invalid input: {variable}"
            )

        if (original <= 0).any():

            raise ValueError(
                f"Non-positive input: {variable}"
            )

        modified = np.array([
            original[t] * intervention_factor(
                variable,
                t,
                interventions,
                horizon
            )
            for t in range(horizon)
        ])

        values[variable][:, lag:] = modified

        limits = bundle[
            "training_ranges"
        ][variable]

        outside = (
            (modified < limits["minimum"])
            | (modified > limits["maximum"])
        )

        fraction = float(outside.mean())

        if fraction > 0:

            range_warnings[variable] = {
                "outside_training_range_pct":
                    fraction * 100,
                "training_min": limits["minimum"],
                "training_max": limits["maximum"],
                "simulated_min": float(modified.min()),
                "simulated_max": float(modified.max())
            }

    for step in range(horizon):

        t = step + lag

        for target in internal:

            mechanism = bundle[
                "mechanisms"
            ][target]

            def get_value(source, source_lag):

                return values[source][
                    :, t - source_lag
                ]

            X = make_features(
                get_value,
                mechanism["terms"]
            )

            prediction = predict_mechanism(
                mechanism,
                X,
                target
            )

            if target == "service_failure":

                probabilities[:, step] = prediction

                values[target][:, t] = (
                    failure_draws[:, step]
                    < prediction
                ).astype(float)

            else:

                prediction = (
                    prediction
                    + residuals[target][:, step]
                )

                prediction *= intervention_factor(
                    target,
                    step,
                    interventions,
                    horizon
                )

                values[target][:, t] = (
                    constrain_prediction(
                        target,
                        prediction
                    )
                )

    summary = pd.DataFrame({
        "forecast_step": np.arange(horizon),
        "failure_probability":
            probabilities.mean(axis=0),
        "risk_p05":
            np.quantile(probabilities, 0.05, axis=0),
        "risk_p95":
            np.quantile(probabilities, 0.95, axis=0)
    })

    for node in nodes:

        summary[node] = values[
            node
        ][:, lag:].mean(axis=0)

    return {
        "summary": summary,
        "probability_paths": probabilities,
        "range_warnings": range_warnings
    }


def evaluate_scenarios():

    bundle = load_model()

    experiments = pd.read_csv(
        DATA_DIR / "intervention_trials.csv"
    )

    baseline_data = experiments[
        experiments["scenario"] == "baseline"
    ].sort_values("time_step")

    history = baseline_data[
        baseline_data["time_step"] < INCIDENT_START
    ]

    incident_data = baseline_data[
        baseline_data["time_step"].between(
            INCIDENT_START,
            INCIDENT_END - 1
        )
    ].reset_index(drop=True)

    # Only external inputs are supplied to the twin.
    # Future internal metrics and oracle probabilities
    # are not used to generate predictions.

    future_inputs = incident_data[
        bundle["external_inputs"]
    ].copy()

    scenarios = {
        "baseline": [],

        "increase_cpu": [{
            "variable": "cpu_capacity",
            "percent": 50
        }],

        "increase_database": [{
            "variable": "db_capacity",
            "percent": 25
        }],

        "reduce_traffic": [{
            "variable": "request_rate",
            "percent": -25
        }],

        "suppress_alerts": [{
            "variable": "alert_score",
            "percent": -90
        }]
    }

    results = {}

    print("\nRUNNING CONTROLLED SIMULATIONS")
    print("=" * 65)

    for name, actions in scenarios.items():

        print(
            f"Simulating: {name}",
            flush=True
        )

        results[name] = simulate(
            bundle,
            history,
            future_inputs,
            interventions=actions,
            n_paths=N_PATHS,
            seed=SEED
        )

    baseline_paths = results[
        "baseline"
    ]["probability_paths"]

    baseline_risk = float(
        baseline_paths[:, WARMUP:].mean()
    )

    oracle_baseline = float(
        experiments.loc[
            (experiments["scenario"] == "baseline")
            & experiments["time_step"].between(
                INCIDENT_START + WARMUP,
                INCIDENT_END - 1
            ),
            "failure_probability"
        ].mean()
    )

    rows = []
    trajectories = []

    for name, result in results.items():

        paths = result["probability_paths"]

        predicted_risk = float(
            paths[:, WARMUP:].mean()
        )

        paired_reductions = (
            baseline_paths[:, WARMUP:]
            - paths[:, WARMUP:]
        ).mean(axis=1) * 100

        oracle_data = experiments[
            (experiments["scenario"] == name)
            & experiments["time_step"].between(
                INCIDENT_START + WARMUP,
                INCIDENT_END - 1
            )
        ]

        oracle_risk = float(
            oracle_data[
                "failure_probability"
            ].mean()
        )

        predicted_reduction = (
            baseline_risk - predicted_risk
        ) * 100

        oracle_reduction = (
            oracle_baseline - oracle_risk
        ) * 100

        rows.append({
            "scenario": name,

            "predicted_risk_pct":
                predicted_risk * 100,

            "oracle_risk_pct":
                oracle_risk * 100,

            "predicted_reduction_pp":
                predicted_reduction,

            "oracle_reduction_pp":
                oracle_reduction,

            "risk_error_pp":
                abs(predicted_risk - oracle_risk) * 100,

            "effect_error_pp":
                abs(
                    predicted_reduction
                    - oracle_reduction
                ),

            "reduction_p05_pp":
                float(np.quantile(
                    paired_reductions, 0.05
                )),

            "reduction_p95_pp":
                float(np.quantile(
                    paired_reductions, 0.95
                )),

            "out_of_range_variables":
                len(result["range_warnings"])
        })

        trajectory = result["summary"].copy()

        trajectory["scenario"] = name

        trajectory["time_step"] = (
            trajectory["forecast_step"]
            + INCIDENT_START
        )

        trajectories.append(trajectory)

    evaluation = pd.DataFrame(rows)

    trajectory_df = pd.concat(
        trajectories,
        ignore_index=True
    )

    evaluation.to_csv(
        ARTIFACT_DIR / "intervention_evaluation.csv",
        index=False
    )

    trajectory_df.to_csv(
        ARTIFACT_DIR / "intervention_trajectories.csv",
        index=False
    )

    return evaluation, trajectory_df, results


def create_visualization(evaluation):

    x = np.arange(len(evaluation))

    fig, ax = plt.subplots(
        figsize=(13, 7)
    )

    width = 0.35

    ax.bar(
        x - width / 2,
        evaluation["predicted_risk_pct"],
        width,
        label="Learned causal twin",
        color="#2563eb"
    )

    ax.bar(
        x + width / 2,
        evaluation["oracle_risk_pct"],
        width,
        label="Simulator reference",
        color="#14b8a6"
    )

    ax.set_xticks(x)

    ax.set_xticklabels(
        evaluation["scenario"]
        .str.replace("_", " ")
        .str.title()
    )

    ax.set_ylabel(
        "Average failure probability (%)"
    )

    ax.set_title(
        "CausalTwin - Intervention Validation",
        fontsize=18,
        fontweight="bold"
    )

    ax.set_ylim(0, 100)

    ax.legend()

    ax.grid(
        axis="y",
        alpha=0.2
    )

    for container in ax.containers:

        ax.bar_label(
            container,
            fmt="%.1f",
            padding=3
        )

    plt.tight_layout()

    plt.savefig(
        ARTIFACT_DIR / "intervention_validation.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()


def main():

    print("=" * 65)
    print("CAUSALTWIN - WHAT-IF INTERVENTION ENGINE")
    print("=" * 65)

    print(f"Monte Carlo paths : {N_PATHS}")
    print(f"Forecast horizon  : {INCIDENT_END - INCIDENT_START}")
    print(f"Residual block    : {BLOCK_SIZE}")

    evaluation, trajectories, results = (
        evaluate_scenarios()
    )

    print("\nINTERVENTION VALIDATION RESULTS")
    print("=" * 65)

    columns = [
        "scenario",
        "predicted_risk_pct",
        "oracle_risk_pct",
        "predicted_reduction_pp",
        "oracle_reduction_pp",
        "effect_error_pp"
    ]

    print(
        evaluation[columns]
        .round(2)
        .to_string(index=False)
    )

    alternatives = evaluation[
        evaluation["scenario"] != "baseline"
    ]

    predicted_best = alternatives.loc[
        alternatives[
            "predicted_reduction_pp"
        ].idxmax(),
        "scenario"
    ]

    oracle_best = alternatives.loc[
        alternatives[
            "oracle_reduction_pp"
        ].idxmax(),
        "scenario"
    ]

    alert_invariance = bool(
        np.array_equal(
            results["baseline"][
                "probability_paths"
            ],
            results["suppress_alerts"][
                "probability_paths"
            ]
        )
    )

    metrics = {
        "monte_carlo_paths": N_PATHS,

        "mean_risk_error_pp": float(
            evaluation["risk_error_pp"].mean()
        ),

        "mean_intervention_effect_error_pp": float(
            alternatives["effect_error_pp"].mean()
        ),

        "predicted_best_intervention":
            predicted_best,

        "oracle_best_intervention":
            oracle_best,

        "best_intervention_match":
            bool(predicted_best == oracle_best),

        "alert_suppression_invariance":
            alert_invariance,

        "range_warnings": {
            name: result["range_warnings"]
            for name, result in results.items()
        }
    }

    with open(
        ARTIFACT_DIR / "intervention_metrics.json",
        "w"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4
        )

    print("\nSCIENTIFIC VALIDATION")
    print("=" * 65)

    for key, value in metrics.items():

        if key == "range_warnings":
            continue

        print(f"{key}: {value}")

    print("\nTRAINING SUPPORT WARNINGS")
    print("-" * 65)

    for name, result in results.items():

        warnings = result["range_warnings"]

        print(
            f"{name}: "
            f"{len(warnings)} flagged variables"
        )

        for variable, warning in warnings.items():

            print(
                f"  {variable}: "
                f"{warning['outside_training_range_pct']:.2f}% "
                "outside training range"
            )

    create_visualization(evaluation)

    print("\n" + "=" * 65)
    print("WHAT-IF INTERVENTION ENGINE READY")
    print("=" * 65)

    print(f"Artifacts saved in: {ARTIFACT_DIR}")


if __name__ == "__main__":
    main()
