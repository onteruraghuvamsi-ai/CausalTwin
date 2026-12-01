
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingClassifier

from intervention_engine import load_model

from simulator import simulate as oracle_simulate

from advanced_validation import (
    SCENARIOS,
    INTERVENTIONS,
    FORECAST_START,
    FORECAST_END,
    HORIZON,
    WARMUP,
    calculate_oracle_risk
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
ARTIFACT_DIR = ROOT / "artifacts"

TRAIN_FRACTION = 0.70
TRAIN_STRIDE = 5
RISK_TARGET = 40.0

MODEL_COLUMNS = {
    "causal_twin": "predicted_risk_pct",
    "traditional_ml": "traditional_risk_pct"
}


def create_features(history, future, bundle):

    nodes = bundle["nodes"]

    external = bundle["external_inputs"]

    lag = bundle["maximum_lag"]

    horizon = len(future)

    external_history = history[
        external
    ].iloc[-lag:].to_numpy(dtype=float)

    external_future = future[
        external
    ].to_numpy(dtype=float)

    combined = np.vstack([
        external_history,
        external_future
    ])

    rows = np.arange(lag, lag + horizon)

    features = []

    # Direct observational features.
    # No causal graph propagation is performed.

    for delay in range(1, lag + 1):

        features.append(
            combined[rows - delay]
        )

    initial_state = history[
        nodes
    ].iloc[-lag:].to_numpy(
        dtype=float
    ).reshape(-1)

    features.append(
        np.tile(
            initial_state,
            (horizon, 1)
        )
    )

    # Historical and planned external exposure
    # up to each forecast minute.

    previous_inputs = combined[
        rows - 1
    ]

    running_mean = (
        np.cumsum(
            previous_inputs,
            axis=0
        )
        / np.arange(
            1, horizon + 1
        )[:, None]
    )

    features.append(running_mean)

    features.append(
        np.arange(
            1, horizon + 1
        ).reshape(-1, 1)
    )

    return np.column_stack(features)


def train_traditional_model(bundle):

    df = pd.read_csv(
        DATA_DIR / "cloud_metrics.csv",
        parse_dates=["timestamp"]
    )

    df = df.sort_values(
        "timestamp"
    ).reset_index(drop=True)

    train_end = int(
        len(df) * TRAIN_FRACTION
    )

    lag = bundle["maximum_lag"]

    X_blocks = []
    y_blocks = []

    origins = range(
        lag,
        train_end - HORIZON + 1,
        TRAIN_STRIDE
    )

    for origin in origins:

        history = df.iloc[
            origin - lag:origin
        ]

        future = df.iloc[
            origin:origin + HORIZON
        ]

        X_blocks.append(
            create_features(
                history,
                future,
                bundle
            )
        )

        y_blocks.append(
            future[
                "service_failure"
            ].to_numpy(dtype=int)
        )

    X = np.vstack(X_blocks)
    y = np.concatenate(y_blocks)

    print("\nTRADITIONAL MODEL TRAINING")
    print("=" * 65)

    print(
        f"Historical training records: {train_end}"
    )

    print(
        f"Forecast training examples: {len(X)}"
    )

    print(
        f"Input features: {X.shape[1]}"
    )

    model = HistGradientBoostingClassifier(
        learning_rate=0.08,
        max_iter=150,
        max_leaf_nodes=31,
        min_samples_leaf=40,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=42
    )

    model.fit(X, y)

    joblib.dump(
        model,
        ARTIFACT_DIR
        / "traditional_forecast_model.pkl",
        compress=3
    )

    print("Traditional model trained successfully.")

    return model


def modify_inputs(future, action):

    modified = future.copy()

    if action is None:
        return modified

    variable = action["variable"]

    if variable in modified.columns:

        modified[variable] *= (
            1 + action["percent"] / 100
        )

    return modified


def predict_risk(
    model,
    history,
    future,
    bundle
):

    X = create_features(
        history,
        future,
        bundle
    )

    probabilities = model.predict_proba(
        X
    )[:, 1]

    return float(
        probabilities[WARMUP:].mean() * 100
    )


def compare_predictions(
    model,
    bundle,
    results
):

    comparison = []

    groups = results.groupby(
        ["scenario", "seed"],
        sort=False
    )

    for (scenario, seed), frame in groups:

        seed = int(seed)

        print(
            f"Evaluating {scenario} | Seed={seed}",
            flush=True
        )

        baseline_data, _ = oracle_simulate(
            n=400,
            seed=seed,
            forced_events=SCENARIOS[scenario]
        )

        saved_reference = float(
            frame.loc[
                frame["intervention"] == "baseline",
                "oracle_risk_pct"
            ].iloc[0]
        )

        reproduced_reference = (
            calculate_oracle_risk(
                baseline_data
            )
        )

        if not np.isclose(
            saved_reference,
            reproduced_reference,
            atol=1e-6,
            rtol=0
        ):

            raise ValueError(
                "Benchmark scenario could not "
                "be reproduced."
            )

        history = baseline_data.iloc[
            :FORECAST_START
        ].tail(
            bundle["maximum_lag"]
        )

        future = baseline_data.iloc[
            FORECAST_START:FORECAST_END
        ][
            bundle["external_inputs"]
        ].reset_index(drop=True)

        baseline_risk = predict_risk(
            model,
            history,
            future,
            bundle
        )

        for row in frame.to_dict(
            orient="records"
        ):

            action = INTERVENTIONS[
                row["intervention"]
            ]

            modified = modify_inputs(
                future,
                action
            )

            predicted = predict_risk(
                model,
                history,
                modified,
                bundle
            )

            effect = baseline_risk - predicted

            comparison.append({
                **row,

                "traditional_risk_pct":
                    predicted,

                "traditional_reduction_pp":
                    effect,

                "traditional_risk_error_pp":
                    abs(
                        predicted
                        - row["oracle_risk_pct"]
                    ),

                "traditional_effect_error_pp":
                    abs(
                        effect
                        - row["oracle_reduction_pp"]
                    )
            })

    return pd.DataFrame(comparison)


def evaluate_decisions(results):

    decisions = []

    for (scenario, seed), group in results.groupby(
        ["scenario", "seed"],
        sort=False
    ):

        for scope in [
            "all_candidates",
            "supported_only"
        ]:

            frame = group.copy()

            if scope == "supported_only":

                frame = frame[
                    frame[
                        "training_support_passed"
                    ]
                ]

            if frame.empty:

                for model_name in [
                    *MODEL_COLUMNS,
                    "fixed_traffic_policy"
                ]:

                    decisions.append({
                        "scenario": scenario,
                        "seed": int(seed),
                        "scope": scope,
                        "model": model_name,
                        "selected_action": None,
                        "oracle_best": None,
                        "exact_match": None,
                        "regret_pp": None,
                        "abstained": True
                    })

                continue

            oracle_best = frame.loc[
                frame["oracle_risk_pct"].idxmin()
            ]

            selections = {}

            for model_name, column in (
                MODEL_COLUMNS.items()
            ):

                selections[model_name] = frame.loc[
                    frame[column].idxmin()
                ]

            fixed = frame[
                frame["intervention"]
                == "traffic_minus_30"
            ]

            # If the fixed action is unsupported,
            # use no action when supported;
            # otherwise abstain.

            if fixed.empty:

                fixed = frame[
                    frame["intervention"]
                    == "baseline"
                ]

            selections[
                "fixed_traffic_policy"
            ] = (
                fixed.iloc[0]
                if not fixed.empty
                else None
            )

            for model_name, selected in (
                selections.items()
            ):

                if selected is None:

                    decisions.append({
                        "scenario": scenario,
                        "seed": int(seed),
                        "scope": scope,
                        "model": model_name,
                        "selected_action": None,
                        "oracle_best":
                            oracle_best["intervention"],
                        "exact_match": None,
                        "regret_pp": None,
                        "abstained": True
                    })

                    continue

                regret = max(
                    0.0,
                    float(
                        selected["oracle_risk_pct"]
                        - oracle_best["oracle_risk_pct"]
                    )
                )

                decisions.append({
                    "scenario": scenario,

                    "seed": int(seed),

                    "scope": scope,

                    "model": model_name,

                    "selected_action":
                        selected["intervention"],

                    "oracle_best":
                        oracle_best["intervention"],

                    "exact_match": bool(
                        selected["intervention"]
                        == oracle_best["intervention"]
                    ),

                    "regret_pp": regret,

                    "abstained": False
                })

    return pd.DataFrame(decisions)


def evaluate_errors(results):

    rows = []

    for scope in [
        "all_candidates",
        "supported_only"
    ]:

        frame = results.copy()

        if scope == "supported_only":

            frame = frame[
                frame[
                    "training_support_passed"
                ]
            ]

        operational = frame[
            ~frame["intervention"].isin([
                "baseline",
                "suppress_alerts"
            ])
        ]

        if frame.empty or operational.empty:
            continue

        for model_name, risk_column in (
            MODEL_COLUMNS.items()
        ):

            effect_column = (
                "effect_error_pp"
                if model_name == "causal_twin"
                else "traditional_effect_error_pp"
            )

            false_safe = operational[
                (
                    operational[risk_column]
                    <= RISK_TARGET
                )
                & (
                    operational["oracle_risk_pct"]
                    > RISK_TARGET
                )
            ]

            predicted_safe = operational[
                operational[risk_column]
                <= RISK_TARGET
            ]

            rows.append({
                "scope": scope,

                "model": model_name,

                "risk_evaluations": len(frame),

                "operational_evaluations":
                    len(operational),

                "mean_risk_error_pp": float(
                    (
                        frame[risk_column]
                        - frame["oracle_risk_pct"]
                    ).abs().mean()
                ),

                "mean_effect_error_pp": float(
                    operational[
                        effect_column
                    ].mean()
                ),

                "maximum_effect_error_pp": float(
                    operational[
                        effect_column
                    ].max()
                ),

                "predicted_below_target_count":
                    len(predicted_safe),

                "false_safe_count":
                    len(false_safe)
            })

    return pd.DataFrame(rows)


def create_decision_summary(decisions):

    rows = []

    for (scope, model), frame in decisions.groupby(
        ["scope", "model"]
    ):

        valid = frame[
            ~frame["abstained"]
        ]

        rows.append({
            "scope": scope,

            "model": model,

            "total_cases": len(frame),

            "decided_cases": len(valid),

            "abstained_cases": int(
                frame["abstained"].sum()
            ),

            "coverage_pct":
                len(valid) / len(frame) * 100,

            "best_action_match_pct": (
                float(
                    valid["exact_match"]
                    .astype(float).mean() * 100
                )
                if len(valid)
                else None
            ),

            "mean_regret_pp": (
                float(
                    valid["regret_pp"].mean()
                )
                if len(valid)
                else None
            )
        })

    return pd.DataFrame(rows)


def create_visualizations(results):

    operational = results[
        ~results["intervention"].isin([
            "baseline",
            "suppress_alerts"
        ])
    ]

    summary = operational.groupby(
        "scenario"
    ).agg(
        causal_twin=(
            "effect_error_pp",
            "mean"
        ),

        traditional_ml=(
            "traditional_effect_error_pp",
            "mean"
        )
    )

    x = np.arange(len(summary))

    width = 0.36

    fig, ax = plt.subplots(
        figsize=(14, 7)
    )

    first = ax.bar(
        x - width / 2,
        summary["causal_twin"],
        width,
        label="CausalTwin",
        color="#14b8a6"
    )

    second = ax.bar(
        x + width / 2,
        summary["traditional_ml"],
        width,
        label="Traditional ML",
        color="#64748b"
    )

    ax.bar_label(
        first,
        fmt="%.2f",
        padding=3
    )

    ax.bar_label(
        second,
        fmt="%.2f",
        padding=3
    )

    ax.set_xticks(x)

    ax.set_xticklabels(
        [
            name.replace("_", "\n")
            for name in summary.index
        ]
    )

    ax.set_ylabel(
        "Mean intervention effect error (pp)"
    )

    ax.set_title(
        "CausalTwin vs Traditional Machine Learning",
        fontsize=18,
        fontweight="bold"
    )

    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    ax.margins(y=0.15)

    plt.tight_layout()

    plt.savefig(
        ARTIFACT_DIR
        / "baseline_comparison.png",
        dpi=200
    )

    plt.close()

    return summary


def main():

    print("=" * 70)
    print("CAUSALTWIN - COMPARATIVE SCIENTIFIC EVALUATION")
    print("=" * 70)

    bundle = load_model()

    results = pd.read_csv(
        ARTIFACT_DIR
        / "advanced_validation_results.csv"
    )

    results["training_support_passed"] = (
        results["training_support_passed"]
        .astype(str)
        .str.lower()
        .eq("true")
    )

    print(f"Benchmark records: {len(results)}")
    print("Causal model retraining: DISABLED")

    model = train_traditional_model(
        bundle
    )

    print("\nCOMPARING PREDICTION MODELS")
    print("=" * 70)

    comparison = compare_predictions(
        model,
        bundle,
        results
    )

    decisions = evaluate_decisions(
        comparison
    )

    errors = evaluate_errors(
        comparison
    )

    decision_summary = (
        create_decision_summary(
            decisions
        )
    )

    scenario_summary = (
        create_visualizations(
            comparison
        )
    )

    comparison.to_csv(
        ARTIFACT_DIR
        / "baseline_comparison_results.csv",
        index=False
    )

    decisions.to_csv(
        ARTIFACT_DIR
        / "baseline_policy_decisions.csv",
        index=False
    )

    scenario_summary.to_csv(
        ARTIFACT_DIR
        / "baseline_scenario_summary.csv"
    )

    metrics = {
        "prediction_comparison": json.loads(
            errors.to_json(
                orient="records"
            )
        ),

        "decision_comparison": json.loads(
            decision_summary.to_json(
                orient="records"
            )
        ),

        "benchmark_records": len(results),

        "risk_threshold_pct": RISK_TARGET,

        "operational_effect_metrics_exclude":
            ["baseline", "suppress_alerts"],

        "causal_model_retrained": False,

        "evaluation_mode":
            "Matched synthetic intervention benchmark"
    }

    with open(
        ARTIFACT_DIR
        / "baseline_comparison_metrics.json",
        "w"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4,
            allow_nan=False
        )

    print("\nPREDICTION ERROR COMPARISON")
    print("=" * 70)

    print(
        errors.round(4).to_string(
            index=False
        )
    )

    print("\nINTERVENTION DECISION COMPARISON")
    print("=" * 70)

    print(
        decision_summary.round(4).to_string(
            index=False
        )
    )

    print("\nSCENARIO EFFECT ERROR COMPARISON")
    print("=" * 70)

    print(
        scenario_summary.round(4).to_string()
    )

    print("\n" + "=" * 70)
    print("COMPARATIVE SCIENTIFIC EVALUATION COMPLETED")
    print("=" * 70)

    print(
        f"Artifacts saved in: {ARTIFACT_DIR}"
    )


if __name__ == "__main__":
    main()
