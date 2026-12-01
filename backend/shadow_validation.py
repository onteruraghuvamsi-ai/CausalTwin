
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from simulator import simulate as oracle_simulate
from intervention_engine import load_model

from model_adaptation import (
    create_features,
    get_original_mechanism,
    original_predict,
    model_fingerprint,
    CANDIDATE_FEATURES
)

from advanced_validation import (
    SCENARIOS,
    FORECAST_START,
    FORECAST_END,
    WARMUP
)

from reliability_engine import OPERATIONAL_ACTIONS
from mechanism_drift import DRIFT_STRENGTH

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = ROOT / "artifacts"

TEST_SEEDS = [9501, 9502, 9503, 9504]

RISK_TARGET = 40.0
MIN_EFFECT_IMPROVEMENT = 5.0
MAX_SCENARIO_DEGRADATION = 5.0


def read_json(filename):

    with open(
        ARTIFACT_DIR / filename,
        encoding="utf-8"
    ) as file:

        return json.load(file)


def reference_drift_probability(data, monitor):

    probability = np.clip(
        data["failure_probability"]
        .to_numpy(dtype=float),
        1e-8,
        1 - 1e-8
    )

    db_lag = (
        data["db_utilization"]
        .shift(1)
        .fillna(data["db_utilization"].iloc[0])
        .to_numpy(dtype=float)
    )

    db_standardized = np.clip(
        (
            db_lag - monitor["db_mean"]
        ) / monitor["db_std"],
        -3,
        3
    )

    log_odds = np.log(
        probability / (1 - probability)
    )

    changed_log_odds = np.clip(
        log_odds
        + DRIFT_STRENGTH * db_standardized,
        -35,
        35
    )

    return 1 / (
        1 + np.exp(-changed_log_odds)
    )


def score_trajectory(
    data,
    original,
    candidate,
    monitor
):

    features = create_features(data)

    start = FORECAST_START + WARMUP
    end = FORECAST_END

    frame = features.iloc[start:end]

    reference = reference_drift_probability(
        data,
        monitor
    )[start:end]

    original_probabilities = original_predict(
        original,
        frame
    )

    candidate_probabilities = (
        candidate.predict_proba(
            frame[CANDIDATE_FEATURES]
        )[:, 1]
    )

    return {
        "oracle_risk_pct":
            float(reference.mean() * 100),

        "original_risk_pct":
            float(
                original_probabilities.mean() * 100
            ),

        "candidate_risk_pct":
            float(
                candidate_probabilities.mean() * 100
            )
    }


def evaluate_case(
    scenario,
    events,
    seed,
    original,
    candidate,
    monitor
):

    baseline_data, _ = oracle_simulate(
        n=400,
        seed=seed,
        forced_events=events
    )

    baseline = score_trajectory(
        baseline_data,
        original,
        candidate,
        monitor
    )

    rows = []

    actions = {
        "baseline": None,
        **OPERATIONAL_ACTIONS
    }

    for name, action in actions.items():

        if action is None:

            data = baseline_data

        else:

            data, _ = oracle_simulate(
                n=400,
                seed=seed,
                forced_events=events,

                intervention={
                    **action,
                    "start": FORECAST_START,
                    "end": FORECAST_END
                }
            )

            # Verify that the intervention does
            # not alter its preceding history.

            variables = [
                "request_rate",
                "cpu_capacity",
                "db_capacity",
                "network_latency",
                "db_utilization",
                "response_time",
                "timeout_rate"
            ]

            np.testing.assert_allclose(
                baseline_data[variables]
                .iloc[:FORECAST_START]
                .to_numpy(),

                data[variables]
                .iloc[:FORECAST_START]
                .to_numpy(),

                rtol=0,
                atol=1e-8
            )

            variable = action["variable"]

            before = baseline_data[variable].iloc[
                FORECAST_START:FORECAST_END
            ]

            after = data[variable].iloc[
                FORECAST_START:FORECAST_END
            ]

            if np.allclose(before, after):

                raise RuntimeError(
                    f"Intervention had no input "
                    f"change: {name}"
                )

        risks = score_trajectory(
            data,
            original,
            candidate,
            monitor
        )

        row = {
            "scenario": scenario,
            "seed": seed,
            "intervention": name,
            **risks
        }

        oracle_effect = (
            baseline["oracle_risk_pct"]
            - risks["oracle_risk_pct"]
        )

        row["oracle_effect_pp"] = oracle_effect

        for model in ["original", "candidate"]:

            risk_column = f"{model}_risk_pct"

            effect = (
                baseline[risk_column]
                - risks[risk_column]
            )

            row[f"{model}_effect_pp"] = effect

            row[f"{model}_effect_error_pp"] = abs(
                effect - oracle_effect
            )

            row[f"{model}_risk_error_pp"] = abs(
                risks[risk_column]
                - risks["oracle_risk_pct"]
            )

            row[f"{model}_false_safe"] = bool(
                risks[risk_column] <= RISK_TARGET
                and risks["oracle_risk_pct"]
                > RISK_TARGET
            )

        rows.append(row)

    return pd.DataFrame(rows)


def evaluate_action_rankings(results):

    rows = []

    for (scenario, seed), frame in results.groupby(
        ["scenario", "seed"]
    ):

        oracle_best = frame.loc[
            frame["oracle_risk_pct"].idxmin()
        ]

        for model in ["original", "candidate"]:

            selected = frame.loc[
                frame[f"{model}_risk_pct"].idxmin()
            ]

            regret = max(
                0.0,
                float(
                    selected["oracle_risk_pct"]
                    - oracle_best["oracle_risk_pct"]
                )
            )

            rows.append({
                "scenario": scenario,
                "seed": int(seed),
                "model": model,

                "selected_action":
                    selected["intervention"],

                "oracle_best":
                    oracle_best["intervention"],

                "regret_pp": regret,

                "exact_match": bool(
                    selected["intervention"]
                    == oracle_best["intervention"]
                )
            })

    return pd.DataFrame(rows)


def create_visualization(summary):

    x = np.arange(len(summary))
    width = 0.36

    fig, ax = plt.subplots(
        figsize=(14, 7)
    )

    first = ax.bar(
        x - width / 2,
        summary["original_effect_error_pp"],
        width,
        label="Original model V0",
        color="#64748b"
    )

    second = ax.bar(
        x + width / 2,
        summary["candidate_effect_error_pp"],
        width,
        label="Adapted candidate",
        color="#14b8a6"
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

    ax.set_xticklabels([
        name.replace("_", "\n")
        for name in summary.index
    ])

    ax.set_ylabel(
        "Mean intervention effect error (pp)"
    )

    ax.set_title(
        "CausalTwin - Shadow Intervention Validation",
        fontsize=17,
        fontweight="bold"
    )

    ax.grid(axis="y", alpha=0.2)
    ax.legend()
    ax.margins(y=0.15)

    plt.tight_layout()

    plt.savefig(
        ARTIFACT_DIR
        / "shadow_intervention_comparison.png",
        dpi=200
    )

    plt.close()


def main():

    print("=" * 70)
    print("CAUSALTWIN - SHADOW INTERVENTION VALIDATION")
    print("=" * 70)

    original_hash = model_fingerprint()

    adaptation_metrics = read_json(
        "model_adaptation_metrics.json"
    )

    if not adaptation_metrics[
        "candidate_approved_for_shadow_testing"
    ]:

        raise RuntimeError(
            "Candidate has not passed adaptation gates."
        )

    candidate_bundle = joblib.load(
        ARTIFACT_DIR / "adaptation_candidate.pkl"
    )

    if not candidate_bundle[
        "approved_for_shadow_testing"
    ]:

        raise RuntimeError(
            "Candidate artifact is not approved."
        )

    if (
        candidate_bundle["original_model_sha256"]
        != original_hash
    ):

        raise RuntimeError(
            "Original model fingerprint mismatch."
        )

    if (
        candidate_bundle["features"]
        != CANDIDATE_FEATURES
    ):

        raise RuntimeError(
            "Candidate feature mismatch."
        )

    candidate = candidate_bundle["model"]

    original = get_original_mechanism(
        load_model()
    )

    monitor = joblib.load(
        ARTIFACT_DIR / "drift_reference_model.pkl"
    )

    frames = []

    total_cases = len(SCENARIOS) * len(TEST_SEEDS)

    completed = 0

    print(f"\nIncident cases: {total_cases}")
    print("Model retraining: DISABLED")
    print("Active model replacement: DISABLED")

    print("\nRUNNING SHADOW EXPERIMENTS")
    print("=" * 70)

    for scenario, events in SCENARIOS.items():

        for seed in TEST_SEEDS:

            completed += 1

            print(
                f"[{completed}/{total_cases}] "
                f"{scenario} | Seed={seed}",
                flush=True
            )

            frame = evaluate_case(
                scenario,
                events,
                seed,
                original,
                candidate,
                monitor
            )

            frames.append(frame)

    results = pd.concat(
        frames,
        ignore_index=True
    )

    operational = results[
        results["intervention"] != "baseline"
    ].copy()

    rankings = evaluate_action_rankings(
        results
    )

    summary = operational.groupby(
        "scenario"
    ).agg(
        original_effect_error_pp=(
            "original_effect_error_pp",
            "mean"
        ),

        candidate_effect_error_pp=(
            "candidate_effect_error_pp",
            "mean"
        ),

        original_risk_error_pp=(
            "original_risk_error_pp",
            "mean"
        ),

        candidate_risk_error_pp=(
            "candidate_risk_error_pp",
            "mean"
        )
    )

    original_error = float(
        operational[
            "original_effect_error_pp"
        ].mean()
    )

    candidate_error = float(
        operational[
            "candidate_effect_error_pp"
        ].mean()
    )

    improvement = (
        1 - candidate_error
        / max(original_error, 1e-12)
    ) * 100

    scenario_degradation = float(
        (
            summary["candidate_effect_error_pp"]
            - summary["original_effect_error_pp"]
        ).max()
    )

    original_risk_error = float(
        operational[
            "original_risk_error_pp"
        ].mean()
    )

    candidate_risk_error = float(
        operational[
            "candidate_risk_error_pp"
        ].mean()
    )

    original_false_safe = int(
        operational["original_false_safe"].sum()
    )

    candidate_false_safe = int(
        operational["candidate_false_safe"].sum()
    )

    original_preserved = (
        original_hash == model_fingerprint()
    )

    checks = {
        "minimum_effect_improvement_met":
            bool(
                original_error > 1e-12
                and improvement
                >= MIN_EFFECT_IMPROVEMENT
            ),

        "scenario_degradation_limit_met":
            bool(
                scenario_degradation
                <= MAX_SCENARIO_DEGRADATION
            ),

        "mean_risk_error_not_increased":
            bool(
                candidate_risk_error
                <= original_risk_error
            ),

        "false_safe_count_not_increased":
            candidate_false_safe
            <= original_false_safe,

        "original_model_preserved":
            original_preserved
    }

    passed = all(checks.values())

    metrics = {
        "incident_cases": total_cases,

        "total_evaluations": len(results),

        "operational_intervention_evaluations":
            len(operational),

        "original_effect_error_pp":
            original_error,

        "candidate_effect_error_pp":
            candidate_error,

        "relative_effect_error_improvement_pct":
            float(improvement),

        "original_risk_error_pp":
            original_risk_error,

        "candidate_risk_error_pp":
            candidate_risk_error,

        "maximum_scenario_degradation_pp":
            scenario_degradation,

        "original_false_safe_count":
            original_false_safe,

        "candidate_false_safe_count":
            candidate_false_safe,

        "original_mean_action_regret_pp":
            float(
                rankings.loc[
                    rankings["model"] == "original",
                    "regret_pp"
                ].mean()
            ),

        "candidate_mean_action_regret_pp":
            float(
                rankings.loc[
                    rankings["model"] == "candidate",
                    "regret_pp"
                ].mean()
            ),

        "approval_checks": checks,

        "shadow_validation_passed": passed,

        "original_model_preserved":
            original_preserved,

        "active_model_replaced": False,

        "full_rollout_validated": False,

        "validation_mode":
            "Conditional intervention trajectory scoring"
    }

    results.to_csv(
        ARTIFACT_DIR
        / "shadow_intervention_results.csv",
        index=False
    )

    summary.to_csv(
        ARTIFACT_DIR
        / "shadow_scenario_summary.csv"
    )

    rankings.to_csv(
        ARTIFACT_DIR
        / "shadow_action_rankings.csv",
        index=False
    )

    with open(
        ARTIFACT_DIR
        / "shadow_validation_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4,
            allow_nan=False
        )

    create_visualization(summary)

    print("\nSCENARIO PERFORMANCE")
    print("=" * 70)

    print(
        summary.round(4).to_string()
    )

    print("\nFINAL SHADOW VALIDATION")
    print("=" * 70)

    print(
        json.dumps(metrics, indent=4)
    )

    print("\n" + "=" * 70)

    print(
        "SHADOW VALIDATION EXPERIMENT COMPLETED"
    )

    print("=" * 70)

    print(f"Artifacts saved in: {ARTIFACT_DIR}")


if __name__ == "__main__":
    main()
