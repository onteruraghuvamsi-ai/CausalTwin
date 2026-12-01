
from pathlib import Path
import json

from intervention_engine import (
    load_model,
    simulate as twin_simulate
)

from simulator import simulate as oracle_simulate

from advanced_validation import (
    SCENARIOS,
    INTERVENTIONS,
    FORECAST_START,
    FORECAST_END,
    WARMUP,
    calculate_oracle_risk
)

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = ROOT / "artifacts"

CALIBRATION_SEEDS = [5101, 5102, 5103]
TEST_SEEDS = [6101, 6102, 6103]

N_PATHS = 128
TARGET_RISK = 40.0

DEFAULT_MARGIN = 10.0
EXTRA_CUSHION = 2.0

MIN_CALIBRATION_SEEDS = 2

OPERATIONAL_ACTIONS = {
    name: action
    for name, action in INTERVENTIONS.items()
    if name not in [
        "baseline",
        "suppress_alerts"
    ]
}


def collect_experiments(bundle, seeds, phase):

    rows = []

    total_cases = len(SCENARIOS) * len(seeds)
    completed = 0

    for scenario, events in SCENARIOS.items():

        for seed in seeds:

            completed += 1

            print(
                f"[{phase} {completed}/{total_cases}] "
                f"{scenario} | Seed={seed}",
                flush=True
            )

            baseline_data, _ = oracle_simulate(
                n=400,
                seed=seed,
                forced_events=events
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

            simulation_seed = 100000 + seed

            baseline = twin_simulate(
                bundle,
                history,
                future,
                interventions=[],
                n_paths=N_PATHS,
                seed=simulation_seed
            )

            baseline_supported = not bool(
                baseline["range_warnings"]
            )

            baseline_risk = float(
                baseline["probability_paths"]
                [:, WARMUP:].mean() * 100
            )

            oracle_baseline = calculate_oracle_risk(
                baseline_data
            )

            for name, action in (
                OPERATIONAL_ACTIONS.items()
            ):

                result = twin_simulate(
                    bundle,
                    history,
                    future,
                    interventions=[action],
                    n_paths=N_PATHS,
                    seed=simulation_seed
                )

                reference, _ = oracle_simulate(
                    n=400,
                    seed=seed,
                    forced_events=events,
                    intervention={
                        **action,
                        "start": FORECAST_START,
                        "end": FORECAST_END
                    }
                )

                path_risks = (
                    result["probability_paths"]
                    [:, WARMUP:]
                    .mean(axis=1) * 100
                )

                predicted_risk = float(
                    path_risks.mean()
                )

                risk_p90 = float(
                    np.quantile(path_risks, 0.90)
                )

                oracle_risk = calculate_oracle_risk(
                    reference
                )

                supported = (
                    baseline_supported
                    and not bool(
                        result["range_warnings"]
                    )
                )

                rows.append({
                    "phase": phase,
                    "scenario": scenario,
                    "seed": seed,
                    "intervention": name,

                    "baseline_risk_pct":
                        baseline_risk,

                    "oracle_baseline_risk_pct":
                        oracle_baseline,

                    "predicted_risk_pct":
                        predicted_risk,

                    "risk_p90_pct":
                        risk_p90,

                    "oracle_risk_pct":
                        oracle_risk,

                    "underprediction_pp":
                        oracle_risk - predicted_risk,

                    "p90_shortfall_pp":
                        oracle_risk - risk_p90,

                    "training_support_passed":
                        supported
                })

    return pd.DataFrame(rows)


def calibrate_margins(calibration):

    margins = {}

    for scenario in SCENARIOS:

        margins[scenario] = {}

        for action in OPERATIONAL_ACTIONS:

            frame = calibration[
                (calibration["scenario"] == scenario)
                & (
                    calibration["intervention"]
                    == action
                )
                & calibration["training_support_passed"]
            ]

            seed_count = int(
                frame["seed"].nunique()
            )

            if seed_count < MIN_CALIBRATION_SEEDS:

                margins[scenario][action] = {
                    "status":
                        "insufficient_evidence",

                    "calibration_seeds":
                        seed_count,

                    "margin_pp": None
                }

                continue

            maximum_shortfall = max(
                0.0,
                float(
                    frame["p90_shortfall_pp"].max()
                )
            )

            adaptive_margin = max(
                DEFAULT_MARGIN,
                maximum_shortfall + EXTRA_CUSHION
            )

            margins[scenario][action] = {
                "status": "available",

                "calibration_seeds":
                    seed_count,

                "maximum_observed_shortfall_pp":
                    maximum_shortfall,

                "margin_pp":
                    float(adaptive_margin)
            }

    return margins


def reliability_decision(
    scenario,
    intervention,
    risk_p90,
    supported,
    margins,
    target_risk=TARGET_RISK
):

    if not supported:

        return {
            "accepted": False,
            "status": "unsupported_inputs",
            "adaptive_margin_pp": None,
            "guarded_risk_pct": None
        }

    evidence = margins.get(
        scenario, {}
    ).get(intervention)

    if (
        evidence is None
        or evidence["status"] != "available"
    ):

        return {
            "accepted": False,
            "status": "insufficient_evidence",
            "adaptive_margin_pp": None,
            "guarded_risk_pct": None
        }

    margin = evidence["margin_pp"]

    guarded_risk = min(
        100.0,
        risk_p90 + margin
    )

    accepted = guarded_risk <= target_risk

    return {
        "accepted": bool(accepted),

        "status": (
            "target_satisfied"
            if accepted
            else "human_review_required"
        ),

        "adaptive_margin_pp": float(margin),

        "guarded_risk_pct": float(guarded_risk)
    }


def evaluate_guard(test, margins):

    rows = []

    for row in test.to_dict(
        orient="records"
    ):

        original_risk = min(
            100.0,
            row["risk_p90_pct"]
            + DEFAULT_MARGIN
        )

        original_accepted = bool(
            row["training_support_passed"]
            and original_risk <= TARGET_RISK
        )

        guarded = reliability_decision(
            scenario=row["scenario"],
            intervention=row["intervention"],
            risk_p90=row["risk_p90_pct"],
            supported=row["training_support_passed"],
            margins=margins
        )

        reference_safe = (
            row["oracle_risk_pct"]
            <= TARGET_RISK
        )

        rows.append({
            **row,

            "original_conservative_risk_pct":
                original_risk,

            "original_accepted":
                original_accepted,

            "guarded_accepted":
                guarded["accepted"],

            "guarded_status":
                guarded["status"],

            "adaptive_margin_pp":
                guarded["adaptive_margin_pp"],

            "guarded_risk_pct":
                guarded["guarded_risk_pct"],

            "oracle_target_satisfied":
                reference_safe,

            "original_false_safe": bool(
                original_accepted
                and not reference_safe
            ),

            "guarded_false_safe": bool(
                guarded["accepted"]
                and not reference_safe
            ),

            "safe_action_blocked_by_guard": bool(
                original_accepted
                and not guarded["accepted"]
                and reference_safe
            )
        })

    return pd.DataFrame(rows)


def policy_metrics(frame, policy):

    accepted = int(
        frame[f"{policy}_accepted"].sum()
    )

    false_safe = int(
        frame[f"{policy}_false_safe"].sum()
    )

    correct_acceptances = accepted - false_safe

    supported_safe = int(
        (
            frame["training_support_passed"]
            & frame["oracle_target_satisfied"]
        ).sum()
    )

    return {
        "evaluated_actions": len(frame),

        "accepted_actions": accepted,

        "rejected_actions":
            len(frame) - accepted,

        "correct_acceptances":
            correct_acceptances,

        "false_safe_count": false_safe,

        "false_safe_rate_pct": (
            false_safe / accepted * 100
            if accepted
            else None
        ),

        "acceptance_coverage_pct":
            accepted / len(frame) * 100,

        "supported_reference_safe_actions":
            supported_safe,

        "supported_safe_action_recall_pct": (
            correct_acceptances
            / supported_safe * 100
            if supported_safe
            else None
        )
    }


def summarize_scenarios(results):

    rows = []

    for scenario, frame in results.groupby(
        "scenario"
    ):

        rows.append({
            "scenario": scenario,

            "evaluated_actions": len(frame),

            "original_accepted": int(
                frame["original_accepted"].sum()
            ),

            "guarded_accepted": int(
                frame["guarded_accepted"].sum()
            ),

            "original_false_safe": int(
                frame["original_false_safe"].sum()
            ),

            "guarded_false_safe": int(
                frame["guarded_false_safe"].sum()
            ),

            "safe_actions_blocked": int(
                frame[
                    "safe_action_blocked_by_guard"
                ].sum()
            )
        })

    return pd.DataFrame(rows)


def create_visualization(metrics):

    policies = [
        "Original safety policy",
        "Reliability-aware policy"
    ]

    original = metrics["original_policy"]
    guarded = metrics["guarded_policy"]

    correct = [
        original["correct_acceptances"],
        guarded["correct_acceptances"]
    ]

    false_safe = [
        original["false_safe_count"],
        guarded["false_safe_count"]
    ]

    rejected = [
        original["rejected_actions"],
        guarded["rejected_actions"]
    ]

    fig, ax = plt.subplots(
        figsize=(11, 7)
    )

    ax.bar(
        policies,
        correct,
        label="Correct acceptances",
        color="#14b8a6"
    )

    ax.bar(
        policies,
        false_safe,
        bottom=correct,
        label="False-safe acceptances",
        color="#ef4444"
    )

    ax.bar(
        policies,
        rejected,
        bottom=np.array(correct) + np.array(false_safe),
        label="Rejected or unsupported",
        color="#94a3b8"
    )

    for container in ax.containers:

        labels = [
            str(int(bar.get_height()))
            if bar.get_height() > 0
            else ""
            for bar in container
        ]

        ax.bar_label(
            container,
            labels=labels,
            label_type="center"
        )

    ax.set_ylabel("Number of evaluated actions")

    ax.set_title(
        "CausalTwin - Reliability Guard Evaluation",
        fontsize=17,
        fontweight="bold"
    )

    ax.legend()
    ax.grid(axis="y", alpha=0.15)

    plt.tight_layout()

    plt.savefig(
        ARTIFACT_DIR / "reliability_comparison.png",
        dpi=200
    )

    plt.close()


def main():

    print("=" * 70)
    print("CAUSALTWIN - RELIABILITY-AWARE CAUSAL AI")
    print("=" * 70)

    bundle = load_model()

    print("\nPHASE 1 - ERROR MARGIN CALIBRATION")
    print("=" * 70)

    calibration = collect_experiments(
        bundle,
        CALIBRATION_SEEDS,
        "CALIBRATION"
    )

    margins = calibrate_margins(
        calibration
    )

    print("\nCALIBRATED RELIABILITY MARGINS")
    print("=" * 70)

    for scenario, actions in margins.items():

        print(f"\n{scenario}")

        for action, evidence in actions.items():

            margin = evidence["margin_pp"]

            description = (
                f"{margin:.2f} pp"
                if margin is not None
                else "INSUFFICIENT EVIDENCE"
            )

            print(
                f"  {action:24s}: "
                f"{description}"
            )

    print("\nPHASE 2 - INDEPENDENT GUARD EVALUATION")
    print("=" * 70)

    test = collect_experiments(
        bundle,
        TEST_SEEDS,
        "TEST"
    )

    results = evaluate_guard(
        test,
        margins
    )

    summary = summarize_scenarios(
        results
    )

    original = policy_metrics(
        results,
        "original"
    )

    guarded = policy_metrics(
        results,
        "guarded"
    )

    metrics = {
        "calibration_seeds":
            CALIBRATION_SEEDS,

        "test_seeds":
            TEST_SEEDS,

        "calibration_evaluations":
            len(calibration),

        "independent_test_evaluations":
            len(results),

        "risk_target_pct":
            TARGET_RISK,

        "default_margin_pp":
            DEFAULT_MARGIN,

        "extra_cushion_pp":
            EXTRA_CUSHION,

        "original_policy":
            original,

        "guarded_policy":
            guarded,

        "false_safe_predictions_prevented": (
            original["false_safe_count"]
            - guarded["false_safe_count"]
        ),

        "safe_actions_blocked_by_guard":
            int(
                results[
                    "safe_action_blocked_by_guard"
                ].sum()
            ),

        "structural_model_retrained":
            False
    }

    calibration.to_csv(
        ARTIFACT_DIR / "reliability_calibration.csv",
        index=False
    )

    results.to_csv(
        ARTIFACT_DIR / "reliability_test_results.csv",
        index=False
    )

    summary.to_csv(
        ARTIFACT_DIR / "reliability_scenario_summary.csv",
        index=False
    )

    with open(
        ARTIFACT_DIR / "reliability_margins.json",
        "w"
    ) as file:

        json.dump(
            margins,
            file,
            indent=4,
            allow_nan=False
        )

    with open(
        ARTIFACT_DIR / "reliability_metrics.json",
        "w"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4,
            allow_nan=False
        )

    create_visualization(metrics)

    print("\nSCENARIO RELIABILITY COMPARISON")
    print("=" * 70)

    print(
        summary.to_string(index=False)
    )

    print("\nFINAL RELIABILITY EVALUATION")
    print("=" * 70)

    for name, values in [
        ("Original policy", original),
        ("Reliability-aware policy", guarded)
    ]:

        print(f"\n{name}")

        for key, value in values.items():

            if isinstance(value, float):

                print(
                    f"{key:40s}: {value:.4f}"
                )

            else:

                print(
                    f"{key:40s}: {value}"
                )

    print(
        "\nFalse-safe predictions prevented:",
        metrics[
            "false_safe_predictions_prevented"
        ]
    )

    print(
        "Safe actions blocked by guard:",
        metrics[
            "safe_actions_blocked_by_guard"
        ]
    )

    print("\n" + "=" * 70)
    print("RELIABILITY ENGINE EVALUATION COMPLETED")
    print("=" * 70)

    print(f"Artifacts saved in: {ARTIFACT_DIR}")


if __name__ == "__main__":
    main()
