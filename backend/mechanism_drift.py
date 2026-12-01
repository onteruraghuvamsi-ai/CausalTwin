
from pathlib import Path
import json

import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import HistGradientBoostingClassifier

from simulator import simulate as oracle_simulate

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
ARTIFACT_DIR = ROOT / "artifacts"

N = 6000
REFERENCE_SIZE = 2000

DRIFT_START = 3500
DRIFT_STRENGTH = 2.5

WINDOW_SIZE = 500
STEP_SIZE = 250
CONFIRMATION_WINDOWS = 2

CALIBRATION_SEEDS = [
    7101, 7102, 7103,
    7104, 7105, 7106
]

TEST_SEEDS = [
    8101, 8102, 8103, 8104
]

VARIABLES = [
    "request_rate",
    "cpu_capacity",
    "db_capacity",
    "network_latency",
    "cpu_usage",
    "memory_usage",
    "db_utilization",
    "response_time",
    "timeout_rate"
]


def create_features(data):

    features = {}

    for variable in VARIABLES:

        for lag in [1, 2]:

            features[f"{variable}_lag_{lag}"] = (
                data[variable].shift(lag)
            )

    return pd.DataFrame(features).iloc[2:]


def train_reference_model():

    data = pd.read_csv(
        DATA_DIR / "cloud_metrics.csv"
    )

    data = data.sort_values(
        "timestamp"
    ).reset_index(drop=True)

    train_end = int(len(data) * 0.70)

    training = data.iloc[:train_end].copy()

    X = create_features(training)

    y = training.loc[
        X.index, "service_failure"
    ].astype(int)

    model = HistGradientBoostingClassifier(
        max_iter=150,
        learning_rate=0.08,
        max_leaf_nodes=31,
        min_samples_leaf=40,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=42
    )

    model.fit(X, y)

    db_mean = float(
        training["db_utilization"].mean()
    )

    db_std = max(
        float(
            training["db_utilization"].std()
        ),
        1e-6
    )

    bundle = {
        "model": model,
        "db_mean": db_mean,
        "db_std": db_std,
        "training_records": train_end
    }

    joblib.dump(
        bundle,
        ARTIFACT_DIR
        / "drift_reference_model.pkl",
        compress=3
    )

    return bundle


def generate_matched_streams(seed, bundle):

    data, _ = oracle_simulate(
        n=N,
        seed=seed
    )

    data = data.reset_index(drop=True)

    probability = data[
        "failure_probability"
    ].to_numpy(dtype=float)

    probability = np.clip(
        probability,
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
            db_lag - bundle["db_mean"]
        ) / bundle["db_std"],
        -3,
        3
    )

    stable_probability = probability.copy()

    drift_probability = probability.copy()

    baseline_log_odds = np.log(
        probability / (1 - probability)
    )

    changed_log_odds = (
        baseline_log_odds[DRIFT_START:]
        + DRIFT_STRENGTH
        * db_standardized[DRIFT_START:]
    )

    changed_log_odds = np.clip(
        changed_log_odds,
        -35,
        35
    )

    drift_probability[DRIFT_START:] = (
        1 / (1 + np.exp(-changed_log_odds))
    )

    rng = np.random.default_rng(
        seed + 500000
    )

    common_random_numbers = rng.random(N)

    stable_outcomes = (
        common_random_numbers
        < stable_probability
    ).astype(int)

    drift_outcomes = (
        common_random_numbers
        < drift_probability
    ).astype(int)

    assert np.array_equal(
        stable_outcomes[:DRIFT_START],
        drift_outcomes[:DRIFT_START]
    )

    X = create_features(data)

    predictions = bundle["model"].predict_proba(
        X
    )[:, 1]

    common_data = pd.DataFrame({
        "observation": X.index.to_numpy(),

        "predicted_probability": predictions,

        "db_standardized":
            db_standardized[X.index]
    })

    stable = common_data.copy()

    stable["service_failure"] = (
        stable_outcomes[X.index]
    )

    drift = common_data.copy()

    drift["service_failure"] = (
        drift_outcomes[X.index]
    )

    oracle_change = float(
        np.mean(
            np.abs(
                drift_probability[DRIFT_START:]
                - stable_probability[DRIFT_START:]
            )
        ) * 100
    )

    return stable, drift, oracle_change


def calculate_monitoring_features(stream):

    residual = (
        stream["service_failure"].to_numpy()
        - stream[
            "predicted_probability"
        ].to_numpy()
    )

    db = stream[
        "db_standardized"
    ].to_numpy()

    conditional_residual = residual * db

    return np.column_stack([
        residual,
        conditional_residual
    ])


def calculate_drift_scores(stream):

    features = calculate_monitoring_features(
        stream
    )

    observations = stream[
        "observation"
    ].to_numpy()

    reference = features[
        observations < REFERENCE_SIZE
    ]

    reference_mean = reference.mean(axis=0)

    reference_variance = reference.var(
        axis=0,
        ddof=1
    )

    rows = []

    for end in range(
        REFERENCE_SIZE + WINDOW_SIZE,
        N + 1,
        STEP_SIZE
    ):

        start = end - WINDOW_SIZE

        window = features[
            (observations >= start)
            & (observations < end)
        ]

        if len(window) != WINDOW_SIZE:

            raise ValueError(
                "Unexpected monitoring window size."
            )

        window_mean = window.mean(axis=0)

        window_variance = window.var(
            axis=0,
            ddof=1
        )

        standard_error = np.sqrt(
            reference_variance / len(reference)
            + window_variance / len(window)
            + 1e-8
        )

        scores = np.abs(
            window_mean - reference_mean
        ) / standard_error

        rows.append({
            "window_start": start,
            "window_end": end - 1,

            "residual_mean_score":
                float(scores[0]),

            "conditional_residual_score":
                float(scores[1]),

            "drift_score":
                float(np.max(scores)),

            "observed_failure_rate_pct":
                float(
                    stream.loc[
                        (observations >= start)
                        & (observations < end),
                        "service_failure"
                    ].mean() * 100
                ),

            "predicted_failure_rate_pct":
                float(
                    stream.loc[
                        (observations >= start)
                        & (observations < end),
                        "predicted_probability"
                    ].mean() * 100
                )
        })

    return pd.DataFrame(rows)


def calibrate_threshold(bundle):

    frames = []

    maximum_scores = []

    print("\nSTABLE STREAM CALIBRATION")
    print("=" * 65)

    for seed in CALIBRATION_SEEDS:

        stable, _, _ = generate_matched_streams(
            seed,
            bundle
        )

        scores = calculate_drift_scores(stable)

        scores["seed"] = seed

        maximum = float(
            scores["drift_score"].max()
        )

        maximum_scores.append(maximum)

        frames.append(scores)

        print(
            f"Seed {seed} | "
            f"Maximum stable score: {maximum:.4f}"
        )

    threshold = max(maximum_scores) * 1.10

    calibration = pd.concat(
        frames,
        ignore_index=True
    )

    return threshold, calibration


def detect_drift(scores, threshold):

    result = scores.copy()

    consecutive = 0

    alerts = []

    streaks = []

    for score in result["drift_score"]:

        if score > threshold:

            consecutive += 1

        else:

            consecutive = 0

        alerts.append(
            consecutive == CONFIRMATION_WINDOWS
        )

        streaks.append(consecutive)

    result["threshold"] = threshold

    result["consecutive_exceedances"] = streaks

    result["drift_alert"] = alerts

    return result


def evaluate_test_cases(bundle, threshold):

    frames = []

    evaluations = []

    print("\nINDEPENDENT PAIRED DRIFT TESTS")
    print("=" * 65)

    for seed in TEST_SEEDS:

        stable, drift, oracle_change = (
            generate_matched_streams(
                seed,
                bundle
            )
        )

        stable_scores = detect_drift(
            calculate_drift_scores(stable),
            threshold
        )

        drift_scores = detect_drift(
            calculate_drift_scores(drift),
            threshold
        )

        stable_scores["seed"] = seed
        stable_scores["stream"] = "stable"

        drift_scores["seed"] = seed
        drift_scores["stream"] = "mechanism_drift"

        frames.extend([
            stable_scores,
            drift_scores
        ])

        stable_alerts = stable_scores[
            stable_scores["drift_alert"]
        ]

        early_alerts = drift_scores[
            drift_scores["drift_alert"]
            & (
                drift_scores["window_end"]
                < DRIFT_START
            )
        ]

        valid_alerts = drift_scores[
            drift_scores["drift_alert"]
            & (
                drift_scores["window_end"]
                >= DRIFT_START
            )
        ]

        detected = not valid_alerts.empty

        detection_time = (
            int(
                valid_alerts["window_end"].iloc[0]
            )
            if detected
            else None
        )

        delay = (
            detection_time - DRIFT_START
            if detected
            else None
        )

        row = {
            "seed": seed,

            "stable_false_alarm":
                not stable_alerts.empty,

            "stable_alert_count":
                int(len(stable_alerts)),

            "pre_drift_false_alarm":
                not early_alerts.empty,

            "mechanism_drift_detected":
                detected,

            "detection_observation":
                detection_time,

            "detection_delay_minutes":
                delay,

            "oracle_mean_probability_change_pp":
                oracle_change,

            "model_review_required":
                detected
        }

        evaluations.append(row)

        print(
            f"Seed={seed} | "
            f"Detected={detected} | "
            f"Delay={delay} | "
            f"Stable false alarm="
            f"{not stable_alerts.empty}",
            flush=True
        )

    return (
        pd.concat(frames, ignore_index=True),
        pd.DataFrame(evaluations)
    )


def create_visualization(results, threshold):

    seed = TEST_SEEDS[0]

    selected = results[
        results["seed"] == seed
    ]

    stable = selected[
        selected["stream"] == "stable"
    ]

    drift = selected[
        selected["stream"] == "mechanism_drift"
    ]

    fig, ax = plt.subplots(
        figsize=(13, 7)
    )

    ax.plot(
        stable["window_end"],
        stable["drift_score"],
        color="#64748b",
        linewidth=2,
        label="Stable control stream"
    )

    ax.plot(
        drift["window_end"],
        drift["drift_score"],
        color="#14b8a6",
        linewidth=2.5,
        label="Mechanism drift stream"
    )

    ax.axhline(
        threshold,
        color="#f59e0b",
        linestyle="--",
        linewidth=2,
        label="Calibrated alert threshold"
    )

    ax.axvline(
        DRIFT_START,
        color="#ef4444",
        linestyle="--",
        linewidth=2,
        label="Actual mechanism change"
    )

    alerts = drift[
        drift["drift_alert"]
    ]

    if not alerts.empty:

        ax.scatter(
            alerts["window_end"],
            alerts["drift_score"],
            marker="*",
            color="#dc2626",
            s=180,
            zorder=5,
            label="Confirmed drift alert"
        )

    ax.set_xlabel(
        "Observation (minutes)"
    )

    ax.set_ylabel(
        "Standardized residual drift score"
    )

    ax.set_title(
        "CausalTwin - Causal Mechanism Drift Detection",
        fontsize=17,
        fontweight="bold"
    )

    ax.grid(alpha=0.2)
    ax.legend()

    plt.tight_layout()

    plt.savefig(
        ARTIFACT_DIR
        / "mechanism_drift_detection.png",
        dpi=200
    )

    plt.close()


def main():

    print("=" * 70)
    print("CAUSALTWIN - CAUSAL MECHANISM DRIFT")
    print("=" * 70)

    bundle = train_reference_model()

    print(
        "\nReference training observations:",
        bundle["training_records"]
    )

    print(
        "Existing structural model retrained: NO"
    )

    threshold, calibration = (
        calibrate_threshold(bundle)
    )

    print(
        f"\nCalibrated threshold: {threshold:.4f}"
    )

    results, evaluations = (
        evaluate_test_cases(
            bundle,
            threshold
        )
    )

    delays = evaluations[
        "detection_delay_minutes"
    ].dropna()

    metrics = {
        "calibration_streams":
            len(CALIBRATION_SEEDS),

        "independent_paired_test_cases":
            len(TEST_SEEDS),

        "observations_per_stream": N,

        "actual_drift_observation":
            DRIFT_START,

        "drift_strength":
            DRIFT_STRENGTH,

        "threshold":
            float(threshold),

        "drift_detection_rate_pct":
            float(
                evaluations[
                    "mechanism_drift_detected"
                ].mean() * 100
            ),

        "stable_false_alarm_rate_pct":
            float(
                evaluations[
                    "stable_false_alarm"
                ].mean() * 100
            ),

        "pre_drift_false_alarm_rate_pct":
            float(
                evaluations[
                    "pre_drift_false_alarm"
                ].mean() * 100
            ),

        "mean_detection_delay_minutes": (
            float(delays.mean())
            if len(delays)
            else None
        ),

        "mean_oracle_probability_change_pp":
            float(
                evaluations[
                    "oracle_mean_probability_change_pp"
                ].mean()
            ),

        "structural_model_retrained":
            False,

        "automatic_graph_update":
            False,

        "validation_mode":
            "Controlled synthetic mechanism shift"
    }

    calibration.to_csv(
        ARTIFACT_DIR
        / "mechanism_drift_calibration.csv",
        index=False
    )

    results.to_csv(
        ARTIFACT_DIR
        / "mechanism_drift_scores.csv",
        index=False
    )

    evaluations.to_csv(
        ARTIFACT_DIR
        / "mechanism_drift_evaluation.csv",
        index=False
    )

    with open(
        ARTIFACT_DIR
        / "mechanism_drift_metrics.json",
        "w"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4,
            allow_nan=False
        )

    create_visualization(
        results,
        threshold
    )

    print("\nDRIFT DETECTION SUMMARY")
    print("=" * 70)

    print(
        evaluations.round(4).to_string(
            index=False
        )
    )

    print("\nSCIENTIFIC EVALUATION")
    print("=" * 70)

    for key, value in metrics.items():

        if isinstance(value, float):

            print(f"{key:42s}: {value:.4f}")

        else:

            print(f"{key:42s}: {value}")

    print("\n" + "=" * 70)
    print("MECHANISM DRIFT EVALUATION COMPLETED")
    print("=" * 70)

    print(f"Artifacts saved in: {ARTIFACT_DIR}")


if __name__ == "__main__":
    main()
