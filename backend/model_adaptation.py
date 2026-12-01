
from pathlib import Path
import json
import hashlib
import re

import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

from intervention_engine import load_model

from simulator import simulate as oracle_simulate

from mechanism_drift import (
    N,
    generate_matched_streams,
    calculate_drift_scores,
    detect_drift
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
ARTIFACT_DIR = ROOT / "artifacts"

ADAPTATION_SEEDS = [9201, 9202, 9203]

VALIDATION_SEEDS = [
    9301, 9302, 9303, 9304
]

AUDIT_SEEDS = [
    9401, 9402, 9403, 9404
]

MIN_POST_ALERT_RECORDS = 250

MIN_RELATIVE_IMPROVEMENT = 0.05

MAX_CASE_DEGRADATION = 0.01

ORIGINAL_FEATURES = [
    "network_latency_lag_2",
    "response_time_lag_1",
    "timeout_rate_lag_1"
]

CANDIDATE_FEATURES = [
    *ORIGINAL_FEATURES,
    "db_utilization_lag_1"
]


def read_json(filename):

    with open(
        ARTIFACT_DIR / filename,
        encoding="utf-8"
    ) as file:

        return json.load(file)


def model_fingerprint():

    path = (
        ARTIFACT_DIR
        / "structural_causal_model.pkl"
    )

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def create_features(data):

    return pd.DataFrame({
        "network_latency_lag_2":
            data["network_latency"].shift(2),

        "response_time_lag_1":
            data["response_time"].shift(1),

        "timeout_rate_lag_1":
            data["timeout_rate"].shift(1),

        "db_utilization_lag_1":
            data["db_utilization"].shift(1)
    })


def canonical_feature(name):

    name = str(name)

    for feature in ORIGINAL_FEATURES:

        variable, lag = feature.rsplit(
            "_lag_", 1
        )

        if (
            name.startswith(variable)
            and re.search(
                rf"{lag}$",
                name
            )
        ):

            return feature

    raise ValueError(
        f"Unrecognized original feature: {name}"
    )


def get_original_mechanism(bundle):

    mechanism = bundle["mechanisms"][
        "service_failure"
    ]

    scaler = None
    model = mechanism

    if isinstance(mechanism, dict):

        model = next(
            (
                mechanism[key]

                for key in [
                    "model",
                    "pipeline",
                    "estimator"
                ]

                if key in mechanism

                and hasattr(
                    mechanism[key],
                    "predict_proba"
                )
            ),
            None
        )

        scaler = mechanism.get("scaler")

    if model is None or not hasattr(
        model,
        "predict_proba"
    ):

        raise ValueError(
            "Original failure mechanism schema "
            "could not be recognized."
        )

    # A pipeline already handles preprocessing.

    if hasattr(model, "steps"):
        scaler = None

    feature_owner = (
        scaler
        if scaler is not None
        else model
    )

    names = getattr(
        feature_owner,
        "feature_names_in_",
        None
    )

    if names is None:

        names = ORIGINAL_FEATURES

        if isinstance(mechanism, dict):

            for key in [
                "feature_names",
                "feature_columns",
                "features"
            ]:

                values = mechanism.get(key)

                if isinstance(
                    values,
                    (list, tuple, np.ndarray)
                ) and all(
                    isinstance(value, str)
                    for value in values
                ):

                    names = list(values)
                    break

    names = list(names)

    canonical = [
        canonical_feature(name)
        for name in names
    ]

    if (
        len(canonical) != 3
        or set(canonical) != set(ORIGINAL_FEATURES)
    ):

        raise ValueError(
            "Original failure mechanism features "
            "do not match the expected V0 parents."
        )

    return {
        "model": model,
        "scaler": scaler,
        "feature_names": names,
        "canonical_features": canonical
    }


def original_predict(original, frame):

    X = frame[
        original["canonical_features"]
    ].copy()

    X.columns = original["feature_names"]

    model = original["model"]
    scaler = original["scaler"]

    if scaler is not None:

        if hasattr(
            scaler,
            "feature_names_in_"
        ):

            X = scaler.transform(X)

        else:

            X = scaler.transform(
                X.to_numpy()
            )

    elif not hasattr(
        model,
        "feature_names_in_"
    ):

        X = X.to_numpy()

    return model.predict_proba(X)[:, 1]


def verify_original_model(original):

    data = pd.read_csv(
        DATA_DIR / "cloud_metrics.csv"
    )

    data = data.sort_values(
        "timestamp"
    ).reset_index(drop=True)

    X = create_features(data).iloc[-3000:]

    y = data.loc[
        X.index,
        "service_failure"
    ].astype(int)

    predictions = original_predict(
        original,
        X
    )

    score = brier_score_loss(
        y,
        predictions
    )

    print(
        f"Reproduced V0 Brier score: {score:.6f}"
    )

    # Compatibility check against the previously
    # reported structural model test score.

    expected_score = 0.0486

    if abs(score - expected_score) > 0.005:

        raise ValueError(
            "Original model compatibility check "
            "failed. Stop adaptation and inspect "
            "the original mechanism preprocessing."
        )

    return float(score)


def first_alert(stream, threshold):

    scores = calculate_drift_scores(
        stream
    )

    monitored = detect_drift(
        scores,
        threshold
    )

    alerts = monitored[
        monitored["drift_alert"]
    ]

    if alerts.empty:
        return None

    return int(
        alerts["window_end"].iloc[0]
    )


def prepare_stream(seed, monitor, threshold):

    stable, drift, _ = generate_matched_streams(
        seed,
        monitor
    )

    raw, _ = oracle_simulate(
        n=N,
        seed=seed
    )

    raw = raw.reset_index(drop=True)

    features = create_features(raw)

    features["observation"] = features.index

    drift_frame = features.merge(
        drift[
            [
                "observation",
                "service_failure"
            ]
        ],

        on="observation",
        how="inner",
        validate="one_to_one"
    ).dropna()

    stable_alert = first_alert(
        stable,
        threshold
    )

    drift_alert = first_alert(
        drift,
        threshold
    )

    if drift_alert is None:

        post_alert = drift_frame.iloc[0:0]

    else:

        post_alert = drift_frame[
            drift_frame["observation"]
            > drift_alert
        ].copy()

    return {
        "seed": seed,

        "stable_false_alarm":
            stable_alert is not None,

        "detection_observation":
            drift_alert,

        "post_alert":
            post_alert
    }


def train_candidate(monitor, threshold):

    frames = []

    print("\nCANDIDATE ADAPTATION")
    print("=" * 65)

    for seed in ADAPTATION_SEEDS:

        stream = prepare_stream(
            seed,
            monitor,
            threshold
        )

        frame = stream["post_alert"]

        eligible = (
            not stream["stable_false_alarm"]

            and len(frame)
            >= MIN_POST_ALERT_RECORDS
        )

        print(
            f"Seed={seed} | "
            f"Alert={stream['detection_observation']} | "
            f"Records={len(frame)} | "
            f"Eligible={eligible}"
        )

        if eligible:
            frames.append(frame)

    if len(frames) != len(ADAPTATION_SEEDS):

        raise ValueError(
            "Insufficient reliable adaptation streams."
        )

    training = pd.concat(
        frames,
        ignore_index=True
    )

    X = training[CANDIDATE_FEATURES]

    y = training["service_failure"].astype(int)

    if y.nunique() != 2:

        raise ValueError(
            "Adaptation data must contain "
            "both normal and failure outcomes."
        )

    candidate = make_pipeline(
        StandardScaler(),

        LogisticRegression(
            C=1.0,
            max_iter=2000,
            random_state=42
        )
    )

    candidate.fit(X, y)

    print(
        f"Candidate training records: {len(X)}"
    )

    print("Candidate mechanism trained.")

    return candidate, len(training)


def safe_auc(y, probabilities):

    if y.nunique() < 2:
        return None

    return float(
        roc_auc_score(
            y,
            probabilities
        )
    )


def evaluate_candidate(
    original,
    candidate,
    monitor,
    threshold,
    seeds,
    phase
):

    rows = []

    print(f"\n{phase.upper()} EVALUATION")
    print("=" * 65)

    for seed in seeds:

        stream = prepare_stream(
            seed,
            monitor,
            threshold
        )

        frame = stream["post_alert"]

        row = {
            "phase": phase,

            "seed": seed,

            "detection_observation":
                stream["detection_observation"],

            "stable_false_alarm":
                stream["stable_false_alarm"],

            "evaluated_records":
                len(frame),

            "original_brier": None,

            "candidate_brier": None,

            "original_auc": None,

            "candidate_auc": None,

            "relative_improvement_pct":
                None
        }

        if len(frame) < MIN_POST_ALERT_RECORDS:

            rows.append(row)

            print(
                f"Seed={seed} | "
                "Insufficient post-alert evidence."
            )

            continue

        y = frame[
            "service_failure"
        ].astype(int)

        original_probabilities = original_predict(
            original,
            frame
        )

        candidate_probabilities = (
            candidate.predict_proba(
                frame[CANDIDATE_FEATURES]
            )[:, 1]
        )

        original_brier = float(
            brier_score_loss(
                y,
                original_probabilities
            )
        )

        candidate_brier = float(
            brier_score_loss(
                y,
                candidate_probabilities
            )
        )

        improvement = (
            (
                original_brier
                - candidate_brier
            )
            / max(original_brier, 1e-12)
            * 100
        )

        row.update({
            "original_brier":
                original_brier,

            "candidate_brier":
                candidate_brier,

            "original_auc":
                safe_auc(
                    y,
                    original_probabilities
                ),

            "candidate_auc":
                safe_auc(
                    y,
                    candidate_probabilities
                ),

            "relative_improvement_pct":
                float(improvement)
        })

        rows.append(row)

        print(
            f"Seed={seed} | "
            f"V0 Brier={original_brier:.5f} | "
            f"Candidate={candidate_brier:.5f} | "
            f"Improvement={improvement:.2f}%"
        )

    return pd.DataFrame(rows)


def evaluate_gate(results):

    valid = results.dropna(
        subset=[
            "original_brier",
            "candidate_brier"
        ]
    )

    complete = len(valid) == len(results)

    no_false_alarms = not bool(
        results["stable_false_alarm"].any()
    )

    if valid.empty:

        return {
            "passed": False,
            "reason": "No evaluable streams"
        }

    original_mean = float(
        valid["original_brier"].mean()
    )

    candidate_mean = float(
        valid["candidate_brier"].mean()
    )

    improvement = (
        original_mean - candidate_mean
    ) / max(original_mean, 1e-12)

    maximum_degradation = float(
        (
            valid["candidate_brier"]
            - valid["original_brier"]
        ).max()
    )

    checks = {
        "all_streams_evaluable":
            complete,

        "no_stable_false_alarms":
            no_false_alarms,

        "minimum_improvement_met":
            improvement >= MIN_RELATIVE_IMPROVEMENT,

        "case_degradation_limit_met":
            maximum_degradation
            <= MAX_CASE_DEGRADATION
    }

    return {
        "passed":
            all(checks.values()),

        "checks":
            checks,

        "evaluated_streams":
            len(valid),

        "original_mean_brier":
            original_mean,

        "candidate_mean_brier":
            candidate_mean,

        "relative_improvement_pct":
            float(improvement * 100),

        "maximum_case_degradation":
            maximum_degradation
    }


def create_visualization(results):

    valid = results.dropna(
        subset=[
            "original_brier",
            "candidate_brier"
        ]
    )

    if valid.empty:
        return

    x = np.arange(len(valid))

    labels = [
        f"{row.phase}\n{row.seed}"
        for row in valid.itertuples()
    ]

    fig, ax = plt.subplots(
        figsize=(13, 7)
    )

    first = ax.bar(
        x - 0.18,

        valid["original_brier"],

        0.36,

        label="Original model V0",

        color="#64748b"
    )

    second = ax.bar(
        x + 0.18,

        valid["candidate_brier"],

        0.36,

        label="Adapted candidate",

        color="#14b8a6"
    )

    ax.bar_label(
        first,
        fmt="%.3f",
        padding=3
    )

    ax.bar_label(
        second,
        fmt="%.3f",
        padding=3
    )

    ax.set_xticks(x)

    ax.set_xticklabels(labels)

    ax.set_ylabel(
        "Brier score (lower is better)"
    )

    ax.set_title(
        "CausalTwin - Structural Mechanism Adaptation",
        fontsize=17,
        fontweight="bold"
    )

    ax.grid(
        axis="y",
        alpha=0.2
    )

    ax.legend()

    ax.margins(y=0.15)

    plt.tight_layout()

    plt.savefig(
        ARTIFACT_DIR
        / "model_adaptation_comparison.png",

        dpi=200
    )

    plt.close()


def main():

    print("=" * 70)

    print(
        "CAUSALTWIN - SELF-ADAPTIVE CAUSAL DIGITAL TWIN"
    )

    print("=" * 70)

    original_hash = model_fingerprint()

    bundle = load_model()

    original = get_original_mechanism(
        bundle
    )

    original_test_brier = verify_original_model(
        original
    )

    monitor = joblib.load(
        ARTIFACT_DIR
        / "drift_reference_model.pkl"
    )

    drift_metrics = read_json(
        "mechanism_drift_metrics.json"
    )

    threshold = drift_metrics["threshold"]

    candidate, training_records = (
        train_candidate(
            monitor,
            threshold
        )
    )

    validation = evaluate_candidate(
        original,
        candidate,
        monitor,
        threshold,
        VALIDATION_SEEDS,
        "validation"
    )

    validation_gate = evaluate_gate(
        validation
    )

    # Freeze the candidate.
    # No tuning using audit results.

    audit = evaluate_candidate(
        original,
        candidate,
        monitor,
        threshold,
        AUDIT_SEEDS,
        "audit"
    )

    audit_gate = evaluate_gate(audit)

    approved = bool(
        validation_gate["passed"]

        and audit_gate["passed"]
    )

    original_preserved = (
        original_hash
        == model_fingerprint()
    )

    if not original_preserved:

        raise RuntimeError(
            "Original model artifact changed."
        )

    results = pd.concat(
        [validation, audit],
        ignore_index=True
    )

    metrics = {
        "original_model":
            "structural_model_v0",

        "original_test_brier":
            original_test_brier,

        "adapted_mechanism":
            "service_failure",

        "candidate_features":
            CANDIDATE_FEATURES,

        "candidate_training_records":
            training_records,

        "adaptation_seeds":
            ADAPTATION_SEEDS,

        "validation_seeds":
            VALIDATION_SEEDS,

        "audit_seeds":
            AUDIT_SEEDS,

        "validation_gate":
            validation_gate,

        "audit_gate":
            audit_gate,

        "candidate_approved_for_shadow_testing":
            approved,

        "original_model_preserved":
            original_preserved,

        "original_model_sha256":
            original_hash,

        "active_model_replaced":
            False,

        "intervention_validated":
            False,

        "data_mode":
            "controlled_synthetic_mechanism_drift"
    }

    results.to_csv(
        ARTIFACT_DIR
        / "model_adaptation_results.csv",

        index=False
    )

    joblib.dump(
        {
            "model":
                candidate,

            "features":
                CANDIDATE_FEATURES,

            "mechanism":
                "service_failure",

            "approved_for_shadow_testing":
                approved,

            "original_model_sha256":
                original_hash
        },

        ARTIFACT_DIR
        / "adaptation_candidate.pkl",

        compress=3
    )

    with open(
        ARTIFACT_DIR
        / "model_adaptation_metrics.json",

        "w",
        encoding="utf-8"

    ) as file:

        json.dump(
            metrics,

            file,

            indent=4,

            allow_nan=False
        )

    create_visualization(results)

    print("\nMODEL VALIDATION SUMMARY")
    print("=" * 70)

    print(
        results.round(5).to_string(
            index=False
        )
    )

    print("\nVALIDATION GATE")

    print(
        json.dumps(
            validation_gate,
            indent=4
        )
    )

    print("\nINDEPENDENT AUDIT GATE")

    print(
        json.dumps(
            audit_gate,
            indent=4
        )
    )

    print("\nFINAL ADAPTATION DECISION")
    print("=" * 70)

    print(
        "Candidate approved for shadow testing:",
        approved
    )

    print(
        "Original model preserved:",
        original_preserved
    )

    print("Active model replaced: False")

    print("Intervention validation: Pending")

    print("\n" + "=" * 70)

    print(
        "MODEL ADAPTATION EXPERIMENT COMPLETED"
    )

    print("=" * 70)


if __name__ == "__main__":
    main()
