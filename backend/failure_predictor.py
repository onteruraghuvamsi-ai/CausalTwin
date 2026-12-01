
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ARTIFACT_DIR = ROOT / "artifacts"

ARTIFACT_DIR.mkdir(exist_ok=True)

BASE_FEATURES = [
    "request_rate",
    "cpu_capacity",
    "db_capacity",
    "cpu_usage",
    "memory_usage",
    "db_utilization",
    "network_latency",
    "response_time",
    "timeout_rate"
]

LAGS = [1, 2, 3]


def load_dataset():

    df = pd.read_csv(
        DATA_DIR / "cloud_metrics.csv",
        parse_dates=["timestamp"]
    )

    df = df.sort_values("timestamp").reset_index(drop=True)

    print("\nDATASET OVERVIEW")
    print("-" * 55)

    print(f"Total records : {len(df)}")
    print(f"Normal records: {(df['service_failure'] == 0).sum()}")
    print(f"Failures      : {(df['service_failure'] == 1).sum()}")

    print(
        f"Failure rate  : "
        f"{df['service_failure'].mean() * 100:.2f}%"
    )

    return df


def create_features(df):

    features = pd.DataFrame(index=df.index)

    for column in BASE_FEATURES:

        for lag in LAGS:

            features[f"{column}_lag_{lag}"] = (
                df[column].shift(lag)
            )

    features["target"] = df["service_failure"]
    features["timestamp"] = df["timestamp"]

    features = features.dropna().reset_index(drop=True)

    return features


def split_dataset(df):

    n = len(df)

    train_end = int(n * 0.70)
    validation_end = int(n * 0.85)

    train = df.iloc[:train_end]
    validation = df.iloc[train_end:validation_end]
    test = df.iloc[validation_end:]

    feature_names = [
        column for column in df.columns
        if column not in ["target", "timestamp"]
    ]

    X_train = train[feature_names]
    y_train = train["target"]

    X_val = validation[feature_names]
    y_val = validation["target"]

    X_test = test[feature_names]
    y_test = test["target"]

    print("\nCHRONOLOGICAL DATA SPLIT")
    print("-" * 55)

    print(f"Training records   : {len(train)}")
    print(f"Validation records : {len(validation)}")
    print(f"Testing records    : {len(test)}")
    print(f"Total features     : {len(feature_names)}")

    return (
        X_train, y_train,
        X_val, y_val,
        X_test, y_test,
        feature_names,
        test["timestamp"]
    )


def train_model(X_train, y_train):

    print("\nTRAINING RANDOM FOREST MODEL")
    print("-" * 55)

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=15,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    print("Model training completed successfully!")

    return model


def find_best_threshold(y_val, probabilities):

    best_threshold = 0.5
    best_f1 = -1

    for threshold in np.arange(0.05, 0.96, 0.01):

        predictions = (
            probabilities >= threshold
        ).astype(int)

        score = f1_score(
            y_val,
            predictions,
            zero_division=0
        )

        if score > best_f1:

            best_f1 = score
            best_threshold = float(threshold)

    return round(best_threshold, 2)


def evaluate_model(y_test, probabilities, threshold):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    metrics = {
        "accuracy": float(
            accuracy_score(y_test, predictions)
        ),
        "precision": float(
            precision_score(
                y_test, predictions, zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                y_test, predictions, zero_division=0
            )
        ),
        "f1_score": float(
            f1_score(
                y_test, predictions, zero_division=0
            )
        ),
        "roc_auc": float(
            roc_auc_score(y_test, probabilities)
        ),
        "average_precision": float(
            average_precision_score(
                y_test, probabilities
            )
        ),
        "brier_score": float(
            brier_score_loss(y_test, probabilities)
        ),
        "decision_threshold": threshold
    }

    matrix = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    )

    metrics["confusion_matrix"] = matrix.tolist()

    print("\nMODEL PERFORMANCE")
    print("=" * 55)

    for name, value in metrics.items():

        if isinstance(value, float):
            print(f"{name:22s}: {value:.4f}")

    print("\nCONFUSION MATRIX")
    print(matrix)

    return metrics, predictions


def save_feature_importance(model, feature_names):

    importance = pd.DataFrame({
        "feature": feature_names,
        "importance": model.feature_importances_
    })

    importance = importance.sort_values(
        "importance", ascending=False
    )

    importance.to_csv(
        ARTIFACT_DIR / "feature_importance.csv",
        index=False
    )

    print("\nTOP 10 PREDICTIVE FEATURES")
    print("=" * 55)

    print(importance.head(10).to_string(index=False))

    return importance


def main():

    print("=" * 55)
    print("CAUSALTWIN - FAILURE PREDICTION ENGINE")
    print("=" * 55)

    df = load_dataset()

    feature_data = create_features(df)

    (
        X_train, y_train,
        X_val, y_val,
        X_test, y_test,
        feature_names,
        timestamps
    ) = split_dataset(feature_data)

    model = train_model(X_train, y_train)

    validation_probabilities = (
        model.predict_proba(X_val)[:, 1]
    )

    threshold = find_best_threshold(
        y_val,
        validation_probabilities
    )

    probabilities = model.predict_proba(X_test)[:, 1]

    metrics, predictions = evaluate_model(
        y_test,
        probabilities,
        threshold
    )

    # Compare against a constant historical-risk baseline.
    baseline_probabilities = np.full(
        len(y_test), y_train.mean()
    )

    metrics["baseline_brier_score"] = float(
        brier_score_loss(
            y_test,
            baseline_probabilities
        )
    )

    print("\nBASELINE COMPARISON")
    print("-" * 55)

    print(
        "Baseline Brier score:",
        round(metrics["baseline_brier_score"], 4)
    )

    print(
        "Model Brier score   :",
        round(metrics["brier_score"], 4)
    )

    save_feature_importance(model, feature_names)

    joblib.dump(
        {
            "model": model,
            "feature_names": feature_names,
            "threshold": threshold,
            "lags": LAGS
        },
        ARTIFACT_DIR / "failure_model.pkl"
    )

    with open(
        ARTIFACT_DIR / "model_metrics.json", "w"
    ) as file:

        json.dump(metrics, file, indent=4)

    results = pd.DataFrame({
        "timestamp": timestamps.to_numpy(),
        "actual_failure": y_test.to_numpy(),
        "predicted_failure": predictions,
        "failure_probability": probabilities
    })

    results.to_csv(
        ARTIFACT_DIR / "test_predictions.csv",
        index=False
    )

    print("\n" + "=" * 55)
    print("FAILURE PREDICTION ENGINE READY")
    print("=" * 55)

    print(f"Artifacts saved in: {ARTIFACT_DIR}")


if __name__ == "__main__":
    main()
