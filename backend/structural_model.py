
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
    brier_score_loss
)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ARTIFACT_DIR = ROOT / "artifacts"

ARTIFACT_DIR.mkdir(exist_ok=True)

EXTERNAL_INPUTS = [
    "request_rate",
    "cpu_capacity",
    "db_capacity",
    "network_latency"
]

PERCENTAGE_VARIABLES = {
    "cpu_usage",
    "memory_usage",
    "db_utilization",
    "timeout_rate",
    "alert_score"
}

RATIO_MECHANISMS = {
    "cpu_usage": "cpu_capacity",
    "db_utilization": "db_capacity"
}


def load_inputs():

    df = pd.read_csv(
        DATA_DIR / "cloud_metrics.csv",
        parse_dates=["timestamp"]
    )

    df = df.sort_values("timestamp").reset_index(drop=True)

    with open(
        ARTIFACT_DIR / "refined_causal_graph.json"
    ) as file:

        graph = json.load(file)

    return df, graph


def extract_parents(graph):

    parents = {
        node: []
        for node in graph["nodes"]
    }

    for edge in graph["edges"]:

        source = edge["source"]
        target = edge["target"]
        lag = int(edge["lag"])

        if lag < 1:
            continue

        if target in EXTERNAL_INPUTS:
            continue

        parents[target].append(
            (source, lag)
        )

    for node in parents:

        parents[node] = sorted(
            set(parents[node])
        )

    return parents


def build_terms(target, parents):

    terms = [
        (source, lag, None)
        for source, lag in parents
    ]

    # Domain-informed feature engineering:
    # utilization depends on demand relative to capacity.

    capacity = RATIO_MECHANISMS.get(target)

    if capacity:

        required = {
            ("request_rate", 1),
            (capacity, 1)
        }

        if required.issubset(set(parents)):

            terms = [
                term for term in terms
                if (term[0], term[1]) not in required
            ]

            terms.append(
                ("request_rate", 1, capacity)
            )

    return terms


def make_features(get_value, terms):

    columns = []

    for source, lag, denominator in terms:

        values = np.asarray(
            get_value(source, lag),
            dtype=float
        )

        if denominator is not None:

            capacity = np.asarray(
                get_value(denominator, lag),
                dtype=float
            )

            values = values / np.maximum(
                capacity, 1e-6
            )

        columns.append(values)

    return np.column_stack(columns)


def design_matrix(df, rows, terms):

    def get_value(source, lag):

        return df[source].to_numpy()[
            rows - lag
        ]

    return make_features(
        get_value,
        terms
    )


def constrain_prediction(target, values):

    values = np.asarray(values, dtype=float)

    if target in PERCENTAGE_VARIABLES:

        return np.clip(values, 0, 100)

    if target == "response_time":

        return np.maximum(values, 10)

    if target == "service_failure":

        return np.clip(values, 0, 1)

    return values


def predict_mechanism(
    mechanism,
    X,
    target
):

    model = mechanism["model"]

    if target == "service_failure":

        predictions = model.predict_proba(X)[:, 1]

    else:

        predictions = model.predict(X)

    return constrain_prediction(
        target,
        predictions
    )


def fit_mechanism(
    df,
    target,
    parents,
    train_rows,
    validation_rows,
    test_rows
):

    terms = build_terms(
        target,
        parents
    )

    if not terms:

        raise ValueError(
            f"No discovered parents for {target}"
        )

    X_train = design_matrix(
        df, train_rows, terms
    )

    X_val = design_matrix(
        df, validation_rows, terms
    )

    X_test = design_matrix(
        df, test_rows, terms
    )

    y = df[target].to_numpy()

    y_train = y[train_rows]
    y_val = y[validation_rows]
    y_test = y[test_rows]

    if target == "service_failure":

        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=1000,
                random_state=42
            )
        )

    else:

        model = HistGradientBoostingRegressor(
            max_iter=150,
            learning_rate=0.08,
            max_leaf_nodes=31,
            min_samples_leaf=30,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=42
        )

    model.fit(
        X_train,
        y_train
    )

    mechanism = {
        "model": model,
        "parents": parents,
        "terms": terms,
        "type": (
            "classification"
            if target == "service_failure"
            else "regression"
        )
    }

    val_predictions = predict_mechanism(
        mechanism,
        X_val,
        target
    )

    test_predictions = predict_mechanism(
        mechanism,
        X_test,
        target
    )

    if target == "service_failure":

        metrics = {
            "roc_auc": float(
                roc_auc_score(
                    y_test,
                    test_predictions
                )
            ),
            "brier_score": float(
                brier_score_loss(
                    y_test,
                    test_predictions
                )
            )
        }

        residuals = None

    else:

        residuals = (
            y_val - val_predictions
        )

        metrics = {
            "mae": float(
                mean_absolute_error(
                    y_test,
                    test_predictions
                )
            ),
            "rmse": float(
                np.sqrt(
                    mean_squared_error(
                        y_test,
                        test_predictions
                    )
                )
            ),
            "r2_score": float(
                r2_score(
                    y_test,
                    test_predictions
                )
            ),
            "residual_std": float(
                np.std(residuals)
            )
        }

    return (
        mechanism,
        metrics,
        residuals,
        test_predictions
    )


def main():

    print("=" * 65)
    print("CAUSALTWIN - STRUCTURAL CAUSAL DIGITAL TWIN")
    print("=" * 65)

    df, graph = load_inputs()

    parents = extract_parents(graph)

    max_lag = max(
        int(edge["lag"])
        for edge in graph["edges"]
    )

    n = len(df)

    train_end = int(n * 0.70)
    validation_end = int(n * 0.85)

    train_rows = np.arange(
        max_lag,
        train_end
    )

    validation_rows = np.arange(
        train_end,
        validation_end
    )

    test_rows = np.arange(
        validation_end,
        n
    )

    print("\nDATA SPLIT")
    print("-" * 65)

    print(f"Training observations   : {len(train_rows)}")
    print(f"Validation observations : {len(validation_rows)}")
    print(f"Testing observations    : {len(test_rows)}")
    print(f"Maximum causal lag      : {max_lag}")

    mechanisms = {}
    all_metrics = {}
    residual_bank = {}

    predictions = pd.DataFrame({
        "timestamp": df["timestamp"].iloc[
            test_rows
        ].to_numpy()
    })

    internal_nodes = [
        node for node in graph["nodes"]
        if node not in EXTERNAL_INPUTS
    ]

    print("\nLEARNING STRUCTURAL MECHANISMS")
    print("=" * 65)

    for target in internal_nodes:

        print(
            f"\nTraining mechanism: {target}",
            flush=True
        )

        print("Discovered parents:")

        for source, lag in parents[target]:

            print(f"  {source} at t-{lag}")

        (
            mechanism,
            metrics,
            residuals,
            test_predictions
        ) = fit_mechanism(
            df,
            target,
            parents[target],
            train_rows,
            validation_rows,
            test_rows
        )

        mechanisms[target] = mechanism
        all_metrics[target] = metrics

        if residuals is not None:

            residual_bank[target] = residuals

        predictions[f"actual_{target}"] = (
            df[target].to_numpy()[test_rows]
        )

        predictions[f"predicted_{target}"] = (
            test_predictions
        )

        for name, value in metrics.items():

            print(f"  {name:15s}: {value:.4f}")

    training_ranges = {}

    for variable in EXTERNAL_INPUTS:

        values = df[variable].iloc[:train_end]

        training_ranges[variable] = {
            "minimum": float(values.min()),
            "maximum": float(values.max()),
            "p01": float(values.quantile(0.01)),
            "p99": float(values.quantile(0.99))
        }

    bundle = {
        "mechanisms": mechanisms,
        "parents": parents,
        "graph": graph,
        "nodes": graph["nodes"],
        "external_inputs": EXTERNAL_INPUTS,
        "internal_nodes": internal_nodes,
        "maximum_lag": max_lag,
        "residual_bank": residual_bank,
        "training_ranges": training_ranges,
        "metrics": all_metrics
    }

    joblib.dump(
        bundle,
        ARTIFACT_DIR / "structural_causal_model.pkl",
        compress=3
    )

    metadata = {
        "model_type": "Temporal Structural Causal Model",
        "graph_source": "Refined PCMCI graph",
        "training_observations": len(train_rows),
        "validation_observations": len(validation_rows),
        "testing_observations": len(test_rows),
        "external_inputs": EXTERNAL_INPUTS,
        "learned_mechanisms": len(mechanisms),
        "maximum_lag": max_lag,
        "parents": parents,
        "training_ranges": training_ranges,
        "metrics": all_metrics
    }

    with open(
        ARTIFACT_DIR / "scm_metrics.json", "w"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    predictions.to_csv(
        ARTIFACT_DIR / "scm_test_predictions.csv",
        index=False
    )

    print("\nSTRUCTURAL MODEL PERFORMANCE")
    print("=" * 65)

    for target, metrics in all_metrics.items():

        if target == "service_failure":

            print(
                f"{target:20s} | "
                f"AUC={metrics['roc_auc']:.4f} | "
                f"Brier={metrics['brier_score']:.4f}"
            )

        else:

            print(
                f"{target:20s} | "
                f"MAE={metrics['mae']:.4f} | "
                f"R2={metrics['r2_score']:.4f}"
            )

    print("\n" + "=" * 65)
    print("STRUCTURAL CAUSAL DIGITAL TWIN READY")
    print("=" * 65)

    print(f"Learned mechanisms : {len(mechanisms)}")
    print(f"External inputs    : {len(EXTERNAL_INPUTS)}")
    print(f"Maximum causal lag : {max_lag}")
    print(f"Artifacts saved in : {ARTIFACT_DIR}")


if __name__ == "__main__":
    main()
