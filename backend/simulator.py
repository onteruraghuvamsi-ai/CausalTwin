
from pathlib import Path
import numpy as np
import pandas as pd
import json

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)

GROUND_TRUTH = [
    ("request_rate", "cpu_usage", 1),
    ("cpu_capacity", "cpu_usage", 1),
    ("request_rate", "memory_usage", 1),
    ("request_rate", "db_utilization", 1),
    ("db_capacity", "db_utilization", 1),
    ("cpu_usage", "response_time", 1),
    ("memory_usage", "response_time", 1),
    ("db_utilization", "response_time", 1),
    ("network_latency", "response_time", 1),
    ("response_time", "timeout_rate", 1),
    ("response_time", "service_failure", 1),
    ("timeout_rate", "service_failure", 1),
    ("service_failure", "alert_score", 1)
]


def incident_series(n, rng, start_probability, end_probability):
    state = np.zeros(n, dtype=int)

    for t in range(1, n):
        if state[t - 1] == 0:
            state[t] = int(rng.random() < start_probability)
        else:
            state[t] = int(rng.random() >= end_probability)

    return state


def simulate(n=20000, seed=42, intervention=None,
             forced_incident=False, forced_events=None):

    rng = np.random.default_rng(seed)

    events = {
        "traffic_surge": incident_series(n, rng, 0.008, 0.035),
        "cpu_shortage": incident_series(n, rng, 0.004, 0.045),
        "db_bottleneck": incident_series(n, rng, 0.005, 0.040),
        "network_congestion": incident_series(n, rng, 0.004, 0.050)
    }


    if forced_incident or forced_events is not None:

        for event in events.values():
            event[:] = 0

        active_events = (
            forced_events
            if forced_events is not None
            else ["traffic_surge", "cpu_shortage"]
        )

        for event_name in active_events:

            if event_name not in events:
                raise ValueError(
                    f"Unknown incident: {event_name}"
                )

            events[event_name][100:240] = 1


    noise = rng.normal(0, 1, size=(n, 10))
    failure_draw = rng.random(n)

    columns = [
        "request_rate",
        "cpu_capacity",
        "db_capacity",
        "cpu_usage",
        "memory_usage",
        "db_utilization",
        "network_latency",
        "response_time",
        "timeout_rate",
        "service_failure",
        "alert_score",
        "failure_probability"
    ]

    x = {col: np.zeros(n) for col in columns}

    x["request_rate"][0] = 400
    x["cpu_capacity"][0] = 100
    x["db_capacity"][0] = 100
    x["cpu_usage"][0] = 40
    x["memory_usage"][0] = 42
    x["db_utilization"][0] = 40
    x["network_latency"][0] = 20
    x["response_time"][0] = 100
    x["timeout_rate"][0] = 1

    for t in range(1, n):

        p = t - 1

        x["request_rate"][t] = np.clip(
            400 + 500 * events["traffic_surge"][t]
            + 35 * noise[t, 0], 50, 1500
        )

        x["cpu_capacity"][t] = np.clip(
            100 - 35 * events["cpu_shortage"][t]
            + 3 * noise[t, 1], 40, 150
        )

        x["db_capacity"][t] = np.clip(
            100 - 40 * events["db_bottleneck"][t]
            + 3 * noise[t, 2], 30, 150
        )

        x["network_latency"][t] = np.clip(
            20 + 100 * events["network_congestion"][t]
            + 5 * noise[t, 3], 5, 300
        )

        if intervention and intervention["start"] <= t < intervention["end"]:

            variable = intervention["variable"]
            change = intervention["percent"] / 100

            if variable in [
                "request_rate", "cpu_capacity", "db_capacity"
            ]:
                x[variable][t] *= 1 + change

        x["cpu_usage"][t] = np.clip(
            10 + 10 * x["request_rate"][p]
            / x["cpu_capacity"][p]
            + 3 * noise[t, 4], 0, 100
        )

        x["memory_usage"][t] = np.clip(
            25 + 0.05 * x["request_rate"][p]
            + 3 * noise[t, 5], 0, 100
        )

        x["db_utilization"][t] = np.clip(
            10 + 8 * x["request_rate"][p]
            / x["db_capacity"][p]
            + 3 * noise[t, 6], 0, 100
        )

        x["response_time"][t] = max(
            10,
            40
            + 3.5 * max(x["cpu_usage"][p] - 60, 0)
            + 2.5 * max(x["memory_usage"][p] - 65, 0)
            + 4.0 * max(x["db_utilization"][p] - 60, 0)
            + x["network_latency"][p]
            + 10 * noise[t, 7]
        )

        x["timeout_rate"][t] = np.clip(
            0.12 * max(x["response_time"][p] - 120, 0)
            + noise[t, 8], 0, 100
        )

        z = (
            -5
            + 0.016 * x["response_time"][p]
            + 0.075 * x["timeout_rate"][p]
        )

        probability = 1 / (1 + np.exp(-z))

        x["failure_probability"][t] = probability

        x["service_failure"][t] = int(
            failure_draw[t] < probability
        )

        x["alert_score"][t] = np.clip(
            15 + 75 * x["service_failure"][p]
            + 5 * noise[t, 9], 0, 100
        )

        if intervention and intervention["start"] <= t < intervention["end"]:
            if intervention["variable"] == "alert_score":
                x["alert_score"][t] *= (
                    1 + intervention["percent"] / 100
                )

    timestamps = pd.date_range(
        "2026-01-01", periods=n, freq="min"
    )

    df = pd.DataFrame(x)
    df.insert(0, "timestamp", timestamps)
    df["service_failure"] = df["service_failure"].astype(int)

    event_log = []

    for event_name, states in events.items():
        for t in range(1, n):
            if states[t] != states[t - 1]:
                event_log.append({
                    "timestamp": timestamps[t],
                    "event_type": event_name,
                    "status": "START" if states[t] else "END"
                })

    event_df = pd.DataFrame(
        event_log,
        columns=["timestamp", "event_type", "status"]
    ).sort_values("timestamp")

    return df, event_df


def generate_dataset():

    df, events = simulate()

    # Oracle probabilities must not enter model training.
    observations = df.drop(columns=["failure_probability"])

    observations.to_csv(
        DATA_DIR / "cloud_metrics.csv", index=False
    )

    events.to_csv(
        DATA_DIR / "system_events.csv", index=False
    )

    with open(DATA_DIR / "ground_truth.json", "w") as f:
        json.dump(GROUND_TRUTH, f, indent=4)

    scenarios = {
        "baseline": None,
        "increase_cpu": {
            "variable": "cpu_capacity",
            "percent": 50,
            "start": 100,
            "end": 240
        },
        "reduce_traffic": {
            "variable": "request_rate",
            "percent": -25,
            "start": 100,
            "end": 240
        },
        "increase_database": {
            "variable": "db_capacity",
            "percent": 25,
            "start": 100,
            "end": 240
        },
        "suppress_alerts": {
            "variable": "alert_score",
            "percent": -90,
            "start": 100,
            "end": 240
        }
    }

    trials = []

    for name, intervention in scenarios.items():

        trial, _ = simulate(
            n=400,
            seed=2026,
            intervention=intervention,
            forced_incident=True
        )

        trial["scenario"] = name
        trial["time_step"] = np.arange(len(trial))

        trials.append(trial)

    experiments = pd.concat(trials, ignore_index=True)

    experiments.to_csv(
        DATA_DIR / "intervention_trials.csv", index=False
    )

    evaluation = experiments[
        experiments["time_step"].between(110, 239)
    ]

    summary = evaluation.groupby("scenario")[
        ["failure_probability", "service_failure"]
    ].mean() * 100

    print("\n" + "=" * 55)
    print("CAUSALTWIN - DATASET GENERATED")
    print("=" * 55)

    print(f"Observational records : {len(observations)}")
    print(f"System events         : {len(events)}")
    print(f"Intervention records  : {len(experiments)}")
    print(f"Reference causal edges: {len(GROUND_TRUTH)}")
    print(f"Missing values        : {observations.isna().sum().sum()}")

    print("\nCONTROLLED INTERVENTION RESULTS (%)")
    print(summary.round(2).to_string())

    print("\nDataset generation completed successfully!")
    print(f"Files saved in: {DATA_DIR}")


if __name__ == "__main__":
    generate_dataset()
