
from pathlib import Path
import json
import numpy as np
import pandas as pd

from causal_discovery import (
    VARIABLES,
    discover_causal_relationships,
    extract_edges
)

from causal_refinement import domain_constraint

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ARTIFACT_DIR = ROOT / "artifacts"

VERSION_DIR = ARTIFACT_DIR / "graph_versions"
VERSION_DIR.mkdir(parents=True, exist_ok=True)

WINDOW_SIZE = 3500
UPDATE_INTERVAL = 1500
CONFIRMATION_WINDOWS = 2


def save_json(path, payload):

    with open(path, "w") as file:

        json.dump(
            payload,
            file,
            indent=4
        )


def edge_key(edge):

    return (
        edge["source"],
        edge["target"],
        int(edge["lag"])
    )


def edge_sign(edge):

    return 1 if edge["strength"] > 0 else -1


def graph_signature(edges):

    return {
        (*edge_key(edge), edge_sign(edge))
        for edge in edges
    }


def load_streams():

    metrics = pd.read_csv(
        DATA_DIR / "cloud_metrics.csv",
        parse_dates=["timestamp"]
    )

    events = pd.read_csv(
        DATA_DIR / "system_events.csv",
        parse_dates=["timestamp"]
    )

    metrics = metrics.sort_values(
        "timestamp"
    ).reset_index(drop=True)

    events = events.sort_values(
        "timestamp"
    ).reset_index(drop=True)

    if metrics["timestamp"].duplicated().any():

        raise ValueError(
            "Duplicate metric timestamps detected."
        )

    gaps = metrics["timestamp"].diff().dropna()

    if not gaps.eq(
        pd.Timedelta(minutes=1)
    ).all():

        raise ValueError(
            "Metrics must have one-minute intervals."
        )

    if not np.isfinite(
        metrics[VARIABLES].to_numpy(dtype=float)
    ).all():

        raise ValueError(
            "Invalid metric values detected."
        )

    if not events["status"].isin(
        ["START", "END"]
    ).all():

        raise ValueError(
            "Invalid event status detected."
        )

    return metrics, events


def align_event_stream(metrics, events):

    aligned = metrics.copy()

    event_types = sorted(
        events["event_type"].unique()
    )

    for event_type in event_types:

        stream = events[
            events["event_type"] == event_type
        ][
            ["timestamp", "status"]
        ].copy()

        stream["active"] = (
            stream["status"] == "START"
        ).astype(int)

        stream = stream.drop(
            columns=["status"]
        )

        merged = pd.merge_asof(
            aligned[["timestamp"]],
            stream,
            on="timestamp",
            direction="backward"
        )

        aligned[f"event_{event_type}"] = (
            merged["active"]
            .fillna(0)
            .astype(int)
        )

    return aligned


def get_event_context(
    window,
    events,
    previous_cutoff=None
):

    cutoff = window["timestamp"].iloc[-1]

    new_events = events[
        events["timestamp"] <= cutoff
    ]

    if previous_cutoff is not None:

        new_events = new_events[
            new_events["timestamp"]
            > previous_cutoff
        ]

    event_summary = {}

    for column in window.columns:

        if not column.startswith("event_"):
            continue

        event_name = column.removeprefix(
            "event_"
        )

        event_summary[event_name] = {
            "active_minutes": int(
                window[column].sum()
            ),

            "active_fraction_pct": float(
                window[column].mean() * 100
            ),

            "currently_active": bool(
                window[column].iloc[-1]
            )
        }

    return {
        "new_events": int(len(new_events)),

        "incident_context": event_summary,

        "event_records": [
            {
                "timestamp": str(row.timestamp),
                "event_type": row.event_type,
                "status": row.status
            }
            for row in new_events.itertuples()
        ]
    }


def update_pending(
    pending,
    key,
    proposed_sign
):

    previous = pending.get(key)

    if (
        previous is not None
        and previous["sign"] == proposed_sign
    ):

        count = previous["count"] + 1

    else:

        count = 1

    pending[key] = {
        "sign": proposed_sign,
        "count": count
    }

    return count


def make_change(
    version,
    key,
    change_type,
    old_edge,
    new_edge
):

    return {
        "version": version,
        "source": key[0],
        "target": key[1],
        "lag": key[2],
        "change_type": change_type,

        "old_strength": (
            old_edge["strength"]
            if old_edge is not None
            else None
        ),

        "new_strength": (
            new_edge["strength"]
            if new_edge is not None
            else None
        ),

        "confirmation_windows":
            CONFIRMATION_WINDOWS
    }


def decorate_edge(edge, version):

    return {
        **edge,

        "last_seen_version": version,

        "observation_status": "observed",

        "pending_change_windows": 0
    }


def update_graph(
    active,
    pending,
    observed,
    version
):

    changes = []

    keys = sorted(
        set(active)
        | set(observed)
        | set(pending)
    )

    for key in keys:

        old = active.get(key)
        current = observed.get(key)

        if old is not None:

            same_sign = (
                current is not None
                and edge_sign(old)
                == edge_sign(current)
            )

            if same_sign:

                active[key] = decorate_edge(
                    current, version
                )

                pending.pop(key, None)

                continue

            proposed_sign = (
                edge_sign(current)
                if current is not None
                else None
            )

            count = update_pending(
                pending,
                key,
                proposed_sign
            )

            if count >= CONFIRMATION_WINDOWS:

                change_type = (
                    "removed"
                    if current is None
                    else "sign_changed"
                )

                changes.append(
                    make_change(
                        version,
                        key,
                        change_type,
                        old,
                        current
                    )
                )

                if current is None:

                    del active[key]

                else:

                    active[key] = decorate_edge(
                        current,
                        version
                    )

                pending.pop(key, None)

            else:

                active[key] = {
                    **old,

                    "observation_status":
                        "change_pending",

                    "pending_change_windows":
                        count
                }

        elif current is not None:

            count = update_pending(
                pending,
                key,
                edge_sign(current)
            )

            if count >= CONFIRMATION_WINDOWS:

                active[key] = decorate_edge(
                    current,
                    version
                )

                changes.append(
                    make_change(
                        version,
                        key,
                        "added",
                        None,
                        current
                    )
                )

                pending.pop(key, None)

        else:

            pending.pop(key, None)

    return changes


def create_snapshot(
    version,
    window,
    active,
    pending,
    changes,
    context,
    initial_signature,
    raw_edge_count=None
):

    edges = sorted(
        active.values(),
        key=lambda edge: abs(edge["strength"]),
        reverse=True
    )

    current_signature = graph_signature(edges)

    graph_changed = (
        current_signature != initial_signature
    )

    cross_edges = [
        edge for edge in edges
        if edge["source"] != edge["target"]
    ]

    return {
        "version": version,

        "algorithm": "PCMCI",

        "mode": "chronological_stream_replay",

        "window_start": str(
            window["timestamp"].iloc[0]
        ),

        "window_end": str(
            window["timestamp"].iloc[-1]
        ),

        "window_observations": len(window),

        "nodes": VARIABLES,

        "edges": edges,

        "raw_window_edge_count": raw_edge_count,

        "active_temporal_edges": len(edges),

        "active_cross_variable_edges":
            len(cross_edges),

        "pending_changes": len(pending),

        "confirmed_changes": changes,

        "event_context": context,

        "model_alignment": {
            "graph_differs_from_training":
                graph_changed,

            "structural_model_review_required":
                graph_changed,

            "structural_model_automatically_updated":
                False
        }
    }


def summarize_version(snapshot):

    changes = snapshot["confirmed_changes"]

    return {
        "version": snapshot["version"],

        "window_start": snapshot["window_start"],

        "window_end": snapshot["window_end"],

        "window_observations":
            snapshot["window_observations"],

        "temporal_edges":
            snapshot["active_temporal_edges"],

        "cross_variable_edges":
            snapshot["active_cross_variable_edges"],

        "edges_added": sum(
            c["change_type"] == "added"
            for c in changes
        ),

        "edges_removed": sum(
            c["change_type"] == "removed"
            for c in changes
        ),

        "sign_changes": sum(
            c["change_type"] == "sign_changed"
            for c in changes
        ),

        "pending_changes":
            snapshot["pending_changes"],

        "new_events":
            snapshot["event_context"]["new_events"],

        "model_review_required":
            snapshot["model_alignment"][
                "structural_model_review_required"
            ]
    }


def main():

    print("=" * 65)
    print("CAUSALTWIN - DYNAMIC CAUSAL GRAPH ENGINE")
    print("=" * 65)

    metrics, events = load_streams()

    stream = align_event_stream(
        metrics, events
    )

    print("\nHETEROGENEOUS DATA INGESTION")
    print("-" * 65)

    print(f"Metric records : {len(metrics)}")
    print(f"Event records  : {len(events)}")

    print(
        "Event types    :",
        ", ".join(
            sorted(events["event_type"].unique())
        )
    )

    with open(
        ARTIFACT_DIR / "refined_causal_graph.json"
    ) as file:

        initial_graph = json.load(file)

    initial_signature = graph_signature(
        initial_graph["edges"]
    )

    active = {
        edge_key(edge): decorate_edge(edge, 0)
        for edge in initial_graph["edges"]
    }

    pending = {}

    history = []
    all_changes = []

    train_end = int(len(stream) * 0.70)

    if train_end < WINDOW_SIZE:

        raise ValueError(
            "Insufficient historical observations."
        )

    initial_window = stream.iloc[:train_end]

    initial_context = get_event_context(
        initial_window,
        events
    )

    snapshot = create_snapshot(
        0,
        initial_window,
        active,
        pending,
        [],
        initial_context,
        initial_signature
    )

    save_json(
        VERSION_DIR / "graph_v000.json",
        snapshot
    )

    history.append(
        summarize_version(snapshot)
    )

    previous_cutoff = (
        initial_window["timestamp"].iloc[-1]
    )

    endpoints = list(
        range(
            train_end + UPDATE_INTERVAL,
            len(stream) + 1,
            UPDATE_INTERVAL
        )
    )

    if (
        len(stream) > train_end
        and (
            not endpoints
            or endpoints[-1] != len(stream)
        )
    ):

        endpoints.append(len(stream))

    print("\nSTARTING CHRONOLOGICAL STREAM REPLAY")
    print("=" * 65)

    for version, end in enumerate(
        endpoints,
        start=1
    ):

        start = end - WINDOW_SIZE

        window = stream.iloc[
            start:end
        ].copy()

        print(
            f"\nGRAPH VERSION {version}",
            flush=True
        )

        print("-" * 65)

        print(
            f"Observation range: "
            f"{start} to {end - 1}"
        )

        print(
            f"Window size: {len(window)}"
        )

        results = discover_causal_relationships(
            window
        )

        discovered = extract_edges(
            results,
            window
        )

        observed = {
            edge_key(edge): edge
            for edge in discovered
            if domain_constraint(
                edge["source"],
                edge["target"]
            )
        }

        changes = update_graph(
            active,
            pending,
            observed,
            version
        )

        all_changes.extend(changes)

        context = get_event_context(
            window,
            events,
            previous_cutoff
        )

        snapshot = create_snapshot(
            version,
            window,
            active,
            pending,
            changes,
            context,
            initial_signature,
            raw_edge_count=len(discovered)
        )

        previous_cutoff = (
            window["timestamp"].iloc[-1]
        )

        save_json(
            VERSION_DIR
            / f"graph_v{version:03d}.json",
            snapshot
        )

        history.append(
            summarize_version(snapshot)
        )

        print(
            "Raw discovered edges:",
            len(discovered)
        )

        print(
            "Active temporal edges:",
            len(active)
        )

        print(
            "Confirmed graph changes:",
            len(changes)
        )

        print(
            "Pending changes:",
            len(pending)
        )

        print(
            "New system events:",
            context["new_events"]
        )

        for change in changes:

            print(
                f"  {change['change_type'].upper()}: "
                f"{change['source']} --> "
                f"{change['target']} "
                f"(lag={change['lag']})"
            )

    save_json(
        ARTIFACT_DIR / "dynamic_causal_graph.json",
        snapshot
    )

    save_json(
        ARTIFACT_DIR / "dynamic_graph_history.json",
        {
            "window_size": WINDOW_SIZE,

            "update_interval": UPDATE_INTERVAL,

            "confirmation_windows":
                CONFIRMATION_WINDOWS,

            "versions": history
        }
    )

    pd.DataFrame(history).to_csv(
        ARTIFACT_DIR / "graph_version_metrics.csv",
        index=False
    )

    change_columns = [
        "version",
        "source",
        "target",
        "lag",
        "change_type",
        "old_strength",
        "new_strength",
        "confirmation_windows"
    ]

    pd.DataFrame(
        all_changes,
        columns=change_columns
    ).to_csv(
        ARTIFACT_DIR / "graph_changes.csv",
        index=False
    )

    print("\nGRAPH EVOLUTION SUMMARY")
    print("=" * 65)

    print(
        pd.DataFrame(history)[
            [
                "version",
                "temporal_edges",
                "cross_variable_edges",
                "edges_added",
                "edges_removed",
                "sign_changes",
                "pending_changes",
                "new_events"
            ]
        ].to_string(index=False)
    )

    print("\nFINAL GRAPH STATUS")
    print("-" * 65)

    print(f"Graph versions       : {len(history)}")

    print(f"Confirmed changes    : {len(all_changes)}")

    print(f"Latest temporal edges: {len(active)}")

    print(
        "Model review required:",
        snapshot["model_alignment"][
            "structural_model_review_required"
        ]
    )

    print("\n" + "=" * 65)
    print("DYNAMIC CAUSAL GRAPH ENGINE READY")
    print("=" * 65)

    print(
        f"Artifacts saved in: {ARTIFACT_DIR}"
    )


if __name__ == "__main__":
    main()
