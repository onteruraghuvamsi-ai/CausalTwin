
from pathlib import Path
from copy import deepcopy
from threading import RLock
import json

from fastapi import APIRouter, HTTPException

from dynamic_causal_engine import (
    load_streams,
    align_event_stream,
    get_event_context,
    discover_causal_relationships,
    extract_edges,
    domain_constraint,
    edge_key,
    decorate_edge,
    graph_signature,
    update_graph,
    create_snapshot,
    summarize_version
)


ROOT = Path(__file__).resolve().parents[1]

ARTIFACT_DIR = ROOT / "artifacts"

WINDOW_SIZE = 3500
BATCH_SIZE = 1500
TRAIN_FRACTION = 0.70


router = APIRouter(
    prefix="/api/replay",
    tags=["Continuous Causal Replay"]
)


LOCK = RLock()

SESSION = None


def initialize_session():

    metrics, events = load_streams()

    stream = align_event_stream(
        metrics,
        events
    )

    train_end = int(
        len(stream) * TRAIN_FRACTION
    )

    if train_end < WINDOW_SIZE:

        raise ValueError(
            "Insufficient historical observations."
        )

    with open(
        ARTIFACT_DIR / "refined_causal_graph.json",
        encoding="utf-8"
    ) as file:

        initial_graph = json.load(file)

    initial_signature = graph_signature(
        initial_graph["edges"]
    )

    active_edges = {
        edge_key(edge): decorate_edge(edge, 0)
        for edge in initial_graph["edges"]
    }

    pending = {}

    initial_window = stream.iloc[:train_end]

    context = get_event_context(
        initial_window,
        events
    )

    snapshot = create_snapshot(
        0,
        initial_window,
        active_edges,
        pending,
        [],
        context,
        initial_signature
    )

    return {
        "stream": stream,

        "events": events,

        "cursor": train_end,

        "train_end": train_end,

        "version": 0,

        "active_edges": active_edges,

        "pending": pending,

        "initial_signature": initial_signature,

        "snapshot": snapshot,

        "history": [
            summarize_version(snapshot)
        ],

        "all_changes": []
    }


def public_status(session):

    if session is None:

        return {
            "status": "not_started",

            "mode": "historical_stream_replay",

            "message":
                "Start the replay to initialize the digital twin."
        }

    total = len(session["stream"])

    cursor = session["cursor"]

    train_end = session["train_end"]

    remaining = total - cursor

    replay_total = total - train_end

    processed = cursor - train_end

    progress = (
        processed / replay_total * 100
        if replay_total
        else 100.0
    )

    snapshot = session["snapshot"]

    latest = session["stream"].iloc[cursor - 1]

    return {
        "status": (
            "completed"
            if remaining == 0
            else "ready"
        ),

        "mode":
            "historical_stream_replay",

        "graph_version":
            session["version"],

        "total_observations":
            total,

        "processed_observations":
            cursor,

        "new_observations_processed":
            processed,

        "remaining_observations":
            remaining,

        "replay_progress_pct":
            float(progress),

        "batch_size":
            BATCH_SIZE,

        "window_size":
            WINDOW_SIZE,

        "current_timestamp":
            str(latest["timestamp"]),

        "latest_metrics": {
            name: float(latest[name])
            for name in [
                "request_rate",
                "cpu_usage",
                "memory_usage",
                "db_utilization",
                "response_time",
                "timeout_rate",
                "service_failure"
            ]
        },

        "active_temporal_edges":
            snapshot["active_temporal_edges"],

        "active_cross_variable_edges":
            snapshot["active_cross_variable_edges"],

        "pending_changes":
            snapshot["pending_changes"],

        "total_confirmed_changes":
            len(session["all_changes"]),

        "latest_confirmed_changes":
            snapshot["confirmed_changes"],

        "model_review_required":
            snapshot["model_alignment"][
                "structural_model_review_required"
            ],

        "model_automatically_retrained":
            False,

        "simulation_model":
            "training_graph_v0",

        "graph":
            snapshot,

        "graph_history":
            session["history"]
    }


def advance_session(session):

    stream = session["stream"]

    events = session["events"]

    old_cursor = session["cursor"]

    if old_cursor >= len(stream):

        return session

    new_cursor = min(
        old_cursor + BATCH_SIZE,
        len(stream)
    )

    version = session["version"] + 1

    start = max(
        0,
        new_cursor - WINDOW_SIZE
    )

    window = stream.iloc[
        start:new_cursor
    ].copy()

    print("\n" + "=" * 65)

    print(
        f"CAUSALTWIN STREAM UPDATE - V{version}"
    )

    print(
        f"New observations: "
        f"{old_cursor} to {new_cursor - 1}"
    )

    print(
        f"Discovery window: "
        f"{start} to {new_cursor - 1}"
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

    active_edges = deepcopy(
        session["active_edges"]
    )

    pending = deepcopy(
        session["pending"]
    )

    changes = update_graph(
        active_edges,
        pending,
        observed,
        version
    )

    previous_cutoff = stream.iloc[
        old_cursor - 1
    ]["timestamp"]

    context = get_event_context(
        window,
        events,
        previous_cutoff
    )

    snapshot = create_snapshot(
        version,
        window,
        active_edges,
        pending,
        changes,
        context,
        session["initial_signature"],
        raw_edge_count=len(discovered)
    )

    updated_session = {
        **session,

        "cursor":
            new_cursor,

        "version":
            version,

        "active_edges":
            active_edges,

        "pending":
            pending,

        "snapshot":
            snapshot,

        "history": [
            *session["history"],
            summarize_version(snapshot)
        ],

        "all_changes": [
            *session["all_changes"],
            *changes
        ]
    }

    print(
        "Active temporal edges:",
        len(active_edges)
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

    print(
        "Model review required:",
        snapshot["model_alignment"][
            "structural_model_review_required"
        ]
    )

    print("=" * 65)

    return updated_session


@router.post("/start")
def start_replay():

    global SESSION

    with LOCK:

        SESSION = initialize_session()

        return public_status(SESSION)


@router.get("/status")
def replay_status():

    with LOCK:

        return public_status(SESSION)


@router.post("/advance")
def advance_replay():

    global SESSION

    with LOCK:

        if SESSION is None:

            raise HTTPException(
                status_code=409,
                detail="Start the replay first."
            )

        SESSION = advance_session(
            SESSION
        )

        return public_status(SESSION)


@router.post("/reset")
def reset_replay():

    global SESSION

    with LOCK:

        SESSION = None

        return {
            "status": "not_started",

            "message":
                "Replay session reset successfully."
        }
