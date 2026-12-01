from fastapi.middleware.cors import CORSMiddleware
from model_registry import router as model_router
from validation_api import router as validation_router
from streaming_engine import router as replay_router
from pathlib import Path
from functools import lru_cache
from typing import Literal
import json

from intervention_engine import load_model, simulate

from intervention_optimizer import (
    optimize,
    load_demo_context,
    summarize_simulation,
    SEED,
    N_PATHS
)

from explanation_engine import (
    calculate_downstream_effects,
    analyze_uncertainty,
    build_explanation
)

import numpy as np
import pandas as pd

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ARTIFACT_DIR = ROOT / "artifacts"

app = FastAPI(
    title="CausalTwin API",
    description=(
        "Causal Digital Twin for Intelligent "
        "Cloud Infrastructure Failure Prevention"
    ),
    version="1.0.0"
)
app.include_router(replay_router)
app.include_router(validation_router)
app.include_router(model_router)


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)



def read_json(filename):

    path = ARTIFACT_DIR / filename

    if not path.is_file():
        raise HTTPException(
            status_code=503,
            detail=f"Missing artifact: {filename}"
        )

    with open(path, encoding="utf-8") as file:
        return json.load(file)


def records(df):

    return json.loads(
        df.to_json(
            orient="records",
            date_format="iso"
        )
    )


@lru_cache(maxsize=1)
def get_bundle():

    return load_model()


def model_context():

    bundle = get_bundle()

    history, future_inputs = load_demo_context(
        bundle
    )

    return bundle, history, future_inputs


class Intervention(BaseModel):

    variable: Literal[
        "request_rate",
        "cpu_capacity",
        "db_capacity",
        "network_latency",
        "alert_score"
    ]

    percent: float = Field(
        gt=-100,
        le=200,
        allow_inf_nan=False
    )


class RiskSettings(BaseModel):

    target_risk: float = Field(
        default=40,
        gt=0,
        le=100
    )

    safety_margin: float = Field(
        default=10,
        ge=0,
        lt=100
    )


class SimulationRequest(RiskSettings):

    actions: list[Intervention] = Field(
        default_factory=list,
        max_length=5
    )


class OptimizationRequest(RiskSettings):

    pass


def validate_risk_settings(request):

    if request.safety_margin >= request.target_risk:

        raise HTTPException(
            status_code=422,
            detail=(
                "Safety margin must be smaller "
                "than the target risk."
            )
        )


@app.get("/")
def root():

    return {
        "project": "CausalTwin",
        "status": "running",
        "documentation": "/docs",
        "health": "/api/health"
    }


@app.get("/api/health")
def health():

    required = [
        "failure_model.pkl",
        "structural_causal_model.pkl",
        "refined_causal_graph.json",
        "dynamic_causal_graph.json",
        "optimization_results.json",
        "explanation_report.json"
    ]

    missing = [
        filename for filename in required
        if not (ARTIFACT_DIR / filename).is_file()
    ]

    if missing:

        raise HTTPException(
            status_code=503,
            detail={
                "status": "not_ready",
                "missing_artifacts": missing
            }
        )

    bundle = get_bundle()

    return {
        "status": "healthy",
        "project": "CausalTwin",
        "version": "1.0.0",
        "learned_mechanisms": len(
            bundle["mechanisms"]
        ),
        "model_loaded": True,
        "data_mode": "synthetic_replay"
    }


@app.get("/api/dashboard")
def dashboard():

    return {
        "failure_prediction":
            read_json("model_metrics.json"),

        "causal_discovery":
            read_json("causal_metrics.json"),

        "graph_refinement":
            read_json("refinement_metrics.json"),

        "structural_model":
            read_json("scm_metrics.json"),

        "intervention_validation":
            read_json("intervention_metrics.json"),

        "intervention_evaluation":
            records(pd.read_csv(
                ARTIFACT_DIR
                / "intervention_evaluation.csv"
            )),

        "optimization":
            read_json("optimization_results.json"),

        "explanation":
            read_json("explanation_report.json"),

        "graph_evolution":
            read_json("dynamic_graph_history.json"),

        "data_mode": "synthetic_replay",

        "results_type": "saved_benchmark_results"
    }


@app.get("/api/telemetry")
def telemetry(limit: int = 120):

    if not 10 <= limit <= 2000:

        raise HTTPException(
            status_code=422,
            detail="Limit must be between 10 and 2000."
        )

    metrics = pd.read_csv(
        DATA_DIR / "cloud_metrics.csv",
        parse_dates=["timestamp"]
    ).sort_values("timestamp").tail(limit)

    events = pd.read_csv(
        DATA_DIR / "system_events.csv",
        parse_dates=["timestamp"]
    )

    events = events[
        events["timestamp"].between(
            metrics["timestamp"].min(),
            metrics["timestamp"].max()
        )
    ]

    return {
        "mode": "historical_replay",
        "record_count": len(metrics),
        "latest": records(metrics.tail(1))[0],
        "metrics": records(metrics),
        "events": records(events)
    }


@app.get("/api/graph")
def latest_graph():

    return read_json(
        "dynamic_causal_graph.json"
    )


@app.get("/api/graph-history")
def graph_history():

    return read_json(
        "dynamic_graph_history.json"
    )


@app.get("/api/graph/{version}")
def graph_version(version: int):

    if version < 0:

        raise HTTPException(
            status_code=400,
            detail="Invalid graph version."
        )

    filename = (
        f"graph_versions/graph_v{version:03d}.json"
    )

    if not (ARTIFACT_DIR / filename).is_file():

        raise HTTPException(
            status_code=404,
            detail="Graph version not found."
        )

    return read_json(filename)


@app.get("/api/demo")
def demo_context():

    bundle, history, future_inputs = model_context()

    return {
        "scenario": "traffic_surge_and_cpu_shortage",
        "mode": "controlled_synthetic_replay",
        "forecast_horizon_minutes": len(future_inputs),
        "history": records(history),
        "future_external_inputs": records(future_inputs),
        "external_variables": bundle["external_inputs"],
        "training_ranges": bundle["training_ranges"],
        "structural_model_graph": "training_graph_v0"
    }


@app.post("/api/simulate")
def simulate_intervention(request: SimulationRequest):

    validate_risk_settings(request)

    bundle, history, future_inputs = model_context()

    actions = [
        action.model_dump()
        for action in request.actions
    ]

    variables = [
        action["variable"]
        for action in actions
    ]

    if len(variables) != len(set(variables)):

        raise HTTPException(
            status_code=422,
            detail="Duplicate interventions are not allowed."
        )

    baseline = simulate(
        bundle,
        history,
        future_inputs,
        interventions=[],
        n_paths=N_PATHS,
        seed=SEED
    )

    modified = simulate(
        bundle,
        history,
        future_inputs,
        interventions=actions,
        n_paths=N_PATHS,
        seed=SEED
    )

    uncertainty = analyze_uncertainty(
        baseline,
        modified,
        request.safety_margin,
        request.target_risk
    )

    effects = calculate_downstream_effects(
        baseline,
        modified
    )

    warnings = modified["range_warnings"]

    return {
        "status": "simulation_completed",

        "scenario": "controlled_synthetic_replay",

        "actions": actions,

        "baseline": summarize_simulation(
            baseline
        ),

        "intervention": summarize_simulation(
            modified
        ),

        "uncertainty": uncertainty,

        "downstream_effects": effects,

        "baseline_trajectory": records(
            baseline["summary"]
        ),

        "intervention_trajectory": records(
            modified["summary"]
        ),

        "range_warnings": warnings,

        "marginal_training_support_passed":
            not bool(warnings),

        "model_alignment": {
            "simulation_graph": "training_graph_v0",

            "latest_graph_requires_review":
                read_json(
                    "dynamic_causal_graph.json"
                )["model_alignment"][
                    "structural_model_review_required"
                ]
        }
    }


@app.post("/api/optimize")
def optimize_intervention(request: OptimizationRequest):

    validate_risk_settings(request)

    bundle, history, future_inputs = model_context()

    output, candidates = optimize(
        bundle,
        history,
        future_inputs,
        target_risk=request.target_risk,
        safety_margin=request.safety_margin,
        n_paths=N_PATHS,
        seed=SEED
    )

    explanation = build_explanation(
        bundle,
        history,
        future_inputs,
        output,
        seed=SEED
    )

    return {
        "optimization": output,

        "explanation": explanation,

        "evaluated_candidates": records(
            candidates
        ),

        "scenario": "controlled_synthetic_replay",

        "simulation_graph": "training_graph_v0",

        "latest_graph_requires_review":
            read_json(
                "dynamic_causal_graph.json"
            )["model_alignment"][
                "structural_model_review_required"
            ]
    }
