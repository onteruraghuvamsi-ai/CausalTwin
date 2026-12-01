
from pathlib import Path
from functools import lru_cache
import json

import numpy as np
import pandas as pd

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from intervention_engine import (
    load_model,
    simulate as twin_simulate
)

from simulator import simulate as oracle_simulate

from advanced_validation import (
    SCENARIOS,
    FORECAST_START,
    FORECAST_END,
    WARMUP
)

from reliability_engine import (
    OPERATIONAL_ACTIONS,
    reliability_decision
)


ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = ROOT / "artifacts"

DEMO_SEED = 9101
N_PATHS = 128

router = APIRouter(
    prefix="/api/validation",
    tags=["Advanced Scientific Validation"]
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


def read_csv(filename):

    path = ARTIFACT_DIR / filename

    if not path.is_file():

        raise HTTPException(
            status_code=503,
            detail=f"Missing artifact: {filename}"
        )

    return pd.read_csv(path)


def records(frame):

    return json.loads(
        frame.to_json(
            orient="records",
            date_format="iso"
        )
    )


@lru_cache(maxsize=1)
def get_bundle():

    return load_model()


@router.get("/summary")
def validation_summary():

    return {
        "advanced_validation":
            read_json(
                "advanced_validation_metrics.json"
            ),

        "baseline_comparison":
            read_json(
                "baseline_comparison_metrics.json"
            ),

        "reliability":
            read_json(
                "reliability_metrics.json"
            ),

        "mechanism_drift":
            read_json(
                "mechanism_drift_metrics.json"
            ),

        "data_mode": "synthetic_validation",

        "results_type": "saved_benchmark_results"
    }


@router.get("/scenarios")
def validation_scenarios():

    return {
        "incident_types": [
            {
                "scenario": name,
                "active_events": events
            }

            for name, events in SCENARIOS.items()
        ],

        "operational_actions": [
            {
                "name": name,
                **action
            }

            for name, action in
            OPERATIONAL_ACTIONS.items()
        ],

        "demo_seed": DEMO_SEED
    }


@router.get("/comparison")
def baseline_comparison():

    return {
        "metrics": read_json(
            "baseline_comparison_metrics.json"
        ),

        "scenario_summary": records(
            read_csv(
                "baseline_scenario_summary.csv"
            )
        ),

        "policy_decisions": records(
            read_csv(
                "baseline_policy_decisions.csv"
            )
        )
    }


@router.get("/reliability")
def reliability_report():

    return {
        "metrics": read_json(
            "reliability_metrics.json"
        ),

        "margins": read_json(
            "reliability_margins.json"
        ),

        "scenario_summary": records(
            read_csv(
                "reliability_scenario_summary.csv"
            )
        ),

        "test_results": records(
            read_csv(
                "reliability_test_results.csv"
            )
        ),

        "results_type": "saved_benchmark_results"
    }


@router.get("/drift")
def mechanism_drift(seed: int = 8101):

    scores = read_csv(
        "mechanism_drift_scores.csv"
    )

    evaluation = read_csv(
        "mechanism_drift_evaluation.csv"
    )

    available_seeds = sorted(
        scores["seed"].unique().tolist()
    )

    if seed not in available_seeds:

        raise HTTPException(
            status_code=404,
            detail="Drift test seed not found."
        )

    selected = scores[
        scores["seed"] == seed
    ]

    stable = selected[
        selected["stream"] == "stable"
    ]

    drift = selected[
        selected["stream"] == "mechanism_drift"
    ]

    selected_evaluation = evaluation[
        evaluation["seed"] == seed
    ]

    return {
        "seed": seed,

        "available_seeds": available_seeds,

        "metrics": read_json(
            "mechanism_drift_metrics.json"
        ),

        "stable_stream": records(stable),

        "drift_stream": records(drift),

        "confirmed_alerts": records(
            drift[
                drift["drift_alert"]
                .astype(str)
                .str.lower()
                .eq("true")
            ]
        ),

        "evaluation": records(
            selected_evaluation
        ),

        "results_type": "saved_benchmark_results"
    }


class GuardRequest(BaseModel):

    scenario: str

    variable: str

    percent: float = Field(
        gt=-100,
        le=200,
        allow_inf_nan=False
    )

    target_risk: float = Field(
        default=40,
        gt=0,
        le=100,
        allow_inf_nan=False
    )


def find_calibrated_action(variable, percent):

    for name, action in (
        OPERATIONAL_ACTIONS.items()
    ):

        if (
            action["variable"] == variable
            and action["percent"] == percent
        ):

            return name

    return None


@router.post("/guard")
def evaluate_reliability_guard(
    request: GuardRequest
):

    if request.scenario not in SCENARIOS:

        raise HTTPException(
            status_code=422,
            detail="Unknown incident scenario."
        )

    action_name = find_calibrated_action(
        request.variable,
        request.percent
    )

    if action_name is None:

        return {
            "accepted": False,

            "status": "insufficient_evidence",

            "scenario": request.scenario,

            "action": {
                "variable": request.variable,
                "percent": request.percent
            },

            "message": (
                "This intervention magnitude has "
                "not been calibrated. Human review "
                "is required."
            ),

            "guarded_risk_pct": None
        }

    bundle = get_bundle()

    margins = read_json(
        "reliability_margins.json"
    )

    data, _ = oracle_simulate(
        n=400,
        seed=DEMO_SEED,
        forced_events=SCENARIOS[
            request.scenario
        ]
    )

    history = data.iloc[
        :FORECAST_START
    ].tail(
        bundle["maximum_lag"]
    )

    future = data.iloc[
        FORECAST_START:FORECAST_END
    ][
        bundle["external_inputs"]
    ].reset_index(drop=True)

    action = {
        "variable": request.variable,
        "percent": request.percent
    }

    baseline = twin_simulate(
        bundle,
        history,
        future,
        interventions=[],
        n_paths=N_PATHS,
        seed=100000 + DEMO_SEED
    )

    intervention = twin_simulate(
        bundle,
        history,
        future,
        interventions=[action],
        n_paths=N_PATHS,
        seed=100000 + DEMO_SEED
    )

    baseline_risk = float(
        baseline["probability_paths"]
        [:, WARMUP:].mean() * 100
    )

    path_risks = (
        intervention["probability_paths"]
        [:, WARMUP:].mean(axis=1) * 100
    )

    predicted_risk = float(
        path_risks.mean()
    )

    risk_p90 = float(
        np.quantile(path_risks, 0.90)
    )

    supported = (
        not bool(baseline["range_warnings"])
        and not bool(
            intervention["range_warnings"]
        )
    )

    original_risk = min(
        100.0,
        risk_p90 + 10
    )

    original_accepted = bool(
        supported
        and original_risk <= request.target_risk
    )

    guarded = reliability_decision(
        scenario=request.scenario,
        intervention=action_name,
        risk_p90=risk_p90,
        supported=supported,
        margins=margins,
        target_risk=request.target_risk
    )

    return {
        "scenario": request.scenario,

        "intervention": action_name,

        "action": action,

        "baseline_risk_pct":
            baseline_risk,

        "predicted_risk_pct":
            predicted_risk,

        "risk_reduction_pp":
            baseline_risk - predicted_risk,

        "risk_p90_pct":
            risk_p90,

        "target_risk_pct":
            request.target_risk,

        "original_margin_pp": 10,

        "original_conservative_risk_pct":
            original_risk,

        "original_accepted":
            original_accepted,

        "training_support_passed":
            supported,

        "baseline_range_warnings":
            baseline["range_warnings"],

        "intervention_range_warnings":
            intervention["range_warnings"],

        **guarded,

        "monte_carlo_paths":
            N_PATHS,

        "demo_seed":
            DEMO_SEED,

        "simulation_model":
            "training_graph_v0",

        "data_mode":
            "controlled_synthetic_replay",

        "automatic_action_execution":
            False,

        "limitations": [
            "Margins are empirical engineering estimates.",
            "Incident labels are supplied by the scenario.",
            "Calibration applies only to tested actions.",
            "Marginal support does not establish joint support.",
            "Predictions are not production safety guarantees."
        ]
    }
