"""Step 12I: isolated, local experimental model registry (not production activation)."""
from pathlib import Path
from threading import RLock
from datetime import datetime, timezone
from io import BytesIO
import hashlib
import json
from typing import Literal

from intervention_engine import simulate as twin_simulate
from full_rollout_validation import build_candidate, check_adapter, risk
from advanced_validation import SCENARIOS, FORECAST_START, FORECAST_END, WARMUP
from reliability_engine import OPERATIONAL_ACTIONS
from simulator import simulate as oracle_simulate

import joblib
import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"
V0 = "structural_causal_model.pkl"
V1 = "adaptation_candidate.pkl"
REPORT = "full_rollout_metrics.json"
SEED = 9701
N_PATHS = 128
CHECKS = {
    "all_expected_evaluations_completed", "minimum_effect_improvement_met",
    "scenario_degradation_limit_met", "mean_risk_error_not_increased",
    "false_safe_count_not_increased", "mean_regret_not_materially_increased",
    "original_model_preserved", "candidate_artifact_preserved",
}
router = APIRouter(prefix="/api/models", tags=["Experimental Model Registry"])
LOCK = RLock()
selected = "V0"
audit = []


def digest(data):
    return hashlib.sha256(data).hexdigest()


def validated_bytes():
    report = json.loads((ARTIFACTS / REPORT).read_text(encoding="utf-8"))
    checks = report["approval_checks"]
    if report.get("full_rollout_validation_passed") is not True or not all(
        checks.get(key) is True for key in CHECKS
    ):
        raise ValueError("Full rollout approval missing or failed")
    original = (ARTIFACTS / V0).read_bytes()
    candidate = (ARTIFACTS / V1).read_bytes()
    if digest(original) != report["original_model_sha256"]:
        raise ValueError("V0 fingerprint mismatch")
    if digest(candidate) != report["candidate_sha256"]:
        raise ValueError("V1 fingerprint mismatch")
    return original, candidate, report


def candidate_bundle():
    original, candidate, report = validated_bytes()
    base = joblib.load(BytesIO(original))
    artifact = joblib.load(BytesIO(candidate))
    if artifact.get("approved_for_shadow_testing") is not True:
        raise ValueError("Candidate artifact not approved for shadow testing")
    if artifact.get("original_model_sha256") != digest(original):
        raise ValueError("Candidate does not match V0")
    return build_candidate(base, artifact), artifact, report


def record(action, previous, current):
    audit.append({"action": action, "previous": previous, "current": current,
                  "timestamp": datetime.now(timezone.utc).isoformat()})
    del audit[:-50]


def status():
    try:
        validated_bytes()
        available, reason = True, None
    except Exception as exc:
        available, reason = False, str(exc)
    return {"selected_experimental_model": selected,
            "ordinary_simulation_model": "V0",
            "v1_fingerprint_and_gate_verified": available,
            "v1_unavailable_reason": reason,
            "scope": "local_injected_drift_experiment_only",
            "production_activation": False,
            "v1_reliability_guard_calibrated": False,
            "stable_regime_v1_validated": False,
            "audit": list(audit)}


@router.get("/status")
def model_status():
    with LOCK:
        return status()


@router.post("/select/{version}")
def select_model(version: Literal["V0", "V1"]):
    global selected
    with LOCK:
        if version == "V1":
            try:
                candidate_bundle()
            except Exception as exc:
                raise HTTPException(409, detail=f"V1 unavailable: {exc}") from exc
        previous = selected
        selected = version
        record("select", previous, selected)
        return status()


@router.post("/rollback")
def rollback():
    global selected
    with LOCK:
        previous = selected
        selected = "V0"
        record("rollback", previous, selected)
        return status()


class SimulationRequest(BaseModel):
    scenario: str = "traffic_database_bottleneck"
    intervention: str = "traffic_minus_30"


@router.post("/simulate")
def simulate_selected(request: SimulationRequest):
    if request.scenario not in SCENARIOS:
        raise HTTPException(422, detail="Unknown synthetic incident scenario")
    if request.intervention != "baseline" and request.intervention not in OPERATIONAL_ACTIONS:
        raise HTTPException(422, detail="Only benchmarked intervention magnitudes are available")
    with LOCK:
        version = selected
        try:
            if version == "V1":
                bundle, artifact, _ = candidate_bundle()
            else:
                # V0 is unchanged; no dependency on candidate availability.
                bundle = joblib.load(ARTIFACTS / V0)
                artifact = None
            data, _ = oracle_simulate(n=400, seed=SEED,
                                      forced_events=SCENARIOS[request.scenario])
            lag = bundle["maximum_lag"]
            history = data.iloc[FORECAST_START-lag:FORECAST_START].copy()
            future = data.iloc[FORECAST_START:FORECAST_END][bundle["external_inputs"]].copy()
            if artifact is not None:
                check_adapter(bundle, artifact, history)
            action = OPERATIONAL_ACTIONS.get(request.intervention)
            options = dict(n_paths=N_PATHS, seed=100000+SEED)
            baseline = twin_simulate(bundle, history, future, interventions=[], **options)
            result = (baseline if action is None else twin_simulate(
                bundle, history, future, interventions=[action], **options))
            base_risk, _ = risk(baseline)
            mean, p90 = risk(result)
            supported = not bool(baseline["range_warnings"] or result["range_warnings"])
        except Exception as exc:
            raise HTTPException(409, detail=f"Experimental simulation unavailable: {exc}") from exc
        return {"model_version": version, "scenario": request.scenario,
                "intervention": request.intervention, "seed": SEED,
                "baseline_risk_pct": base_risk, "predicted_risk_pct": mean,
                "risk_reduction_pp": base_risk - mean, "risk_p90_pct": p90,
                "training_support_passed": supported,
                "range_warnings": {"baseline": baseline["range_warnings"],
                                   "intervention": result["range_warnings"]},
                "failure_mechanism_parents": bundle["mechanisms"]["service_failure"]["parents"],
                "monte_carlo_paths": N_PATHS, "warmup_minutes": WARMUP,
                "scope": "controlled_synthetic_drift_model_comparison",
                "decision_status": "human_review_required",
                "automatic_action_execution": False,
                "note": "Experimental forecasts only. V1 was tested under injected drift; no V1 safety margins or stable-regime validation. V0 is not a safe fallback for confirmed drift."}
@router.get("/evidence")
def model_evidence():

    try:
        _, _, rollout_report = validated_bytes()

        adaptation_report = json.loads(
            (
                ARTIFACTS
                / "model_adaptation_metrics.json"
            ).read_text(encoding="utf-8")
        )

        return {
            "adaptation": adaptation_report,
            "full_rollout": rollout_report,
            "data_mode": "synthetic_validation",
            "production_validated": False
        }

    except Exception as exc:

        raise HTTPException(
            status_code=503,
            detail=f"Model evidence unavailable: {exc}"
        ) from exc        
