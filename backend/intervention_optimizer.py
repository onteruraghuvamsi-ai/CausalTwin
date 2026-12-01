
from pathlib import Path
from itertools import product
import json
import hashlib
import sys
import os
import tempfile
from collections import OrderedDict
from threading import RLock
from time import perf_counter

import joblib
import sklearn
import numpy as np
import pandas as pd

from intervention_engine import (
    load_model,
    simulate
)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ARTIFACT_DIR = ROOT / "artifacts"

TARGET_RISK = 40.0
SAFETY_MARGIN = 10.0
N_PATHS = 128
HORIZON = 40
WARMUP = 10
SEED = 809

COST_WEIGHTS = {
    "request_rate": 3.0,
    "cpu_capacity": 1.0,
    "db_capacity": 2.0
}

def calculate_cost(actions):

    return sum(
        COST_WEIGHTS[action["variable"]]
        * abs(action["percent"]) / 5
        for action in actions
    )


def generate_candidates():

    candidates = []

    for traffic, cpu, database in product(
        range(0, 36, 5),
        range(0, 51, 5),
        range(0, 26, 5)
    ):

        actions = []

        if traffic > 0:
            actions.append({
                "variable": "request_rate",
                "percent": -traffic
            })

        if cpu > 0:
            actions.append({
                "variable": "cpu_capacity",
                "percent": cpu
            })

        if database > 0:
            actions.append({
                "variable": "db_capacity",
                "percent": database
            })

        if len(actions) > 2:
            continue

        candidates.append({
            "actions": actions,
            "cost": calculate_cost(actions)
        })

    candidates.sort(
        key=lambda item: (
            item["cost"],
            len(item["actions"])
        )
    )

    return candidates


def describe_actions(actions):

    if not actions:
        return "No intervention"

    names = {
        "request_rate": "Traffic",
        "cpu_capacity": "CPU capacity",
        "db_capacity": "Database capacity"
    }

    return " + ".join(
        f"{names[action['variable']]} "
        f"{action['percent']:+g}%"
        for action in actions
    )


def check_training_support(
    bundle,
    future_inputs,
    actions
):

    warnings = []

    factors = {
        variable: 1.0
        for variable in bundle["external_inputs"]
    }

    for action in actions:

        factors[action["variable"]] *= (
            1 + action["percent"] / 100
        )

    for variable in bundle["external_inputs"]:

        values = (
            future_inputs[variable]
            .to_numpy(dtype=float)
            * factors[variable]
        )

        limits = bundle[
            "training_ranges"
        ][variable]

        outside = (
            (values < limits["minimum"])
            | (values > limits["maximum"])
        )

        if outside.any():

            warnings.append({
                "variable": variable,
                "outside_range_pct": float(
                    outside.mean() * 100
                )
            })

    return warnings


def summarize_simulation(result):

    probabilities = result[
        "probability_paths"
    ][:, WARMUP:]

    path_risks = (
        probabilities.mean(axis=1) * 100
    )

    return {
        "mean_risk_pct": float(
            path_risks.mean()
        ),

        "risk_p05_pct": float(
            np.quantile(path_risks, 0.05)
        ),

        "risk_p90_pct": float(
            np.quantile(path_risks, 0.90)
        ),

        "risk_p95_pct": float(
            np.quantile(path_risks, 0.95)
        )
    }


# Compact, context-specific cache: never stores model objects or full trajectories.
RISK_CACHE_PATH = ARTIFACT_DIR / "optimizer_risk_cache.json"
_CACHE_LOCK = RLock()
_CONTEXTS = OrderedDict()
_MAX_CONTEXTS = 4
_STAT_FIELDS = {"mean_risk_pct", "risk_p05_pct", "risk_p90_pct", "risk_p95_pct"}


def context_fingerprint(bundle, history, future_inputs, n_paths, seed):
    """Hash the model and exact inputs ONCE per search, not per candidate."""
    digest = hashlib.sha256()
    for name in (Path(__file__).name, "intervention_engine.py", "structural_model.py"):
        digest.update((Path(__file__).resolve().parent / name).read_bytes())
    digest.update(repr((sys.version, np.__version__, pd.__version__,
                        sklearn.__version__, joblib.__version__)).encode())
    digest.update(joblib.hash((bundle, history, future_inputs, n_paths,
                               seed, WARMUP)).encode())
    return digest.hexdigest()


def action_key(actions):
    return json.dumps(actions, sort_keys=True, separators=(",", ":"), allow_nan=False)


def valid_stats(stats):
    return (isinstance(stats, dict) and set(stats) == _STAT_FIELDS
            and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                    and np.isfinite(v) and 0 <= v <= 100 for v in stats.values())
            and stats["risk_p05_pct"] <= stats["risk_p90_pct"] <= stats["risk_p95_pct"])


def get_context_cache(key):
    with _CACHE_LOCK:
        if key in _CONTEXTS:
            _CONTEXTS.move_to_end(key)
            return _CONTEXTS[key]
        entries = {}
        try:
            saved = json.loads(RISK_CACHE_PATH.read_text(encoding="utf-8"))
            if saved.get("context_fingerprint") == key and saved.get("schema_version") == 1:
                entries = {k: v for k, v in saved["statistics"].items()
                           if valid_stats(v)}
                print(f"Optimizer: loaded {len(entries)} precomputed risk summaries", flush=True)
            else:
                print("Optimizer: precomputed cache belongs to a different context", flush=True)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            pass  # Missing or invalid cache: calculate normally.
        _CONTEXTS[key] = entries
        while len(_CONTEXTS) > _MAX_CONTEXTS:
            _CONTEXTS.popitem(last=False)
        return entries


def candidate_stats(bundle, history, future_inputs, actions, n_paths, seed,
                    cache, counters):
    key = action_key(actions)
    # The lock prevents duplicate computation by concurrent requests.
    with _CACHE_LOCK:
        if key in cache:
            counters["cache_hits"] += 1
            return cache[key].copy()
        result = simulate(bundle, history, future_inputs, interventions=actions,
                          n_paths=n_paths, seed=seed)
        stats = summarize_simulation(result)
        if not valid_stats(stats):
            raise ValueError("Invalid simulation risk statistics")
        cache[key] = stats.copy()
        counters["new_simulations"] += 1
        return stats


def precompute_cache():
    """Explicit offline operation. Does not modify existing benchmark artifacts."""
    bundle = load_model()
    history, future_inputs = load_demo_context(bundle)
    key = context_fingerprint(bundle, history, future_inputs, N_PATHS, SEED)
    cache = get_context_cache(key)
    counters = {"cache_hits": 0, "new_simulations": 0}
    supported = [c for c in generate_candidates()
                 if not check_training_support(bundle, future_inputs, c["actions"])]
    # Baseline is evaluated even if it falls outside the support range, as in optimize().
    actions_list = [[]] + [c["actions"] for c in supported if c["actions"]]
    started = perf_counter()
    print(f"Precomputing {len(actions_list)} risk summaries (including baseline)", flush=True)
    for index, actions in enumerate(actions_list, 1):
        candidate_stats(bundle, history, future_inputs, actions, N_PATHS, SEED,
                        cache, counters)
        if index == 1 or index % 5 == 0 or index == len(actions_list):
            print(f"[{index}/{len(actions_list)}] {describe_actions(actions)}", flush=True)
    payload = {"schema_version": 1, "context_fingerprint": key,
               "statistics": {action_key(a): cache[action_key(a)] for a in actions_list}}
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", delete=False,
                                         dir=ARTIFACT_DIR, suffix=".tmp") as stream:
            temp_path = Path(stream.name)
            json.dump(payload, stream, allow_nan=False, indent=2)
        os.replace(temp_path, RISK_CACHE_PATH)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()
    print(f"Cache saved: {RISK_CACHE_PATH}")
    print(f"New simulations: {counters['new_simulations']} | Cache hits: {counters['cache_hits']}")
    print(f"Precompute elapsed: {perf_counter() - started:.3f}s", flush=True)
    # Verify that default search uses the saved statistics, without overwriting reports.
    output, _ = optimize(bundle, history, future_inputs)
    print("Default recommendation:", output["recommendation"])


def optimize(
    bundle,
    history,
    future_inputs,
    target_risk=TARGET_RISK,
    safety_margin=SAFETY_MARGIN,
    n_paths=N_PATHS,
    seed=SEED,
    use_cache=True
):

    if not 0 < target_risk <= 100:
        raise ValueError(
            "Target risk must be between 0 and 100."
        )

    if not 0 <= safety_margin < target_risk:
        raise ValueError(
            "Invalid safety margin."
        )

    if len(future_inputs) <= WARMUP:
        raise ValueError(
            "Forecast horizon must exceed warmup."
        )

    if n_paths < 1:
        raise ValueError(
            "Path count must be positive."
        )

    effective_target = (
        target_risk - safety_margin
    )

    candidates = generate_candidates()

    started = perf_counter()
    counters = {"cache_hits": 0, "new_simulations": 0}
    cache = (get_context_cache(context_fingerprint(bundle, history, future_inputs,
                                                   n_paths, seed))
             if use_cache else {})
    baseline_stats = candidate_stats(bundle, history, future_inputs, [], n_paths,
                                     seed, cache, counters)

    baseline_risk = baseline_stats[
        "mean_risk_pct"
    ]

    print("\nOPTIMIZATION CONFIGURATION")
    print("=" * 65)

    print(f"Candidate combinations : {len(candidates)}")
    print(f"Baseline risk          : {baseline_risk:.2f}%")
    print(f"Requested target       : {target_risk:.2f}%")
    print(f"Safety margin          : {safety_margin:.2f} pp")
    print(f"Conservative target    : {effective_target:.2f}%")
    print(f"Monte Carlo paths      : {n_paths}")
    print(f"Forecast horizon       : {len(future_inputs)} minutes")

    evaluated = []
    recommendation = None
    best_supported = None

    skipped = 0
    simulated = 0

    print("\nSEARCHING INTERVENTIONS")
    print("=" * 65)

    for candidate in candidates:

        actions = candidate["actions"]
        cost = candidate["cost"]

        description = describe_actions(
            actions
        )

        warnings = check_training_support(
            bundle,
            future_inputs,
            actions
        )

        if warnings:

            skipped += 1

            evaluated.append({
                "intervention": description,
                "cost": cost,
                "status": "unsupported",
                "warnings": json.dumps(warnings)
            })

            continue

        if not actions:

            stats = baseline_stats.copy()

        else:

            stats = candidate_stats(bundle, history, future_inputs, actions,
                                    n_paths, seed, cache, counters)

        simulated += 1

        reduction = (
            baseline_risk
            - stats["mean_risk_pct"]
        )

        conservative_risk = (
            stats["risk_p90_pct"]
            + safety_margin
        )

        feasible = (
            conservative_risk <= target_risk
        )

        record = {
            "intervention": description,
            "actions": actions,
            "cost": float(cost),
            **stats,
            "conservative_risk_pct":
                float(conservative_risk),
            "risk_reduction_pp":
                float(reduction),
            "target_satisfied": bool(feasible),
            "status": (
                "feasible"
                if feasible
                else "target_not_met"
            )
        }

        evaluated.append(record)

        print(
            f"{description:38s} | "
            f"Cost={cost:5.1f} | "
            f"Risk={stats['mean_risk_pct']:6.2f}% | "
            f"P90={stats['risk_p90_pct']:6.2f}% | "
            f"{record['status']}",
            flush=True
        )

        if (
            best_supported is None
            or record["conservative_risk_pct"]
            < best_supported["conservative_risk_pct"]
        ):

            best_supported = record

        if feasible:

            recommendation = record
            break

    output = {
        "status": (
            "feasible_intervention_found"
            if recommendation is not None
            else "no_feasible_intervention"
        ),

        "target_risk_pct": float(target_risk),

        "safety_margin_pp": float(
            safety_margin
        ),

        "baseline": baseline_stats,

        "recommendation": recommendation,

        "best_supported_candidate":
            best_supported,

        "search_statistics": {
            "total_candidates": len(candidates),
            "simulated_candidates": simulated,
            "unsupported_candidates": skipped,
            "unexamined_candidates": (
                len(candidates)
                - simulated
                - skipped
            )
        },

        "configuration": {
            "cost_weights": COST_WEIGHTS,
            "step_size_pct": 5,
            "maximum_simultaneous_actions": 2,
            "monte_carlo_paths": n_paths,
            "forecast_horizon": len(future_inputs),
            "warmup_minutes": WARMUP,
            "strict_training_support": True
        }
    }

    output["performance"] = {
        **counters,
        "search_seconds": float(perf_counter() - started),
        "cache_enabled": bool(use_cache)
    }
    print("Optimizer performance:", output["performance"], flush=True)
    return output, pd.DataFrame(evaluated)


def load_demo_context(bundle):

    experiments = pd.read_csv(
        DATA_DIR / "intervention_trials.csv"
    )

    baseline = experiments[
        experiments["scenario"] == "baseline"
    ].sort_values("time_step")

    forecast_start = 140

    history = baseline[
        baseline["time_step"] < forecast_start
    ].tail(
        bundle["maximum_lag"]
    ).copy()

    future_inputs = baseline[
        baseline["time_step"].between(
            forecast_start,
            forecast_start + HORIZON - 1
        )
    ][
        bundle["external_inputs"]
    ].reset_index(drop=True)

    return history, future_inputs


def main():

    print("=" * 65)
    print("CAUSALTWIN - MINIMUM INTERVENTION OPTIMIZER")
    print("=" * 65)

    bundle = load_model()

    history, future_inputs = (
        load_demo_context(bundle)
    )

    output, candidates = optimize(
        bundle,
        history,
        future_inputs
    )

    with open(
        ARTIFACT_DIR / "optimization_results.json",
        "w"
    ) as file:

        json.dump(
            output,
            file,
            indent=4
        )

    candidates.to_csv(
        ARTIFACT_DIR / "optimization_candidates.csv",
        index=False
    )

    print("\nFINAL RECOMMENDATION")
    print("=" * 65)

    recommendation = output[
        "recommendation"
    ]

    if recommendation is not None:

        print(
            "Recommended action :",
            recommendation["intervention"]
        )

        print(
            f"Baseline risk      : "
            f"{output['baseline']['mean_risk_pct']:.2f}%"
        )

        print(
            f"Predicted risk     : "
            f"{recommendation['mean_risk_pct']:.2f}%"
        )

        print(
            f"Risk reduction     : "
            f"{recommendation['risk_reduction_pp']:.2f} pp"
        )

        print(
            f"Conservative risk  : "
            f"{recommendation['conservative_risk_pct']:.2f}%"
        )

        print(
            f"Intervention cost  : "
            f"{recommendation['cost']:.2f} units"
        )

        print("Risk target met    : YES")
        print("Training support   : PASSED")

    else:

        print(
            "No supported intervention satisfies "
            "the conservative risk target."
        )

        best = output[
            "best_supported_candidate"
        ]

        if best is not None:

            print(
                "Best tested alternative:",
                best["intervention"]
            )

            print(
                f"Predicted risk: "
                f"{best['mean_risk_pct']:.2f}%"
            )

        print(
            "Human review required."
        )

    print("\nSEARCH STATISTICS")
    print("-" * 65)

    for key, value in output[
        "search_statistics"
    ].items():

        print(f"{key:28s}: {value}")

    print("\n" + "=" * 65)
    print("MINIMUM INTERVENTION OPTIMIZER READY")
    print("=" * 65)

    print(
        f"Artifacts saved in: {ARTIFACT_DIR}"
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["--precompute-cache"]:
        precompute_cache()
    elif not sys.argv[1:]:
        main()
    else:
        raise SystemExit("Usage: python intervention_optimizer.py [--precompute-cache]")
