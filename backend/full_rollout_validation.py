"""Step 12H: compare frozen V0 and adapted failure mechanism in full rollouts.
Copy into CausalTwin/backend. Does not activate or overwrite either model.
"""
from pathlib import Path
from copy import deepcopy
import hashlib
import json

# Import existing engine first to retain its thread settings.
from intervention_engine import load_model, simulate as twin_simulate
from structural_model import make_features, predict_mechanism

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from simulator import simulate as oracle_simulate
from advanced_validation import SCENARIOS, FORECAST_START, FORECAST_END, WARMUP
from reliability_engine import OPERATIONAL_ACTIONS
from model_adaptation import CANDIDATE_FEATURES
from shadow_validation import reference_drift_probability

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / 'artifacts'
SEEDS = [9601, 9602, 9603, 9604]
N_PATHS = 128
RISK_TARGET = 40.0
MIN_IMPROVEMENT = 5.0
MAX_SCENARIO_DEGRADATION = 5.0
REGRET_TOLERANCE = 0.1
UPSTREAM_EXCLUSIONS = {'service_failure', 'alert_score'}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read_json(name):
    return json.loads((ARTIFACTS / name).read_text(encoding='utf-8'))


def sha256(name):
    return hashlib.sha256((ARTIFACTS / name).read_bytes()).hexdigest()


class NamedFeatureClassifier:
    """Adapt the existing ndarray-based simulator to the named-column pipeline."""
    def __init__(self, model, features):
        self.model = model
        self.features = list(features)

    def predict_proba(self, X):
        return self.model.predict_proba(pd.DataFrame(X, columns=self.features))


def build_candidate(original, artifact):
    names = list(artifact['features'])
    require(names == list(CANDIDATE_FEATURES), 'Unexpected candidate feature order')
    model = artifact['model']
    require(list(model.feature_names_in_) == names, 'Pipeline feature names mismatch')
    require(list(model.classes_) == [0, 1], 'Unexpected failure class order')
    terms = []
    for name in names:
        source, lag = name.rsplit('_lag_', 1)
        lag = int(lag)
        require(source in original['nodes'] and 1 <= lag <= original['maximum_lag'],
                f'Invalid feature term: {name}')
        terms.append((source, lag, None))

    # Ensure the experiment isolates the failure mechanism. The synthetic drift
    # reference changes failure only, and does not regenerate upstream variables.
    for node in original['internal_nodes']:
        if node in UPSTREAM_EXCLUSIONS:
            continue
        for source, lag, denominator in original['mechanisms'][node]['terms']:
            require(source not in UPSTREAM_EXCLUSIONS and denominator not in UPSTREAM_EXCLUSIONS,
                    f'Unexpected feedback from failure/alerts into {node}')
    require(all(source not in UPSTREAM_EXCLUSIONS for source, _, _ in terms),
            'Candidate failure mechanism unexpectedly depends on failure/alerts')

    candidate = deepcopy(original)
    parents = [(source, lag) for source, lag, _ in terms]
    candidate['mechanisms']['service_failure'] = {
        **candidate['mechanisms']['service_failure'],
        'model': NamedFeatureClassifier(model, names),
        'parents': parents,
        'terms': terms,
    }
    candidate['parents']['service_failure'] = parents
    # Graph metadata and V0 metrics are deliberately not promoted: this bundle
    # is temporary, used only by simulate(), and never serialized or activated.
    return candidate


def check_adapter(candidate, artifact, history):
    mechanism = candidate['mechanisms']['service_failure']
    def get_value(source, lag):
        return np.array([history[source].iloc[-lag]], dtype=float)
    X = make_features(get_value, mechanism['terms'])
    expected = artifact['model'].predict_proba(
        pd.DataFrame(X, columns=artifact['features']))[:, 1]
    np.testing.assert_allclose(predict_mechanism(mechanism, X, 'service_failure'),
                               expected, rtol=0, atol=1e-12)


def risk(result):
    paths = np.asarray(result['probability_paths'])[:, WARMUP:]
    require(paths.size > 0 and np.isfinite(paths).all(), 'Invalid probability paths')
    require(((paths >= 0) & (paths <= 1)).all(), 'Probability outside [0,1]')
    means = paths.mean(axis=1) * 100
    return float(means.mean()), float(np.quantile(means, 0.90))


def oracle_risk(data, monitor):
    p = reference_drift_probability(data, monitor)
    p = p[FORECAST_START + WARMUP:FORECAST_END]
    require(len(p) == FORECAST_END - FORECAST_START - WARMUP and np.isfinite(p).all(),
            'Invalid reference probabilities')
    return float(p.mean() * 100)


def evaluate_case(original, candidate, artifact, monitor, scenario, events, seed):
    base, _ = oracle_simulate(n=400, seed=seed, forced_events=events)
    lag = original['maximum_lag']
    external = original['external_inputs']
    history = base.iloc[FORECAST_START-lag:FORECAST_START].copy()
    future = base.iloc[FORECAST_START:FORECAST_END][external].reset_index(drop=True)
    check_adapter(candidate, artifact, history)
    rows = []
    baseline = None
    baseline_supported = None
    for name, action in {'baseline': None, **OPERATIONAL_ACTIONS}.items():
        reference = base
        if action is not None:
            reference, _ = oracle_simulate(n=400, seed=seed, forced_events=events,
                intervention={**action, 'start': FORECAST_START, 'end': FORECAST_END})
            # Verify same pre-action inputs and upstream state. No future internal
            # values from this reference are passed into either learned rollout.
            columns = [n for n in original['nodes'] if n not in UPSTREAM_EXCLUSIONS]
            np.testing.assert_allclose(base[columns].iloc[:FORECAST_START],
                reference[columns].iloc[:FORECAST_START], atol=1e-8, rtol=0)
            expected = future.copy()
            expected[action['variable']] *= 1 + action['percent'] / 100
            np.testing.assert_allclose(expected.to_numpy(),
                reference.iloc[FORECAST_START:FORECAST_END][external].to_numpy(),
                atol=1e-8, rtol=1e-9,
                err_msg=f'Oracle/twin external intervention mismatch: {name}')

        args = dict(history=history, future_inputs=future,
                    interventions=[] if action is None else [action],
                    n_paths=N_PATHS, seed=120000 + seed)
        v0 = twin_simulate(original, **args)
        v1 = twin_simulate(candidate, **args)
        # Common random numbers + unchanged upstream mechanisms should give
        # identical upstream summaries. Candidate changes failure and alerts only.
        columns = [n for n in original['nodes'] if n not in UPSTREAM_EXCLUSIONS]
        np.testing.assert_allclose(v0['summary'][columns], v1['summary'][columns],
                                   atol=1e-10, rtol=0)
        require(v0['range_warnings'] == v1['range_warnings'], 'Support checks disagree')
        actual = oracle_risk(reference, monitor)
        old, old_p90 = risk(v0)
        new, new_p90 = risk(v1)
        supported = not bool(v0['range_warnings'])
        if baseline is None:
            baseline = (actual, old, new)
            baseline_supported = supported
        row = dict(scenario=scenario, seed=seed, intervention=name,
                   oracle_risk_pct=actual, original_risk_pct=old,
                   candidate_risk_pct=new, original_p90_pct=old_p90,
                   candidate_p90_pct=new_p90,
                   training_support_passed=bool(baseline_supported and supported),
                   range_warnings=json.dumps(v0['range_warnings']))
        row['oracle_effect_pp'] = baseline[0] - actual
        for label, value, baseline_value in [('original', old, baseline[1]),
                                               ('candidate', new, baseline[2])]:
            effect = baseline_value - value
            row[f'{label}_effect_pp'] = effect
            row[f'{label}_effect_error_pp'] = abs(effect - row['oracle_effect_pp'])
            row[f'{label}_risk_error_pp'] = abs(value - actual)
            row[f'{label}_false_safe'] = bool(value <= RISK_TARGET < actual)
        rows.append(row)
    return pd.DataFrame(rows)


def rankings(results):
    rows = []
    for (scenario, seed), frame in results.groupby(['scenario', 'seed']):
        for scope in ['all', 'supported_only']:
            pool = frame if scope == 'all' else frame[frame.training_support_passed]
            for label in ['original', 'candidate']:
                if pool.empty:
                    rows.append(dict(scenario=scenario, seed=int(seed), scope=scope,
                        model=label, selected_action=None, oracle_best=None, regret_pp=None))
                    continue
                best = pool.loc[pool.oracle_risk_pct.idxmin()]
                selected = pool.loc[pool[f'{label}_risk_pct'].idxmin()]
                rows.append(dict(scenario=scenario, seed=int(seed), scope=scope,
                    model=label, selected_action=selected.intervention,
                    oracle_best=best.intervention,
                    regret_pp=max(0., float(selected.oracle_risk_pct-best.oracle_risk_pct))))
    return pd.DataFrame(rows)


def summarize(frame):
    if frame.empty:
        return {'evaluations': 0}
    result = {'evaluations': len(frame)}
    for label in ['original', 'candidate']:
        for metric in ['effect_error_pp', 'risk_error_pp']:
            result[f'{label}_{metric}'] = float(frame[f'{label}_{metric}'].mean())
        result[f'{label}_false_safe_count'] = int(frame[f'{label}_false_safe'].sum())
        accepted = int((frame[f'{label}_risk_pct'] <= RISK_TARGET).sum())
        result[f'{label}_below_target_count'] = accepted
        result[f'{label}_false_safe_rate_pct'] = (
            100 * result[f'{label}_false_safe_count'] / accepted if accepted else None)
    old = result['original_effect_error_pp']
    result['relative_effect_error_improvement_pct'] = (
        100 * (1-result['candidate_effect_error_pp']/old) if old > 1e-12 else None)
    return result


def chart(summary):
    x = np.arange(len(summary))
    fig, ax = plt.subplots(figsize=(14, 7))
    for offset, label, color in [(-.18, 'original', '#64748b'), (.18, 'candidate', '#14b8a6')]:
        bars = ax.bar(x+offset, summary[f'{label}_effect_error_pp'], .36,
                      label='Original V0' if label=='original' else 'Adapted candidate', color=color)
        ax.bar_label(bars, fmt='%.2f', padding=3)
    ax.set_xticks(x, [s.replace('_', '\n') for s in summary.index])
    ax.set_ylabel('Mean absolute intervention effect error (pp)')
    ax.set_title('CausalTwin - Full Monte Carlo Rollout Validation', fontweight='bold')
    ax.legend(); ax.grid(axis='y', alpha=.2); ax.margins(y=.18)
    fig.tight_layout(); fig.savefig(ARTIFACTS/'full_rollout_comparison.png', dpi=200)
    plt.close(fig)


def main():
    print('='*70+'\nCAUSALTWIN - FULL CAUSAL ROLLOUT VALIDATION\n'+'='*70)
    original_hash = sha256('structural_causal_model.pkl')
    candidate_hash = sha256('adaptation_candidate.pkl')
    adaptation = read_json('model_adaptation_metrics.json')
    shadow = read_json('shadow_validation_metrics.json')
    require(adaptation['candidate_approved_for_shadow_testing'], 'Adaptation gate failed')
    require(shadow['shadow_validation_passed'], 'Shadow validation gate failed')
    artifact = joblib.load(ARTIFACTS/'adaptation_candidate.pkl')
    require(artifact['approved_for_shadow_testing'], 'Candidate artifact not approved')
    require(artifact['original_model_sha256'] == adaptation['original_model_sha256'] == original_hash,
            'Original model fingerprint mismatch')
    original = load_model()
    candidate = build_candidate(original, artifact)
    monitor = joblib.load(ARTIFACTS/'drift_reference_model.pkl')
    print('Original terms:', original['mechanisms']['service_failure']['terms'])
    print('Candidate terms:', candidate['mechanisms']['service_failure']['terms'])
    print('Candidate pipeline adapter ready. Active model unchanged.')
    frames = []
    count = 0
    for scenario, events in SCENARIOS.items():
        for seed in SEEDS:
            count += 1
            print(f'[{count}/{len(SCENARIOS)*len(SEEDS)}] {scenario} | Seed={seed}', flush=True)
            frame = evaluate_case(original, candidate, artifact, monitor, scenario, events, seed)
            frames.append(frame)
            print(frame[['intervention','oracle_risk_pct','original_risk_pct','candidate_risk_pct',
                         'training_support_passed']].round(3).to_string(index=False), flush=True)
    results = pd.concat(frames, ignore_index=True)
    operational = results[results.intervention != 'baseline'].copy()
    supported = operational[operational.training_support_passed]
    all_metrics = summarize(operational)
    supported_metrics = summarize(supported)
    cols = [f'{model}_{metric}' for model in ['original','candidate']
            for metric in ['effect_error_pp','risk_error_pp']]
    summary = operational.groupby('scenario')[cols].mean()
    decisions = rankings(results)
    all_decisions = decisions[decisions.scope == 'all']
    regret = {label: float(all_decisions.loc[all_decisions.model==label, 'regret_pp'].mean())
              for label in ['original','candidate']}
    max_degradation = float((summary.candidate_effect_error_pp-summary.original_effect_error_pp).max())
    improvement = all_metrics['relative_effect_error_improvement_pct']
    original_preserved = sha256('structural_causal_model.pkl') == original_hash
    candidate_preserved = sha256('adaptation_candidate.pkl') == candidate_hash
    checks = {
        'all_expected_evaluations_completed': len(results)==len(SCENARIOS)*len(SEEDS)*(1+len(OPERATIONAL_ACTIONS)),
        'minimum_effect_improvement_met': improvement is not None and improvement >= MIN_IMPROVEMENT,
        'scenario_degradation_limit_met': max_degradation <= MAX_SCENARIO_DEGRADATION,
        'mean_risk_error_not_increased': all_metrics['candidate_risk_error_pp'] <= all_metrics['original_risk_error_pp'],
        'false_safe_count_not_increased': all_metrics['candidate_false_safe_count'] <= all_metrics['original_false_safe_count'],
        'mean_regret_not_materially_increased': regret['candidate'] <= regret['original'] + REGRET_TOLERANCE,
        'original_model_preserved': original_preserved,
        'candidate_artifact_preserved': candidate_preserved,
    }
    checks = {k: bool(v) for k,v in checks.items()}
    metrics = {
        'validation_mode': 'Full learned rollout with planned external inputs under synthetic failure drift',
        'test_seeds': SEEDS, 'incident_cases': count, 'evaluations_per_model': len(results),
        'monte_carlo_paths': N_PATHS, 'forecast_horizon': FORECAST_END-FORECAST_START,
        'warmup': WARMUP, 'risk_target_pct': RISK_TARGET,
        'all_operational_actions': all_metrics, 'supported_only': supported_metrics,
        'training_support_rate_pct': float(100*len(supported)/len(operational)),
        'maximum_scenario_degradation_pp': max_degradation,
        'mean_action_regret_pp': regret,
        'approval_checks': checks, 'full_rollout_validation_passed': all(checks.values()),
        'original_model_sha256': original_hash, 'candidate_sha256': candidate_hash,
        'active_model_replaced': False, 'production_validated': False,
        'stable_regime_evaluated': False, 'reliability_guard_recalibrated': False,
        'shadow_candidate_fingerprint_verified': False,
    }
    results.to_csv(ARTIFACTS/'full_rollout_results.csv', index=False)
    summary.to_csv(ARTIFACTS/'full_rollout_scenario_summary.csv')
    decisions.to_csv(ARTIFACTS/'full_rollout_action_rankings.csv', index=False)
    (ARTIFACTS/'full_rollout_metrics.json').write_text(json.dumps(metrics, indent=4, allow_nan=False), encoding='utf-8')
    chart(summary)
    print('\nSCENARIO PERFORMANCE\n'+'='*70)
    print(summary.round(4).to_string())
    print('\nFINAL FULL ROLLOUT VALIDATION\n'+'='*70)
    print(json.dumps(metrics, indent=4, allow_nan=False))
    print('\nFULL ROLLOUT EXPERIMENT COMPLETED')
    print('Artifacts saved in:', ARTIFACTS)


if __name__ == '__main__':
    main()
