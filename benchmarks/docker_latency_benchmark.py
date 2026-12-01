"""Sequential localhost HTTP latency benchmark for the CausalTwin demo API.
Run with the backend serving on port 8000. No model switching or training.
"""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import statistics
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

OUTPUT = Path(__file__).resolve().parent / 'docker_latency_benchmark.json'


def request(base, path, payload=None, timeout=180):
    data = None if payload is None else json.dumps(payload).encode('utf-8')
    req = Request(base + path, data=data, headers={'Content-Type': 'application/json', 'Accept': 'application/json'}, method='GET' if data is None else 'POST')
    started = time.perf_counter()
    try:
        with urlopen(req, timeout=timeout) as response:
            raw = response.read()
            elapsed = (time.perf_counter() - started) * 1000
            result = json.loads(raw)
            if not isinstance(result, dict):
                raise ValueError('Expected a JSON object')
            return {'ok': True, 'http_status': response.status, 'latency_ms': round(elapsed, 3), 'response_bytes': len(raw)}, result
    except HTTPError as exc:
        return {'ok': False, 'http_status': exc.code, 'error': exc.read().decode('utf-8', errors='replace')[:500], 'latency_ms': round((time.perf_counter()-started)*1000, 3)}, None
    except (URLError, TimeoutError, OSError, ValueError) as exc:
        return {'ok': False, 'error': str(exc), 'latency_ms': round((time.perf_counter()-started)*1000, 3)}, None


def percentile(values, p):
    ordered = sorted(values)
    i = (len(ordered)-1)*p
    lo, hi = math.floor(i), math.ceil(i)
    return ordered[lo] + (ordered[hi]-ordered[lo])*(i-lo)


def valid(name, body):
    if name == 'health':
        return body.get('status') == 'healthy'
    if name == 'what_if':
        return body.get('status') == 'simulation_completed' and 'uncertainty' in body
    if name == 'optimizer':
        return body.get('optimization', {}).get('status') in {'feasible_intervention_found', 'no_feasible_intervention'} and 'explanation' in body
    if name == 'model_simulation':
        return body.get('model_version') == 'V0' and 'predicted_risk_pct' in body
    if name == 'reliability_guard':
        return bool(body) and 'detail' not in body
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url', default='http://127.0.0.1:8081')
    parser.add_argument('--repeats', type=int, default=10)
    parser.add_argument('--timeout', type=float, default=180)
    args = parser.parse_args()
    if args.repeats < 1 or args.timeout <= 0:
        parser.error('repeats and timeout must be positive')
    base = args.base_url.rstrip('/')
    status, health = request(base, '/api/health', timeout=args.timeout)
    if not status['ok'] or not valid('health', health):
        raise SystemExit(f'Backend not healthy: {status}')
    model_status, state = request(base, '/api/models/status', timeout=args.timeout)
    model_v0 = bool(model_status['ok'] and state.get('selected_experimental_model') == 'V0')
    settings = {'target_risk': 40, 'safety_margin': 10}
    cases = [
        ('health', '/api/health', None),
        ('what_if', '/api/simulate', {**settings, 'actions': [{'variable':'request_rate', 'percent':-25}]}),
        ('optimizer', '/api/optimize', settings),
        ('reliability_guard', '/api/validation/guard', {'scenario':'traffic_database_bottleneck', 'variable':'request_rate', 'percent':-30, 'target_risk':40}),
    ]
    if model_v0:
        cases.append(('model_simulation', '/api/models/simulate', {'scenario':'traffic_database_bottleneck','intervention':'traffic_minus_30'}))
    else:
        print('Skipping experimental model simulation: V0 was not confirmed selected. No model switch performed.', flush=True)
    report = {'project':'CausalTwin', 'generated_at':datetime.now(timezone.utc).isoformat(), 'base_url':base, 'measurement':'Sequential local HTTP request through receipt of complete response body; JSON decoding and checks excluded from successful latency.', 'first_sample_note':'First measured call per endpoint in this run, not guaranteed cold start. Health and model status were checked first.', 'repeats_after_first':args.repeats, 'timeout_seconds':args.timeout, 'model_simulation_v0_confirmed':model_v0, 'stages':[]}
    for name, path, payload in cases:
        print(f'\n{name}: {path}', flush=True)
        samples = []
        for i in range(args.repeats + 1):
            sample, body = request(base, path, payload, args.timeout)
            if sample['ok'] and not valid(name, body):
                sample.update(ok=False, error='Unexpected response structure or application status')
            sample['sample'] = i + 1
            samples.append(sample)
            print(f"  {i+1:2d}/{args.repeats+1}: {sample['latency_ms']:10.3f} ms | {'OK' if sample['ok'] else sample.get('error','FAILED')}", flush=True)
            # Avoid repeated requests to a failing endpoint, especially after timeouts.
            if not sample['ok']:
                break
        repeated = [x['latency_ms'] for x in samples[1:] if x['ok']]
        complete = len(samples) == args.repeats+1 and all(x['ok'] for x in samples)
        entry = {'stage':name,'endpoint':path,'request':payload,'status':'completed' if complete else 'incomplete','first_ms':samples[0]['latency_ms'] if samples[0]['ok'] else None,'successful_repeats':len(repeated),'median_ms':round(statistics.median(repeated),3) if repeated else None,'p95_ms':round(percentile(repeated,.95),3) if repeated else None,'min_ms':min(repeated) if repeated else None,'max_ms':max(repeated) if repeated else None,'samples':samples}
        report['stages'].append(entry)
        OUTPUT.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    print('\n'+'='*85)
    print(f"{'Stage':22} {'Status':12} {'First ms':>12} {'Median ms':>12} {'P95 ms':>12}")
    for row in report['stages']:
        fmt = lambda v: '-' if v is None else f'{v:.3f}'
        print(f"{row['stage']:22} {row['status']:12} {fmt(row['first_ms']):>12} {fmt(row['median_ms']):>12} {fmt(row['p95_ms']):>12}")
    print(f'\nReport saved: {OUTPUT}')
    if any(x['status'] != 'completed' for x in report['stages']) or not model_v0:
        print('Some measurements are incomplete or skipped. Do not treat them as successful benchmarks.')


if __name__ == '__main__':
    main()


