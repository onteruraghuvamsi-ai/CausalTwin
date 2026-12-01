"""Benchmark CausalTwin stages in isolated copies; sample process-tree RSS."""
from pathlib import Path
from datetime import datetime, timezone
from tempfile import TemporaryDirectory
from time import perf_counter, sleep
import hashlib
import json
import os
import shutil
import subprocess
import sys

import psutil

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'benchmarks'
STAGES = [
    ('failure_prediction', 'failure_predictor.py'),
    ('causal_discovery', 'causal_discovery.py'),
    ('causal_refinement', 'causal_refinement.py'),
    ('structural_model', 'structural_model.py'),
    ('model_adaptation', 'model_adaptation.py'),
]


def fingerprints():
    result = {}
    for folder in ('data', 'artifacts'):
        for path in sorted((ROOT / folder).rglob('*')):
            if path.is_file():
                digest = hashlib.sha256()
                with path.open('rb') as f:
                    for block in iter(lambda: f.read(1024 * 1024), b''):
                        digest.update(block)
                result[path.relative_to(ROOT).as_posix()] = digest.hexdigest()
    return result


def benchmark(label, filename, log_path):
    # Every stage receives the same original inputs, not previous benchmark outputs.
    with TemporaryDirectory(prefix='causaltwin_benchmark_') as directory:
        workspace = Path(directory)
        for folder in ('backend', 'data', 'artifacts'):
            shutil.copytree(ROOT / folder, workspace / folder,
                            ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        env = os.environ.copy()
        env.pop('PYTHONPATH', None)
        env['PYTHONUNBUFFERED'] = '1'
        env['MPLBACKEND'] = 'Agg'
        peak = 0
        samples = 0
        peak_process_count = 0
        child_seen = False
        with log_path.open('w', encoding='utf-8') as log:
            start = perf_counter()
            process = subprocess.Popen(
                [sys.executable, '-u', str(workspace / 'backend' / filename)],
                cwd=workspace, env=env, stdout=log, stderr=subprocess.STDOUT,
            )
            try:
                monitored = psutil.Process(process.pid)
                while process.poll() is None:
                    try:
                        processes = [monitored] + monitored.children(recursive=True)
                        total_rss = 0
                        measured = 0
                        for item in processes:
                            try:
                                total_rss += item.memory_info().rss
                                measured += 1
                                if item.pid != monitored.pid:
                                    child_seen = True
                            except (psutil.NoSuchProcess, psutil.AccessDenied):
                                continue
                        if measured:
                            peak = max(peak, total_rss)
                            peak_process_count = max(peak_process_count, measured)
                            samples += 1
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass
                    sleep(0.1)
                returncode = process.wait()
                elapsed = perf_counter() - start
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
        return {
            'stage': label,
            'script': filename,
            'status': 'completed' if returncode == 0 else 'failed',
            'exit_code': returncode,
            'wall_time_seconds': round(elapsed, 3),
            'peak_process_tree_rss_mib': round(peak / 1024**2, 2) if samples else None,
            'peak_sampled_process_count': peak_process_count,
            'child_process_observed': child_seen,
            'memory_samples': samples,
            'log_file': log_path.relative_to(ROOT).as_posix(),
        }


def main():
    for folder in ('backend', 'data', 'artifacts'):
        if not (ROOT / folder).is_dir():
            raise SystemExit(f'Missing project folder: {folder}')
    for _, filename in STAGES:
        if not (ROOT / 'backend' / filename).is_file():
            raise SystemExit(f'Missing script: {filename}')
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    logs = OUTPUT / 'training_logs' / run_id
    logs.mkdir(parents=True)
    report_path = OUTPUT / 'training_benchmark_verified.json'
    original = fingerprints()
    report = {
        'project': 'CausalTwin',
        'run_id': run_id,
        'python': sys.version.split()[0],
        'timing_definition': 'Full script wall-clock time including startup, data loading, training/discovery, evaluation and artifact writing; excludes workspace copy',
        'memory_definition': 'Maximum sampled sum of RSS across launched Python process and its descendants, MiB, approximately 100 ms polling; shared pages may be counted more than once; not GPU or total system memory',
        'isolation': 'Separate temporary copy per stage using original data and artifact snapshots',
        'stages': [],
        'original_data_and_artifacts_preserved': None,
    }

    def save():
        report_path.write_text(json.dumps(report, indent=4, allow_nan=False), encoding='utf-8')

    print('=' * 65)
    print('CAUSALTWIN - TRAINING AND MEMORY BENCHMARK')
    print('=' * 65)
    try:
        for index, (label, filename) in enumerate(STAGES, 1):
            print(f'\n[{index}/{len(STAGES)}] {label}: running {filename}', flush=True)
            log_path = logs / f'{label}.log'
            try:
                row = benchmark(label, filename, log_path)
            except Exception as exc:
                row = {'stage': label, 'script': filename, 'status': 'failed', 'error': str(exc)}
            report['stages'].append(row)
            print(json.dumps(row, indent=2), flush=True)
            save()
    finally:
        report['original_data_and_artifacts_preserved'] = original == fingerprints()
        save()
    print('\nFINAL BENCHMARK SUMMARY')
    print('-' * 65)
    for row in report['stages']:
        print(f"{row['stage']:24s} {str(row.get('wall_time_seconds', 'N/A')):>10s} s | "
              f"{str(row.get('peak_process_tree_rss_mib', 'N/A')):>10s} MiB | {row['status']}")
    print('Original data and artifacts preserved:', report['original_data_and_artifacts_preserved'])
    print('Report:', report_path)
    if not report['original_data_and_artifacts_preserved'] or any(
        row['status'] != 'completed' for row in report['stages']
    ):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
