#!/usr/bin/env python3
"""Read-only verification of the published CUDA/FP32 Jetson result protocol.

Uses only the standard library. Checks saved artifact integrity and recorded
conditions; does not rerun inference, read prediction arrays, or independently
reintegrate raw sensor samples. Keep the original logs for a scientific audit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys


OUTPUTS = ('probabilities', 'routing', 'expert_probabilities')
TIMING_METRICS = ('host_latency_mean_ms', 'host_latency_p50_ms',
                  'host_latency_p95_ms', 'throughput_images_per_second')
ENERGY_METRICS = ('idle_rail_power_w', 'active_rail_power_w',
                  'rail_energy_per_image_j', 'incremental_rail_energy_per_image_j')
CONDITIONS = tuple((dataset, variant, 42)
                   for dataset in ('bdd100k', 'nuimages')
                   for variant in ('conventional', 'revised'))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(value, label, minimum=None):
    require(type(value) in (int, float) and math.isfinite(value),
            f'{label} must be a finite number; got {value!r}')
    if minimum is not None:
        require(value >= minimum, f'{label} must be >= {minimum}; got {value}')
    return value


def close(actual, expected, label):
    number(actual, label)
    require(math.isclose(actual, expected, rel_tol=1e-6, abs_tol=1e-8),
            f'{label} is inconsistent: recorded {actual}, calculated {expected}')


def read_json(path):
    try:
        value = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise ValueError(f'Cannot read {path.name}: {exc}') from exc
    require(isinstance(value, dict), f'{path.name} must contain a JSON object')
    return value


def sha256(path):
    require(path.is_file(), f'Missing required file: {path.name}')
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def verify_window(window, start, end, label):
    require(isinstance(window, dict), f'{label} must contain integrated power data')
    close(window.get('start_monotonic_seconds'), start, label + '.start')
    close(window.get('end_monotonic_seconds'), end, label + '.end')
    close(window.get('duration_seconds'), end - start, label + '.duration')
    count = window.get('samples_in_window')
    require(type(count) is int and count >= 3, f'{label} needs at least three power samples')
    watts = number(window.get('mean_watts'), label + '.mean_watts', 0)
    close(window.get('joules'), watts * (end - start), label + '.joules')


def verify_run(directory, *, accuracy_only=False, expected=None):
    """Return verified metadata and warnings, or raise ValueError on failure."""
    directory = Path(directory)
    require(not (directory / 'FAILED.json').exists(), 'FAILED.json exists; preserve and inspect this failed run')
    done = read_json(directory / 'COMPLETED.json')
    for filename, key in (('metadata.json', 'metadata_sha256'),
                          ('predictions.npz', 'predictions_sha256'),
                          ('benchmark.json', 'benchmark_sha256')):
        require(sha256(directory / filename) == done.get(key), f'{filename}: completion SHA-256 mismatch')
    if done.get('benchmark_csv_sha256') is not None:
        require(sha256(directory / 'benchmark.csv') == done['benchmark_csv_sha256'],
                'benchmark.csv: completion SHA-256 mismatch')
    meta = read_json(directory / 'metadata.json')
    benchmark = read_json(directory / 'benchmark.json')
    for source, name in ((done, 'COMPLETED.json'), (meta, 'metadata.json')):
        require(source.get('n') == 1000 and source.get('scope') == 'paired_subset',
                f'{name}: expected n=1000 and scope=paired_subset')
    identity = (meta.get('dataset'), meta.get('variant'), meta.get('seed'))
    require(identity in CONDITIONS, f'Unexpected dataset/variant/seed: {identity}')
    if expected is not None:
        require(identity == expected, f'Expected {expected}, metadata identifies {identity}')
    require(meta.get('predictions_sha256') == done['predictions_sha256'],
            'metadata.json predictions_sha256 differs from completion record')
    require(meta.get('smoke') is False and meta.get('cpu_integration_check') is False,
            'Expected a full trained GPU run, not a smoke or CPU integration check')
    require(meta.get('batch_size') == 1, 'metadata.json: expected batch_size=1')
    require(meta.get('requested_provider') == 'CUDAExecutionProvider',
            'Expected requested_provider=CUDAExecutionProvider')
    require('CUDAExecutionProvider' in (meta.get('session_providers') or []),
            'CUDAExecutionProvider missing from initialized session providers')
    precision = meta.get('precision_policy') or {}
    require(precision.get('onnx_io_precision') == 'FP32', 'Expected FP32 ONNX input/output')
    require(precision.get('cuda_use_tf32_effective') == '0',
            'Effective CUDA TF32 must be disabled (cuda_use_tf32_effective="0")')
    options = (meta.get('provider_options') or {}).get('CUDAExecutionProvider') or {}
    require(options.get('use_tf32') == '0', 'CUDA provider options must confirm use_tf32="0"')
    fixture = meta.get('fixture_parity') or {}
    require(fixture.get('passed') is True, 'fixture_parity.passed must be true; completion alone does not certify parity')
    for name in OUTPUTS:
        result = (fixture.get('outputs') or {}).get(name) or {}
        require(result.get('allclose') is True, f'Fixture output {name} did not pass allclose')
        number(result.get('max_abs_error'), 'fixture.' + name + '.max_abs_error', 0)
    counts = (meta.get('profile_audit') or {}).get('provider_node_event_counts') or {}
    require(number(counts.get('CUDAExecutionProvider'), 'CUDA profile node events', 0) > 0,
            'No observed CUDA execution events in the recorded provider audit')
    warnings = []
    if counts.get('CPUExecutionProvider', 0):
        warnings.append('CPU node events were observed; inspect and disclose mixed provider placement.')
    if accuracy_only:
        require(benchmark.get('skipped') is True, '--accuracy-only expects a --skip-benchmark validation run')
        return {'metadata': meta, 'warnings': warnings}

    require(benchmark.get('skipped') is False, 'Benchmark was skipped; use a completed measured run')
    require(done.get('benchmark_csv_sha256') is not None, 'Missing completion hash for benchmark.csv')
    require(benchmark.get('shortened_protocol') is False, 'Shortened measurement protocol is not accepted')
    for key, value in (('batch_size', 1), ('resident_buffer_images', 32),
                       ('power_rail', 'VDD_IN'), ('power_interval_ms', 100),
                       ('idle_seconds_per_repeat', 30), ('warmup_seconds', 30),
                       ('requested_active_seconds_per_repeat', 60)):
        require(benchmark.get(key) == value, f'benchmark.json: expected {key}={value!r}')
    repeats = benchmark.get('repeats')
    require(isinstance(repeats, list) and len(repeats) == 3, 'Expected exactly three benchmark repetitions')
    for index, row in enumerate(repeats, 1):
        label = f'repeat {index}'
        require(isinstance(row, dict) and row.get('repeat') == index, f'{label}: invalid repetition index')
        require(row.get('batch_size') == 1, f'{label}: expected batch_size=1')
        count = row.get('completed_images')
        require(type(count) is int and count > 0, f'{label}: completed_images must be a positive integer')
        for phase, minimum in (('idle', 30), ('warmup', 30), ('active', 60)):
            start = number(row.get(phase + '_start_monotonic_seconds'), label + '.' + phase + '_start', 0)
            end = number(row.get(phase + '_end_monotonic_seconds'), label + '.' + phase + '_end', 0)
            require(end - start >= minimum - 1e-6, f'{label}: {phase} window is shorter than {minimum} seconds')
        duration = row['active_end_monotonic_seconds'] - row['active_start_monotonic_seconds']
        close(row.get('active_duration_seconds'), duration, label + '.active_duration_seconds')
        for metric in TIMING_METRICS:
            require(number(row.get(metric), label + '.' + metric, 0) > 0,
                    f'{label}: {metric} must be positive')
        close(row['throughput_images_per_second'], count / duration, label + '.throughput')
        energy = row.get('energy')
        require(isinstance(energy, dict), f'{label}: missing integrated energy data')
        for metric in ENERGY_METRICS:
            number(energy.get(metric), label + '.' + metric,
                   None if metric == 'incremental_rail_energy_per_image_j' else 0)
        for phase in ('idle', 'active'):
            window = energy.get(phase + '_window')
            verify_window(window, row[phase + '_start_monotonic_seconds'],
                          row[phase + '_end_monotonic_seconds'], label + '.' + phase + '_window')
            close(energy[phase + '_rail_power_w'], window['mean_watts'], label + '.' + phase + '_power')
        joules = energy['active_window']['joules']
        close(energy.get('active_rail_energy_j'), joules, label + '.active_rail_energy_j')
        close(energy['rail_energy_per_image_j'], joules / count, label + '.rail_energy_per_image_j')
        incremental = (joules - energy['idle_rail_power_w'] * duration) / count
        close(energy['incremental_rail_energy_per_image_j'], incremental, label + '.incremental_energy')
        require(energy.get('incremental_energy_negative') is (incremental < 0),
                f'{label}: incorrect incremental_energy_negative flag')
        if incremental < 0:
            warnings.append(f'{label}: negative incremental energy retained; inspect the idle baseline.')
    summary = benchmark.get('summary')
    require(isinstance(summary, dict), 'Missing benchmark summary')
    for metric in TIMING_METRICS + ENERGY_METRICS:
        require(metric in summary, f'Missing summary metric: {metric}')
        values = [row[metric] if metric in TIMING_METRICS else row['energy'][metric] for row in repeats]
        require(isinstance(summary[metric], dict), f'summary.{metric} must be an object')
        close(summary[metric].get('mean'), statistics.mean(values), 'summary.' + metric + '.mean')
        close(summary[metric].get('repeat_sample_sd'), statistics.stdev(values), 'summary.' + metric + '.repeat_sample_sd')
    for metric, values in summary.items():
        require(isinstance(values, dict), f'summary.{metric} must be an object')
        for key, value in values.items():
            number(value, f'summary.{metric}.{key}')
    return {'metadata': meta, 'warnings': warnings}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--root', type=Path, help='Four-condition result root (default: results/fp32)')
    group.add_argument('--single', type=Path, help='Verify one seed42 result directory')
    parser.add_argument('--accuracy-only', action='store_true', help='With --single, verify a --skip-benchmark preflight')
    args = parser.parse_args(argv)
    if args.accuracy_only and args.single is None:
        parser.error('--accuracy-only requires --single')
    root = args.root or Path('results/fp32')
    paths = [(args.single, None)] if args.single else [
        (root / dataset / variant / f'seed{seed}', (dataset, variant, seed))
        for dataset, variant, seed in CONDITIONS]
    failed = False
    for path, expected in paths:
        try:
            result = verify_run(path, accuracy_only=args.accuracy_only, expected=expected)
            for warning in result['warnings']:
                print(f'WARNING {path}: {warning}', file=sys.stderr)
            print(f'PASS {path}: hashes, CUDA/FP32 and fixture parity' +
                  (' (accuracy only; no benchmark verified)' if args.accuracy_only else ', three timing/energy repetitions'))
        except (OSError, ValueError, TypeError, KeyError) as exc:
            print(f'FAIL {path}: {exc}', file=sys.stderr)
            failed = True
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
