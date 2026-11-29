"""Reject completed artifacts that fail the scientific deployment conditions."""
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


_path = Path(__file__).resolve().parents[1] / 'scripts' / 'verify_jetson_results.py'
_spec = importlib.util.spec_from_file_location('verify_jetson_results', _path)
verifier = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(verifier)


def write_result(path, *, fixture=True, skipped=False, corrupt_energy=False):
    path.mkdir()
    predictions = b'fixture prediction payload; integrity only, no model needed'
    prediction_hash = hashlib.sha256(predictions).hexdigest()
    meta = {'dataset': 'bdd100k', 'variant': 'revised', 'seed': 42, 'n': 1000,
            'scope': 'paired_subset', 'predictions_sha256': prediction_hash,
            'smoke': False, 'cpu_integration_check': False, 'batch_size': 1,
            'requested_provider': 'CUDAExecutionProvider',
            'session_providers': ['CUDAExecutionProvider', 'CPUExecutionProvider'],
            'precision_policy': {'onnx_io_precision': 'FP32', 'cuda_use_tf32_effective': '0'},
            'provider_options': {'CUDAExecutionProvider': {'use_tf32': '0'}},
            'fixture_parity': {'passed': fixture, 'outputs': {
                name: {'allclose': fixture, 'max_abs_error': 1e-8} for name in verifier.OUTPUTS}},
            'profile_audit': {'provider_node_event_counts': {'CUDAExecutionProvider': 760}}}
    repeats = []
    for index in range(1, 4):
        start = float(120 * index)
        idle = {'start_monotonic_seconds': start, 'end_monotonic_seconds': start + 30,
                'duration_seconds': 30.0, 'mean_watts': 2.0, 'joules': 60.0, 'samples_in_window': 300}
        active = {'start_monotonic_seconds': start + 60, 'end_monotonic_seconds': start + 120,
                  'duration_seconds': 60.0, 'mean_watts': 6.0, 'joules': 360.0, 'samples_in_window': 600}
        repeats.append({'repeat': index, 'batch_size': 1, 'completed_images': 1200,
                        'idle_start_monotonic_seconds': start, 'idle_end_monotonic_seconds': start + 30,
                        'warmup_start_monotonic_seconds': start + 30, 'warmup_end_monotonic_seconds': start + 60,
                        'active_start_monotonic_seconds': start + 60, 'active_end_monotonic_seconds': start + 120,
                        'active_duration_seconds': 60.0, 'host_latency_mean_ms': 50.0,
                        'host_latency_p50_ms': 49.0, 'host_latency_p95_ms': 51.0,
                        'throughput_images_per_second': 20.0,
                        'energy': {'idle_rail_power_w': 2.0, 'active_rail_power_w': 6.0,
                                   'active_rail_energy_j': 360.0, 'rail_energy_per_image_j': 0.3,
                                   'incremental_rail_energy_per_image_j': 0.2,
                                   'incremental_energy_negative': False,
                                   'idle_window': idle, 'active_window': active}})
    summary = {}
    for metric in verifier.TIMING_METRICS + verifier.ENERGY_METRICS:
        value = repeats[0][metric] if metric in verifier.TIMING_METRICS else repeats[0]['energy'][metric]
        summary[metric] = {'mean': value, 'repeat_sample_sd': 0.0}
    if corrupt_energy:
        repeats[1]['energy']['rail_energy_per_image_j'] = 42.0
    benchmark = {'skipped': skipped, 'shortened_protocol': False, 'batch_size': 1,
                 'resident_buffer_images': 32, 'power_rail': 'VDD_IN', 'power_interval_ms': 100,
                 'idle_seconds_per_repeat': 30.0, 'warmup_seconds': 30.0,
                 'requested_active_seconds_per_repeat': 60.0,
                 'repeats': [] if skipped else repeats, 'summary': {} if skipped else summary}
    (path / 'predictions.npz').write_bytes(predictions)
    (path / 'metadata.json').write_text(json.dumps(meta))
    (path / 'benchmark.json').write_text(json.dumps(benchmark))
    (path / 'benchmark.csv').write_text('independent CSV integrity fixture\n')
    done = {'n': 1000, 'scope': 'paired_subset'}
    for filename, key in [('predictions.npz', 'predictions_sha256'), ('metadata.json', 'metadata_sha256'),
                          ('benchmark.json', 'benchmark_sha256'), ('benchmark.csv', 'benchmark_csv_sha256')]:
        done[key] = hashlib.sha256((path / filename).read_bytes()).hexdigest()
    (path / 'COMPLETED.json').write_text(json.dumps(done))
    return path


def test_valid_complete_protocol_passes(tmp_path):
    result = verifier.verify_run(write_result(tmp_path / 'valid'))
    assert result['metadata']['n'] == 1000
    assert result['warnings'] == []


def test_tampered_prediction_hash_fails(tmp_path):
    path = write_result(tmp_path / 'tampered')
    (path / 'predictions.npz').write_bytes(b'changed')
    with pytest.raises(ValueError, match='predictions.npz: completion SHA-256 mismatch'):
        verifier.verify_run(path)


def test_fixture_failure_rejected_despite_valid_completion_hashes(tmp_path):
    with pytest.raises(ValueError, match='fixture_parity.passed must be true'):
        verifier.verify_run(write_result(tmp_path / 'bad_fixture', fixture=False))


def test_skipped_benchmark_requires_explicit_accuracy_only(tmp_path):
    path = write_result(tmp_path / 'preflight', skipped=True)
    with pytest.raises(ValueError, match='Benchmark was skipped'):
        verifier.verify_run(path)
    assert verifier.verify_run(path, accuracy_only=True)['metadata']['n'] == 1000


def test_inconsistent_energy_rejected_despite_valid_completion_hashes(tmp_path):
    with pytest.raises(ValueError, match='rail_energy_per_image_j is inconsistent'):
        verifier.verify_run(write_result(tmp_path / 'bad_energy', corrupt_energy=True))


def test_wrong_condition_rejected(tmp_path):
    with pytest.raises(ValueError, match='metadata identifies'):
        verifier.verify_run(write_result(tmp_path / 'wrong_condition'), expected=('nuimages', 'revised', 42))
