"""Independent timing/power fixtures; no Jetson hardware is implied by these tests."""
import importlib.util
import csv
from pathlib import Path

import numpy as np
import pytest

_path = Path(__file__).resolve().parents[1] / 'jetson' / 'run_onnx.py'
_spec = importlib.util.spec_from_file_location('jetson_runner', _path)
runner = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(runner)


@pytest.mark.parametrize('text,expected', [
    ('RAM 100/8000MB VDD_IN 5100mW/9900mW CPU@40C', 5.1),
    ('VDD_IN 5100/9900', 5.1),
    ('VDD_IN 5.1W/9.9W', 5.1),
    ('VDD_CPU_GPU_CV 1000mW/2000mW', None),
    ('OTHER_VDD_IN 5100mW/9900mW', None),
])
def test_power_uses_selected_rail_current_value(text, expected):
    assert runner.parse_power(text, 'VDD_IN') == expected


def test_power_integrates_linear_signal_at_fractional_boundaries():
    # P(t)=2+2t. The exact energy from t=.25 to 1.75 is 6 J.
    samples = [(t, 2 + 2 * t) for t in np.arange(0, 2.01, .25)]
    result = runner.integrate_power(samples, .25, 1.75, .3)
    assert result['joules'] == pytest.approx(6.)
    result = runner.integrate_power(samples, .3, 1.7, .3)
    assert result['joules'] == pytest.approx(5.6)
    assert result['mean_watts'] == pytest.approx(4.)


def test_power_energy_and_incremental_energy_use_same_image_count():
    samples = [(t, 2.) for t in np.arange(0, 1.01, .1)]
    samples += [(t, 6.) for t in np.arange(1.1, 3.01, .1)]
    result = runner.energy_metrics(samples, .1, .9, 1.2, 2.8, 8, .2)
    assert result['idle_rail_power_w'] == pytest.approx(2.)
    assert result['active_rail_power_w'] == pytest.approx(6.)
    assert result['rail_energy_per_image_j'] == pytest.approx(1.2)
    assert result['incremental_rail_energy_per_image_j'] == pytest.approx(.8)


@pytest.mark.parametrize('samples,start,end,max_gap', [
    ([(0, 2), (1, 2), (2, 2)], -.1, 1, 2),
    ([(0, 2), (1, 2), (2, 2)], 1, 2.1, 2),
    ([(0, 2), (.1, 2), (2, 2), (3, 2)], 0, 3, .5),
    ([(0, 2), (0, 2), (1, 2)], 0, 1, 2),
    ([(0, 2), (1, -2), (2, 2)], 0, 2, 2),
    ([(0, 2), (1, float('nan')), (2, 2)], 0, 2, 2),
])
def test_power_refuses_unbracketed_gapped_or_invalid_samples(samples, start, end, max_gap):
    with pytest.raises(ValueError):
        runner.integrate_power(samples, start, end, max_gap)


def test_negative_incremental_energy_is_exposed_not_clamped():
    samples = [(t, 6.) for t in np.arange(0, 1.01, .1)]
    samples += [(t, 2.) for t in np.arange(1.1, 3.01, .1)]
    result = runner.energy_metrics(samples, .1, .9, 1.2, 2.8, 8, .2)
    assert result['incremental_rail_energy_per_image_j'] == pytest.approx(-.8)
    assert result['incremental_energy_negative']


def test_host_timing_counts_completed_calls_and_elapsed_window():
    class Clock:
        now = 10.
        def __call__(self): return self.now
    clock = Clock()
    class Session:
        def run(self, names, inputs):
            assert names == runner.OUTPUTS
            assert inputs['image'].shape == (1, 3, 2, 2)
            clock.now += .25
    row, latencies = runner.benchmark_once(Session(), [np.zeros((1, 3, 2, 2))], 1., clock)
    assert row['completed_images'] == 4
    assert row['active_duration_seconds'] == 1.
    assert row['throughput_images_per_second'] == 4.
    assert row['host_latency_mean_ms'] == 250.
    np.testing.assert_array_equal(latencies, [250.] * 4)


def test_each_repeat_warms_after_idle_and_excludes_warmup_calls():
    class Clock:
        now = 0.
        def __call__(self): return self.now
        def sleep(self, seconds): self.now += seconds
    clock = Clock()
    class Session:
        calls = 0
        def run(self, names, inputs):
            self.calls += 1; clock.now += .25
    session = Session(); inputs = [np.zeros((1, 3, 2, 2))]
    for repeat in range(2):
        row, _ = runner.benchmark_repeat(session, inputs, 2., 1., 1., clock, clock.sleep)
        offset = repeat * 4.
        assert row['idle_start_monotonic_seconds'] == offset
        assert row['idle_end_monotonic_seconds'] == offset + 2
        assert row['warmup_start_monotonic_seconds'] == offset + 2
        assert row['warmup_end_monotonic_seconds'] == offset + 3
        assert row['active_start_monotonic_seconds'] == offset + 3
        assert row['active_end_monotonic_seconds'] == offset + 4
        assert row['warmup_completed_images'] == row['completed_images'] == 4
        assert row['throughput_images_per_second'] == 4
    assert session.calls == 16


def test_benchmark_csv_preserves_scope_and_leaves_unmeasured_power_blank(tmp_path):
    runtime = {'dataset': 'bdd100k', 'variant': 'revised', 'seed': 42,
               'requested_provider': 'CUDAExecutionProvider', 'model_sha256': 'abc',
               'precision_policy': {'onnx_io_precision': 'FP32'}}
    row = {'repeat': 1, 'completed_images': 10, 'active_duration_seconds': 1.,
           'host_latency_mean_ms': 100., 'host_latency_p50_ms': 99.,
           'host_latency_p95_ms': 110., 'throughput_images_per_second': 10., 'energy': None}
    timing = {'repeats': [row], 'power_rail': None, 'power_scope': 'selected rail',
              'idle_seconds_per_repeat': 30, 'warmup_seconds': 30,
              'requested_active_seconds_per_repeat': 60}
    path = tmp_path / 'benchmark.csv'
    runner.write_benchmark_csv(path, timing, runtime)
    with path.open() as stream:
        saved = list(csv.DictReader(stream))
    assert len(saved) == 1
    assert saved[0]['seed'] == '42'
    assert saved[0]['host_latency_p95_ms'] == '110.0'
    assert saved[0]['rail_energy_per_image_j'] == ''
    assert saved[0]['power_scope'] == 'selected rail'


def test_provider_profile_records_cpu_fallback(tmp_path):
    path = tmp_path / 'profile.json'
    path.write_text('[{"args":{"provider":"CPUExecutionProvider","op_name":"Shape"}},'
                    '{"args":{"provider":"CUDAExecutionProvider","op_name":"Conv"}}]')
    result = runner.profile_audit(path)
    assert result['cpu_nodes_observed']
    assert result['operations_by_provider']['CPUExecutionProvider'] == ['Shape']


def test_non_normalized_gate_outputs_are_rejected():
    with pytest.raises(ValueError, match='normalized'):
        runner.validate_predictions(np.full((1, 3), .5), np.full((1, 3), .5), np.full((1, 3, 3), .5), 1, 3, 3)
