#!/usr/bin/env python3
"""Standalone batch-one ONNX fidelity, host latency, and optional rail-energy runner.

Only NumPy and a board-compatible ONNX Runtime build are required. PyTorch and
the training package are deliberately not imported. Power is a selected sensor
rail measurement; its physical coverage must be established separately.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import re
import subprocess
import threading
import time
from collections import Counter
from pathlib import Path

import numpy as np

OUTPUTS = ['probabilities', 'routing', 'expert_probabilities']


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def save_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
    temporary.replace(path)


def parse_power(line, rail):
    """Return the current rail power in watts.

    Supports two-field and three-field tegrastats formats.
    Unitless readings are interpreted as milliwatts.
    """
    match = re.search(
        r'(?:^|\s)' + re.escape(rail) +
        r'\s+([+-]?\d+(?:\.\d+)?)\s*(mW|W)?'
        r'(?:\s*/\s*[+-]?\d+(?:\.\d+)?\s*(?:mW|W)?){1,2}'
        r'(?=\s|$)', line)

    if match is None:
        return None

    value = float(match.group(1))

    if value < 0:
        raise ValueError('A negative rail power reading is invalid')

    return value if match.group(2) == 'W' else value / 1000.


def integrate_power(samples, start, end, max_gap):
    """Trapezoidal energy using interpolated boundaries and bracketed samples."""
    if not np.isfinite([start, end, max_gap]).all() or end <= start or max_gap <= 0:
        raise ValueError('Invalid integration window or maximum sampling gap')
    values = np.asarray(samples, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 2 or len(values) < 3:
        raise ValueError('Insufficient power samples')
    t, p = values.T
    if not np.isfinite(values).all() or np.any(p < 0) or np.any(np.diff(t) <= 0):
        raise ValueError('Power samples must be finite, nonnegative and time ordered')
    if t[0] > start or t[-1] < end:
        raise ValueError('Power samples do not bracket the measurement window')
    first = np.searchsorted(t, start, side='right') - 1
    last = np.searchsorted(t, end, side='left')
    if np.any(np.diff(t[first:last + 1]) > max_gap):
        raise ValueError('Power trace has a gap larger than the allowed sampling gap')
    inside = (t >= start) & (t <= end)
    if np.count_nonzero(inside) < 3:
        raise ValueError('Fewer than three observed power samples in the window')
    inner = (t > start) & (t < end)
    clipped_t = np.r_[start, t[inner], end]
    clipped_p = np.interp(clipped_t, t, p)
    # np.trapz works on both JetPack's older NumPy and current versions.
    joules = float(np.sum(np.diff(clipped_t) * (clipped_p[:-1] + clipped_p[1:]) * .5))
    return {'joules': joules, 'mean_watts': joules / (end - start),
            'samples_in_window': int(inside.sum()), 'start_monotonic_seconds': start,
            'end_monotonic_seconds': end, 'duration_seconds': end - start}


def energy_metrics(samples, idle_start, idle_end, active_start, active_end, n, max_gap):
    if n <= 0:
        raise ValueError('At least one completed inference is required')
    idle = integrate_power(samples, idle_start, idle_end, max_gap)
    active = integrate_power(samples, active_start, active_end, max_gap)
    incremental = (active['joules'] - idle['mean_watts'] * active['duration_seconds']) / n
    return {'power_scope': 'selected_rail; physical coverage must be verified',
            'idle_rail_power_w': idle['mean_watts'], 'active_rail_power_w': active['mean_watts'],
            'active_rail_energy_j': active['joules'], 'rail_energy_per_image_j': active['joules'] / n,
            'incremental_rail_energy_per_image_j': incremental,
            'incremental_energy_negative': incremental < 0,
            'idle_window': idle, 'active_window': active}


class PowerSampler:
    """Own one tegrastats process; timestamps are receipt times on the host clock."""
    def __init__(self, executable, rail, interval_ms, output):
        self.executable = executable
        self.rail = rail
        self.interval_ms = interval_ms
        self.output = Path(output)
        self.samples = []
        self.lock = threading.Lock()
        self.error = None
        self.process = None
        self.thread = None

    def start(self):
        self.process = subprocess.Popen([self.executable, '--interval', str(self.interval_ms)],
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                        text=True, bufsize=1)
        self.thread = threading.Thread(target=self._read, name='tegrastats-reader', daemon=True)
        self.thread.start()
        deadline = time.perf_counter() + 5
        while time.perf_counter() < deadline:
            if self.snapshot():
                return
            if self.error or self.process.poll() is not None:
                break
            time.sleep(.02)
        raise RuntimeError(f'No valid {self.rail} reading from tegrastats; inspect power_raw.log. '
                           f'Check the rail name and permissions. Reader error: {self.error}')

    def _read(self):
        try:
            with (self.output / 'power_raw.log').open('w') as raw, \
                    (self.output / 'power_samples.csv').open('w', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(['monotonic_seconds', 'rail', 'power_watts'])
                for line in self.process.stdout:
                    stamp = time.perf_counter()
                    raw.write(f'{stamp:.9f}\t{line}'); raw.flush()
                    power = parse_power(line, self.rail)
                    if power is not None:
                        with self.lock:
                            self.samples.append((stamp, power))
                        writer.writerow([f'{stamp:.9f}', self.rail, power]); stream.flush()
        except Exception as exc:
            self.error = repr(exc)

    def snapshot(self):
        with self.lock:
            return list(self.samples)

    def wait_through(self, stamp):
        deadline = time.perf_counter() + max(2., 5 * self.interval_ms / 1000)
        while time.perf_counter() < deadline:
            samples = self.snapshot()
            if samples and samples[-1][0] >= stamp:
                return samples
            if self.error or self.process.poll() is not None:
                break
            time.sleep(.01)
        raise RuntimeError('Power trace ended before it bracketed the measurement window')

    def close(self):
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill(); self.process.wait(timeout=2)
        if self.thread is not None:
            self.thread.join(timeout=2)
        if self.process is not None and self.process.stdout is not None:
            self.process.stdout.close()


def benchmark_once(session, inputs, duration, clock=time.perf_counter):
    if duration <= 0 or not inputs:
        raise ValueError('Positive benchmark duration and resident inputs are required')
    elapsed = []
    start = clock()
    while clock() - start < duration:
        image = inputs[len(elapsed) % len(inputs)]
        before = clock()
        session.run(OUTPUTS, {'image': image})
        elapsed.append(clock() - before)
    end = clock()
    if not elapsed or end <= start:
        raise RuntimeError('The benchmark completed no timed inference')
    ms = np.asarray(elapsed) * 1000
    return {'completed_images': len(elapsed), 'batch_size': 1,
            'active_start_monotonic_seconds': start, 'active_end_monotonic_seconds': end,
            'active_duration_seconds': end - start, 'host_latency_mean_ms': float(ms.mean()),
            'host_latency_p50_ms': float(np.percentile(ms, 50)),
            'host_latency_p95_ms': float(np.percentile(ms, 95)),
            'throughput_images_per_second': len(elapsed) / (end - start)}, ms


def benchmark_repeat(session, inputs, idle_seconds, warmup_seconds, duration,
                     clock=time.perf_counter, sleep=time.sleep):
    """Keep idle, warmup and counted inference windows distinct for each repeat."""
    idle_start = clock(); sleep(idle_seconds); idle_end = clock()
    warm_start = clock(); index = 0
    while clock() - warm_start < warmup_seconds:
        session.run(OUTPUTS, {'image': inputs[index % len(inputs)]}); index += 1
    warm_end = clock()
    row, latencies = benchmark_once(session, inputs, duration, clock)
    row.update(idle_start_monotonic_seconds=idle_start, idle_end_monotonic_seconds=idle_end,
               warmup_start_monotonic_seconds=warm_start, warmup_end_monotonic_seconds=warm_end,
               warmup_completed_images=index)
    return row, latencies


def write_benchmark_csv(path, timing, runtime):
    rows = []
    for measurement in timing['repeats']:
        energy = measurement.get('energy') or {}
        row = {key: runtime[key] for key in ('dataset', 'variant', 'seed', 'requested_provider', 'model_sha256')}
        row.update(precision_policy=json.dumps(runtime['precision_policy'], sort_keys=True),
                   batch_size=1, power_rail=timing['power_rail'], power_scope=timing['power_scope'],
                   idle_seconds_requested=timing['idle_seconds_per_repeat'],
                   warmup_seconds_requested=timing['warmup_seconds'],
                   active_seconds_requested=timing['requested_active_seconds_per_repeat'])
        row.update({key: measurement[key] for key in ('repeat', 'completed_images', 'active_duration_seconds',
                    'host_latency_mean_ms', 'host_latency_p50_ms', 'host_latency_p95_ms',
                    'throughput_images_per_second')})
        row.update({key: energy.get(key) for key in ('idle_rail_power_w', 'active_rail_power_w',
                    'rail_energy_per_image_j', 'incremental_rail_energy_per_image_j', 'incremental_energy_negative')})
        rows.append(row)
    if rows:
        with Path(path).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)


def profile_audit(path):
    events = json.loads(Path(path).read_text())
    counts = Counter()
    operations = {}
    for event in events:
        args = event.get('args', {})
        provider = args.get('provider')
        if provider:
            counts[provider] += 1
            operations.setdefault(provider, set()).add(args.get('op_name', event.get('name', 'unknown')))
    return {'provider_node_event_counts': dict(counts),
            'operations_by_provider': {k: sorted(v) for k, v in operations.items()},
            'cpu_nodes_observed': counts.get('CPUExecutionProvider', 0) > 0,
            'interpretation': 'Node execution events from one prepared real image and the optional parity fixture; availability alone does not establish placement.'}


def validate_predictions(p, r, ep, n, experts, classes):
    if p.shape != (n, classes) or r.shape != (n, experts) or ep.shape != (n, experts, classes):
        raise ValueError('ONNX output shapes do not match the deployment contract')
    for value in (p, r, ep):
        if not np.isfinite(value).all() or np.any((value < 0) | (value > 1)):
            raise ValueError('ONNX outputs contain invalid probabilities')
    if not np.allclose(r.sum(1), 1, atol=1e-5):
        raise ValueError('Gate weights are not normalized')


def run(args):
    import onnxruntime as ort

    output, bundle, pack = Path(args.output), Path(args.bundle), Path(args.pack)
    if output.exists():
        raise FileExistsError(f'Use a new output directory: {output}')
    if args.provider == 'CPUExecutionProvider' and not args.allow_cpu:
        raise ValueError('CPU is an integration check only; explicitly supply --allow-cpu')
    if args.provider not in ort.get_available_providers():
        raise RuntimeError(f'{args.provider} unavailable; installed providers: {ort.get_available_providers()}')
    if args.repeats < 1 or args.duration <= 0 or args.warmup_seconds < 0 or args.idle_seconds < 0:
        raise ValueError('Invalid timing configuration')
    if args.power_interval_ms < 10 or (args.power_rail and args.idle_seconds < 1):
        raise ValueError('Power sampling requires interval >=10 ms and idle period >=1 s')
    version = tuple(int(x) for x in re.findall(r'\d+', ort.__version__)[:2])
    if args.provider != 'CPUExecutionProvider' and version < (1, 18):
        raise RuntimeError('This FP32 protocol requires ORT >=1.18 to request CUDA use_tf32=0')
    export = json.loads((bundle / 'manifest.json').read_text())
    meta = json.loads((pack / 'pack.json').read_text())
    if export.get('smoke') or export.get('precision') != 'FP32':
        raise ValueError('Use a full trained FP32 ONNX bundle')
    if export['dataset'] != meta['dataset'] or export['classes'] != meta['classes']:
        raise ValueError('Dataset or class order differs between cache and model')
    if export['manifest_hashes'] != meta['manifest_hashes']:
        raise ValueError('Cache and model were prepared from different manifests')
    preprocessing = meta['preprocessing']
    image_contract = export['image_input']
    if (preprocessing['short_side'] != image_contract['resize_short_side'] or
            preprocessing['crop'] != image_contract['center_crop'] or
            preprocessing['mean'] != image_contract['mean'] or preprocessing['std'] != image_contract['std']):
        raise ValueError('Cache preprocessing differs from the ONNX input contract')
    model = bundle / export['components']['model']['file']
    if sha256(model) != export['components']['model']['sha256']:
        raise ValueError('ONNX model hash mismatch')
    for name in ('images.npy', 'metadata.npz'):
        if sha256(pack / name) != meta['files'][name]['sha256']:
            raise ValueError(f'Cache hash mismatch: {name}')
    images = np.load(pack / 'images.npy', mmap_mode='r', allow_pickle=False)
    with np.load(pack / 'metadata.npz', allow_pickle=False) as values:
        labels = {key: values[key] for key in ('ids', 'labels', 'contexts')}
    n = int(meta['n']); size = export['image_input']['shape'][-1]
    if n < 1 or images.dtype != np.float32 or images.shape != (n, 3, size, size):
        raise ValueError('Invalid image cache shape or dtype')
    if any(len(value) != n for value in labels.values()) or len(set(labels['ids'].tolist())) != n:
        raise ValueError('Invalid or duplicate cache IDs')
    if labels['labels'].shape != (n, len(meta['classes'])) or not np.isin(labels['labels'], [0, 1]).all():
        raise ValueError('Invalid cached class labels')
    output.mkdir(parents=True)
    sampler = None
    try:
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.enable_profiling = True
        options.profile_file_prefix = str(output / 'accuracy_profile')
        cuda_options = {'use_tf32': '0'}
        if args.provider == 'TensorrtExecutionProvider':
            cache = Path(args.engine_cache) if args.engine_cache else output / 'engine_cache'
            cache.mkdir(parents=True, exist_ok=True)
            providers = [('TensorrtExecutionProvider', {'trt_fp16_enable': '0', 'trt_int8_enable': '0',
                          'trt_engine_cache_enable': '1', 'trt_engine_cache_path': str(cache)}),
                         ('CUDAExecutionProvider', cuda_options), 'CPUExecutionProvider']
        elif args.provider == 'CUDAExecutionProvider':
            providers = [('CUDAExecutionProvider', cuda_options), 'CPUExecutionProvider']
        else:
            providers = ['CPUExecutionProvider']
        session = ort.InferenceSession(str(model), sess_options=options, providers=providers)
        session.disable_fallback()
        if args.provider not in session.get_providers():
            raise RuntimeError('Requested provider failed to initialize; CPU fallback is not an accepted result')
        inputs = session.get_inputs()
        if len(inputs) != 1 or inputs[0].name != 'image' or inputs[0].type != 'tensor(float)':
            raise ValueError('Unexpected ONNX input contract')
        if [value.name for value in session.get_outputs()] != OUTPUTS:
            raise ValueError('Unexpected ONNX output contract')
        fixture = None
        if (bundle / 'parity_example.npz').exists():
            with np.load(bundle / 'parity_example.npz', allow_pickle=False) as values:
                actual = session.run(OUTPUTS, {'image': values['image']})
                errors = {name: {'max_abs_error': float(np.max(np.abs(value - values[name]))),
                                 'allclose': bool(np.allclose(value, values[name], rtol=2e-4, atol=2e-5))}
                          for name, value in zip(OUTPUTS, actual)}
            fixture = {'rtol': 2e-4, 'atol': 2e-5, 'outputs': errors,
                       'passed': all(x['allclose'] for x in errors.values()),
                       'interpretation': 'Original CPU-export tolerance check; real-image paired comparison is also required.'}
        audit_image = np.ascontiguousarray(images[0:1])
        if not np.isfinite(audit_image).all():
            raise ValueError('Nonfinite cached audit input')
        validate_predictions(*session.run(OUTPUTS, {'image': audit_image}),
                             1, export['num_experts'], len(export['classes']))
        profile = Path(session.end_profiling())
        audit = profile_audit(profile)
        if args.provider != 'CPUExecutionProvider' and not audit['provider_node_event_counts'].get(args.provider):
            raise RuntimeError('The requested GPU provider has no observed execution events; inspect the ORT profile')
        collected = {name: [] for name in OUTPUTS}
        accuracy_start = time.perf_counter()
        for i in range(n):
            image = np.ascontiguousarray(images[i:i + 1])
            if not np.isfinite(image).all():
                raise ValueError(f'Nonfinite cached input at index {i}')
            values = session.run(OUTPUTS, {'image': image})
            validate_predictions(*values, 1, export['num_experts'], len(export['classes']))
            for name, value in zip(OUTPUTS, values):
                collected[name].append(value)
            if (i + 1) % 100 == 0 or i + 1 == n:
                print(f'Accuracy: {i + 1}/{n} images', flush=True)
        accuracy_seconds = time.perf_counter() - accuracy_start
        arrays = {**labels, **{name: np.concatenate(values) for name, values in collected.items()}}
        np.savez_compressed(output / 'predictions.npz', **arrays)
        runtime = {'model_sha256': export['components']['model']['sha256'],
                   'checkpoint_sha256': export['checkpoint_sha256'], 'dataset': export['dataset'],
                   'variant': export['variant'], 'seed': export['seed'], 'classes': export['classes'],
                   'pack_manifest_sha256': sha256(pack / 'pack.json'),
                   'predictions_sha256': sha256(output / 'predictions.npz'),
                   'requested_provider': args.provider, 'session_providers': session.get_providers(),
                   'provider_options': session.get_provider_options(), 'onnxruntime': ort.__version__,
                   'numpy': np.__version__, 'platform': platform.platform(), 'scope': meta['scope'],
                   'n': n, 'full_test_n': meta['full_test_n'], 'batch_size': 1, 'smoke': False,
                   'cpu_integration_check': args.provider == 'CPUExecutionProvider',
                   'precision_policy': {'onnx_io_precision': 'FP32', 'cuda_use_tf32_requested': False,
                       'cuda_use_tf32_effective': session.get_provider_options().get('CUDAExecutionProvider', {}).get('use_tf32'),
                       'tensorrt_fp16_requested': False, 'tensorrt_int8_requested': False,
                       'tensorrt_tf32': 'Not controlled by this runner; FP32 I/O does not certify IEEE FP32 internals.'},
                   'fixture_parity': fixture, 'profile_audit': audit, 'profile_file': profile.name,
                   'profile_scope': 'One prepared real image plus optional exported fixture; profiling ended before full accuracy and benchmark loops.',
                   'accuracy_pass_seconds_including_cache_reads': accuracy_seconds}
        save_json(output / 'metadata.json', runtime)
        timing = {'batch_size': 1, 'repeats': [], 'summary': {}, 'gpu_compute_time_ms': None,
                  'scope': 'Synchronous ORT session.run, host inputs and outputs; includes transfers and dispatch, excludes image decoding, preprocessing, engine/session construction and metric computation.',
                  'throughput_scope': 'Completed images divided by the same continuous host wall-time window; serial batch-one requests, not trtexec pipelined throughput.',
                  'power_rail': args.power_rail, 'power_scope': 'Unverified selected-rail coverage; not automatically whole-board power.',
                  'power_interval_ms': args.power_interval_ms if args.power_rail else None,
                  'power_units': 'W; tegrastats mW and unitless current fields converted by /1000',
                  'power_timestamp_policy': 'Host receipt timestamp from perf_counter; sensor update and reporting delay are not calibrated.',
                  'warmup_seconds': args.warmup_seconds, 'idle_seconds_per_repeat': args.idle_seconds,
                  'warmup_policy': 'Every repeat: idle, then warmup, then counted active inference; warmup is excluded from active energy and throughput.',
                  'requested_active_seconds_per_repeat': args.duration, 'shortened_protocol': args.duration < 60 or args.idle_seconds < 30 or args.warmup_seconds < 30,
                  'skipped': args.skip_benchmark}
        if not args.skip_benchmark:
            resident = [np.array(images[i:i + 1], copy=True, order='C') for i in range(min(n, 32))]
            timing['resident_buffer_images'] = len(resident)
            if args.power_rail:
                sampler = PowerSampler(args.tegrastats, args.power_rail, args.power_interval_ms, output)
                sampler.start()
            for repeat in range(1, args.repeats + 1):
                print(f'Benchmark repeat {repeat}/{args.repeats}: idle, warmup, then active window', flush=True)
                row, latencies = benchmark_repeat(session, resident, args.idle_seconds,
                                                 args.warmup_seconds, args.duration)
                row['repeat'] = repeat; row['energy'] = None
                np.save(output / f'host_latencies_repeat{repeat}.npy', latencies, allow_pickle=False)
                if sampler is not None:
                    samples = sampler.wait_through(row['active_end_monotonic_seconds'])
                    row['energy'] = energy_metrics(samples, row['idle_start_monotonic_seconds'], row['idle_end_monotonic_seconds'],
                        row['active_start_monotonic_seconds'], row['active_end_monotonic_seconds'],
                        row['completed_images'], max(.5, 3 * args.power_interval_ms / 1000))
                timing['repeats'].append(row)
                save_json(output / 'benchmark.json', timing)
            keys = ['host_latency_mean_ms', 'host_latency_p50_ms', 'host_latency_p95_ms', 'throughput_images_per_second']
            for key in keys:
                values = [row[key] for row in timing['repeats']]
                timing['summary'][key] = {'mean': float(np.mean(values)), 'repeat_sample_sd': float(np.std(values, ddof=1)) if len(values) > 1 else None}
            if sampler is not None:
                for key in ('idle_rail_power_w', 'active_rail_power_w', 'rail_energy_per_image_j', 'incremental_rail_energy_per_image_j'):
                    values = [row['energy'][key] for row in timing['repeats']]
                    timing['summary'][key] = {'mean': float(np.mean(values)), 'repeat_sample_sd': float(np.std(values, ddof=1)) if len(values) > 1 else None}
            timing['uncertainty'] = 'Sample SD across repeated measurement windows for one frozen checkpoint, not across training seeds.'
        save_json(output / 'benchmark.json', timing)
        write_benchmark_csv(output / 'benchmark.csv', timing, runtime)
        save_json(output / 'COMPLETED.json', {'n': n, 'scope': meta['scope'],
            'predictions_sha256': runtime['predictions_sha256'], 'metadata_sha256': sha256(output / 'metadata.json'),
            'benchmark_sha256': sha256(output / 'benchmark.json'),
            'benchmark_csv_sha256': sha256(output / 'benchmark.csv') if (output / 'benchmark.csv').exists() else None})
        print(f'Saved paired predictions and measurement records: {output}', flush=True)
    except Exception as exc:
        save_json(output / 'FAILED.json', {'error': repr(exc)})
        raise
    finally:
        if sampler is not None:
            sampler.close()


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle', required=True); p.add_argument('--pack', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--provider', choices=['CUDAExecutionProvider', 'TensorrtExecutionProvider', 'CPUExecutionProvider'], default='CUDAExecutionProvider')
    p.add_argument('--allow-cpu', action='store_true', help='Allow a CPU integration check, not Jetson GPU benchmarking')
    p.add_argument('--engine-cache', help='Optional persistent TensorRT EP cache directory for matching hardware/software')
    p.add_argument('--repeats', type=int, default=3); p.add_argument('--warmup-seconds', type=float, default=30)
    p.add_argument('--idle-seconds', type=float, default=30); p.add_argument('--duration', type=float, default=60)
    p.add_argument('--skip-benchmark', action='store_true')
    p.add_argument('--power-rail', help='Exact tegrastats rail name; physical coverage must be verified separately')
    p.add_argument('--tegrastats', default='tegrastats'); p.add_argument('--power-interval-ms', type=int, default=100)
    return p


if __name__ == '__main__':
    run(parser().parse_args())
