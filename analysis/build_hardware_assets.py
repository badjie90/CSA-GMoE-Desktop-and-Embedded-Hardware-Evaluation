#!/usr/bin/env python3
"""Audit archived Jetson evidence and rebuild the two manuscript hardware tables.

Run from any directory with NumPy and scikit-learn installed. This reads only
the compact manuscript audit bundle and does not execute a model.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import re

import numpy as np
from sklearn.metrics import average_precision_score, f1_score


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def close(a, b, tolerance=1e-7):
    if not np.allclose(a, b, atol=tolerance, rtol=1e-9):
        raise ValueError(f'Independent recomputation disagrees with saved result {a} {b}')


def energy(samples, start, end):
    t, p = samples.T
    assert t[0] <= start < end <= t[-1]
    inside = (t > start) & (t < end)
    times = np.r_[start, t[inside], end]
    power = np.interp(times, t, p)
    return float(np.sum((power[1:] + power[:-1]) * np.diff(times) / 2))


def signed(value, digits=6):
    return '0' if value == 0 else f'{value:+.{digits}f}'


def scientific(value):
    if value == 0:
        return '$0$'
    mantissa, exponent = f'{value:+.3e}'.split('e')
    return rf'${mantissa}\!\times\!10^{{{int(exponent)}}}$'


def pm(summary, key, digits=2):
    x = summary[key]
    return rf'${x["mean"]:.{digits}f}\pm{x["repeat_sample_sd"]:.{digits}f}$'


def build(audit, manuscript):
    audit, manuscript = Path(audit), Path(manuscript)
    raw = audit / 'extracted/Jetson-based_hardware-results'
    verified = []
    for line in (raw / 'RESULTS_SHA256SUMS').read_text().splitlines():
        expected, relative = line.split(maxsplit=1)
        path = Path(relative)
        assert not path.is_absolute() and '..' not in path.parts
        assert digest(raw / path) == expected, str(path)
        verified.append(relative)
    assert len(verified) == len(set(verified))
    modified = (raw / 'environment/modified_runner.sha256').read_text().split()[0]
    assert digest(raw / 'evaluation_scripts/run_onnx.py') == modified
    evidence = {'verified_archive_result_files': len(verified),
        'modified_board_runner_sha256': modified,
        'runtime': {'hardware_user_description': 'Jetson Orin Nano 8GB on Seeed reComputer J3011 with J401 carrier and 128GB NVMe',
                    'device_tree_model': 'NVIDIA Jetson Orin Nano Developer Kit',
                    'l4t': '39.2.1-20260806224157', 'kernel': '6.8.12-1021-tegra',
                    'python': '3.12.3', 'numpy': '1.26.4',
                    'onnxruntime': '1.28.0+reachy.jp72.cu132.sm87',
                    'cuda_runtime': '13.2.86-1', 'cudnn': '9.20.0.46-1',
                    'installed_tensorrt': '10.16.2.10-1+cuda13.2',
                    'execution_provider': 'CUDAExecutionProvider', 'tf32': False,
                    'power_mode': '15W', 'gpu_max_mhz': 624.75, 'cpu_max_mhz': 1510.4,
                    'emc_max_mhz': 2133, 'fan': 'nvfancontrol dynamic',
                    'jetpack_note': 'The JetPack metapackage version is absent from the supplied record. L4T and actual package versions are reported instead.'},
        'protocol': {'n': 1000, 'seed': 42, 'batch_size': 1, 'repeats': 3,
                     'idle_seconds': 30, 'warmup_seconds': 30, 'active_seconds_minimum': 60,
                     'resident_benchmark_images': 32, 'power_interval_ms_requested': 100,
                     'rail': 'VDD_IN', 'power_boundary': 'Jetson module, not complete carrier board or wall plug',
                     'timing_scope': 'Synchronous ORT host call including transfers and returned outputs, excluding preprocessing and initialization',
                     'gpu_compute_time': None, 'desktop_latency_comparison': 'Not controlled. Archived PyTorch measurements use a different runtime, input residency and timing protocol.'},
        'runs': {}, 'revised_vs_conventional_percent': {}}
    for dataset in ('bdd100k', 'nuimages'):
        for variant in ('conventional', 'revised'):
            name = f'{dataset}/{variant}'
            path = raw / 'fp32' / dataset / variant / 'seed42'
            metadata, benchmark, completion = [read(path / f) for f in ('metadata.json', 'benchmark.json', 'COMPLETED.json')]
            for filename, key in [('metadata.json', 'metadata_sha256'), ('benchmark.json', 'benchmark_sha256'),
                                  ('predictions.npz', 'predictions_sha256'), ('benchmark.csv', 'benchmark_csv_sha256')]:
                assert digest(path / filename) == completion[key]
            assert metadata['requested_provider'] == 'CUDAExecutionProvider'
            assert metadata['precision_policy']['cuda_use_tf32_effective'] == '0'
            assert metadata['fixture_parity']['passed'] and not metadata['cpu_integration_check']
            assert not metadata['profile_audit']['cpu_nodes_observed']
            assert benchmark['gpu_compute_time_ms'] is None and benchmark['power_rail'] == 'VDD_IN'
            assert benchmark['resident_buffer_images'] == 32 and len(benchmark['repeats']) == 3
            assert metadata['n'] == 1000 and metadata['scope'] == 'paired_subset'

            with (path / 'power_samples.csv').open() as stream:
                rows = list(csv.DictReader(stream))
            assert all(row['rail'] == 'VDD_IN' for row in rows)
            samples = np.array([[float(row['monotonic_seconds']), float(row['power_watts'])] for row in rows])
            raw_samples, temperatures = [], []
            for line in (path / 'power_raw.log').read_text().splitlines():
                timestamp, text = line.split('\t', 1)
                match = re.search(r'(?:^|\s)VDD_IN\s+([0-9.]+)mW/', text)
                if match:
                    raw_samples.append([float(timestamp), float(match.group(1)) / 1000])
                match = re.search(r'(?:^|\s)gpu@([0-9.]+)C', text)
                if match:
                    temperatures.append([float(timestamp), float(match.group(1))])
            close(samples, raw_samples, 1e-9)
            assert np.all(np.diff(samples[:, 0]) > 0)
            recomputed = []
            for repeat in benchmark['repeats']:
                values = np.load(path / f'host_latencies_repeat{repeat["repeat"]}.npy')
                n = repeat['completed_images']
                assert len(values) == n and np.isfinite(values).all() and np.all(values > 0)
                start, end = [repeat[f'active_{k}_monotonic_seconds'] for k in ('start', 'end')]
                duration = end - start
                assert duration >= 60
                close(duration, repeat['active_duration_seconds'])
                mean, p50, p95 = [float(x) for x in (np.mean(values), np.percentile(values, 50), np.percentile(values, 95))]
                throughput = n / duration
                for key, value in [('host_latency_mean_ms', mean), ('host_latency_p50_ms', p50),
                                   ('host_latency_p95_ms', p95), ('throughput_images_per_second', throughput)]:
                    close(value, repeat[key])
                idle_start, idle_end = [repeat[f'idle_{k}_monotonic_seconds'] for k in ('start', 'end')]
                active_j = energy(samples, start, end)
                idle_w = energy(samples, idle_start, idle_end) / (idle_end - idle_start)
                estimated = {'active_rail_energy_j': active_j, 'active_rail_power_w': active_j / duration,
                             'idle_rail_power_w': idle_w, 'rail_energy_per_image_j': active_j / n,
                             'incremental_rail_energy_per_image_j': (active_j - idle_w * duration) / n}
                for key, value in estimated.items():
                    close(value, repeat['energy'][key])
                recomputed.append({**{k: repeat[k] for k in ('host_latency_mean_ms', 'host_latency_p50_ms',
                    'host_latency_p95_ms', 'throughput_images_per_second')}, **estimated})
            for key, summary in benchmark['summary'].items():
                values = [row[key] for row in recomputed]
                close(np.mean(values), summary['mean']); close(np.std(values, ddof=1), summary['repeat_sample_sd'])

            paired_root = audit / 'paired_scores' / dataset / variant
            reference = read(paired_root / 'reference.json')
            assert digest(paired_root / 'paired_scores.npz') == reference['paired_scores_sha256']
            assert reference['jetson_source_predictions_sha256'] == metadata['predictions_sha256']
            assert reference['checkpoint_sha256'] == metadata['checkpoint_sha256']
            comparison = read(audit / 'comparisons' / dataset / variant / 'comparison.json')
            scores = np.load(paired_root / 'paired_scores.npz', allow_pickle=False)
            y = scores['labels']
            ties = {}
            for platform_name in ('desktop', 'jetson'):
                p = scores[platform_name + '_probabilities']
                r = scores[platform_name + '_routing']
                calculated = {'macro_f1': float(f1_score(y, p >= .5, average='macro', zero_division=0)),
                    'map': float(np.mean([average_precision_score(y[:, j], p[:, j].astype(np.float64)) for j in range(y.shape[1])])),
                    'normalized_routing_entropy': float(np.mean(-np.sum(r * np.log(np.clip(r, 1e-12, 1)), axis=1) / np.log(r.shape[1])))}
                for row in comparison['comparison']:
                    if row['metric'] in calculated:
                        close(calculated[row['metric']], row[platform_name])
                ties[platform_name] = {'exact_zero_counts': (p == 0).sum(0).tolist(),
                    'positive_exact_zero_counts': ((p == 0) & (y == 1)).sum(0).tolist(),
                    'exact_one_counts': (p == 1).sum(0).tolist(),
                    'unique_probability_counts': [len(np.unique(p[:, j])) for j in range(p.shape[1])],
                    'per_class_ap': comparison[platform_name]['prediction']['per_class_ap']}
            percentage = {}
            for row in comparison['comparison']:
                desktop, jetson = row['desktop'], row['jetson']
                percentage[row['metric']] = {'desktop': desktop, 'jetson': jetson,
                    'absolute_difference': None if desktop is None or jetson is None else jetson - desktop,
                    'relative_percent': None if desktop in (None, 0) or jetson is None else 100 * (jetson - desktop) / desktop,
                    'percentage_point_difference': None if desktop is None or jetson is None else 100 * (jetson - desktop)}
            evidence['runs'][name] = {'summary': benchmark['summary'], 'percentage_differences': percentage,
                'numerical_agreement': comparison['numerical_agreement'], 'score_resolution': ties,
                'classes': reference['classes'], 'positive_counts': y.sum(0).astype(int).tolist(),
                'mean_sampling_interval_ms': float(np.mean(np.diff(samples[:, 0])) * 1000),
                'max_sampling_gap_ms': float(np.max(np.diff(samples[:, 0])) * 1000),
                'gpu_temperature_range_c': [min(x[1] for x in temperatures), max(x[1] for x in temperatures)],
                'model_sha256': metadata['model_sha256'], 'checkpoint_sha256': metadata['checkpoint_sha256'],
                'original_desktop_efficiency_scope': 'Existing desktop PyTorch timings are not a controlled comparator for the ORT host timings.',
                'source': str(path.relative_to(audit))}
        original = evidence['runs'][dataset + '/conventional']['summary']
        revised = evidence['runs'][dataset + '/revised']['summary']
        evidence['revised_vs_conventional_percent'][dataset] = {
            key: 100 * (revised[key]['mean'] - original[key]['mean']) / original[key]['mean']
            for key in original}

    # Explain the observed loss of rank resolution without assigning an untested kernel cause.
    scores = np.load(audit / 'paired_scores/bdd100k/revised/paired_scores.npz')
    mask = scores['jetson_probabilities'][:, 1] == 0
    evidence['bdd_revised_pedestrian_zero_ties'] = {
        'jetson_zero_count': int(mask.sum()), 'positive_labels_in_zero_tie': int(scores['labels'][mask, 1].sum()),
        'desktop_probability_range_for_these_images': [float(scores['desktop_probabilities'][mask, 1].min()), float(scores['desktop_probabilities'][mask, 1].max())],
        'interpretation': 'The saved outputs establish loss of low-tail rank resolution. They do not identify a causal kernel or hardware defect.'}
    (audit / 'hardware_audit.json').write_text(json.dumps(evidence, indent=2, sort_keys=True) + '\n')
    tables = manuscript / 'Tables'; tables.mkdir(parents=True, exist_ok=True)
    table = [r'\begin{table*}[t]', r'\centering', r'\color{blue}',
        r'\caption{\textcolor{blue}{Paired desktop and Jetson predictions for the same seed-42 checkpoint and 1,000 test images per dataset. Macro F1 is identical on both platforms. D and J denote desktop and Jetson. Relative differences use the desktop value as denominator.}}',
        r'\label{tab:jetson_fidelity}', r'\footnotesize', r'\setlength{\tabcolsep}{3.5pt}',
        r'\begin{tabular}{llrrrrrrr}', r'\toprule',
        r'Dataset & Model & F1 D=J (\%) & mAP D (\%) & mAP J (\%) & $\delta_{\mathrm{mAP}}$ (\%) & $H_{\mathrm{D}}$ & $H_{\mathrm{J}}$ & $\delta_H$ (\%) \\', r'\midrule']
    for dataset in ('bdd100k', 'nuimages'):
        for variant in ('conventional', 'revised'):
            metrics = evidence['runs'][f'{dataset}/{variant}']['percentage_differences']
            f, a, h = [metrics[k] for k in ('macro_f1', 'map', 'normalized_routing_entropy')]
            table.append(f'{"BDD100K" if dataset == "bdd100k" else "nuImages"} & {variant.title()} & '
                f'{100*f["desktop"]:.3f} & {100*a["desktop"]:.3f} & {100*a["jetson"]:.3f} & '
                f'{signed(a["relative_percent"])} & {h["desktop"]:.8f} & {h["jetson"]:.8f} & {scientific(h["relative_percent"])} ' + r'\\')
    table += [r'\bottomrule', r'\end{tabular}', r'\end{table*}', '']
    (tables / 'jetson_fidelity.tex').write_text('\n'.join(table))

    table = [r'\begin{table*}[t]', r'\centering', r'\color{blue}',
        r'\caption{\textcolor{blue}{Measured Jetson inference cost at batch size one in the 15 W mode. Entries give the mean and sample standard deviation across three measurement windows. Host timing includes transfers and returned outputs. Power and energy refer to the VDD\_IN module rail.}}',
        r'\label{tab:jetson_hardware}', r'\small', r'\begin{tabular}{llrrr}', r'\toprule',
        r'Dataset & Model & Mean host time (ms) & p95 host time (ms) & Throughput (images/s) \\', r'\midrule']
    for dataset in ('bdd100k', 'nuimages'):
        for variant in ('conventional', 'revised'):
            s = evidence['runs'][f'{dataset}/{variant}']['summary']
            table.append(f'{"BDD100K" if dataset == "bdd100k" else "nuImages"} & {variant.title()} & ' + ' & '.join(pm(s,k) for k in ('host_latency_mean_ms','host_latency_p95_ms','throughput_images_per_second')) + r' \\')
    table += [r'\bottomrule', r'\end{tabular}', r'\par\medskip', r'\begin{tabular}{llrrrr}', r'\toprule',
        r'Dataset & Model & Idle power (W) & Active power (W) & Energy (J/image) & Incremental (J/image) \\', r'\midrule']
    for dataset in ('bdd100k', 'nuimages'):
        for variant in ('conventional', 'revised'):
            s = evidence['runs'][f'{dataset}/{variant}']['summary']
            table.append(f'{"BDD100K" if dataset == "bdd100k" else "nuImages"} & {variant.title()} & ' + ' & '.join(pm(s,k,4 if 'energy' in k else 2) for k in ('idle_rail_power_w','active_rail_power_w','rail_energy_per_image_j','incremental_rail_energy_per_image_j')) + r' \\')
    table += [r'\bottomrule', r'\end{tabular}', r'\end{table*}', '']
    (tables / 'jetson_hardware.tex').write_text('\n'.join(table))

    # Show the observed score-resolution change without assigning a kernel cause.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figures = manuscript / 'Figures'; figures.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({'font.size': 8.5, 'text.color': 'blue', 'axes.labelcolor': 'blue',
                         'xtick.color': 'blue', 'ytick.color': 'blue',
                         'axes.edgecolor': 'blue', 'axes.titlecolor': 'blue',
                         'pdf.fonttype': 42, 'ps.fonttype': 42}):
        fig, ax = plt.subplots(figsize=(3.4, 2.3), constrained_layout=True)
        for positive, style in [(True, '-'), (False, '--')]:
            selected = mask & (scores['labels'][:, 1] == int(positive))
            values = np.sort(scores['desktop_probabilities'][selected, 1])
            name = 'Positive' if positive else 'Negative'
            ax.step(values, np.arange(1, len(values) + 1), where='post',
                    color='blue', linestyle=style, linewidth=1.3,
                    label=f'{name} labels (n={len(values)})')
        ax.set_xscale('log')
        ax.set_xlabel('Desktop pedestrian probability')
        ax.set_ylabel('Cumulative image count')
        ax.set_title('Scores mapped to zero on Jetson')
        ax.set_ylim(0, 510)
        ax.set_xticks([1e-19, 1e-15, 1e-11, 1e-7])
        ax.grid(alpha=.15, axis='y')
        ax.legend(loc='upper left', frameon=False, labelcolor='blue', fontsize=7.5)
        for extension in ('pdf', 'png'):
            fig.savefig(figures / f'jetson_rank_resolution.{extension}', dpi=220)
        plt.close(fig)
    print(f'Verified {len(verified)} archived file hashes and all 12 timing and power windows')
    print(f'Wrote {tables / "jetson_fidelity.tex"} and {tables / "jetson_hardware.tex"}')
    print(f'Wrote {figures / "jetson_rank_resolution.pdf"}')
    return evidence


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit', default=root / 'results/jetson_manuscript_audit_20261127')
    parser.add_argument('--manuscript', default=root / 'Manuscript')
    args = parser.parse_args()
    build(args.audit, args.manuscript)
