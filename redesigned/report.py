"""Rebuild tables/plots from completed clean runs; training-seed SD, never fake error bars."""
from __future__ import annotations
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import read_json, save_json, sha256
from .evaluate import summarize


def write_csv(path, rows):
    if not rows: return
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)

def report(root, output, include_smoke=False):
    root = Path(root); output = Path(output); output.mkdir(parents=True, exist_ok=True)
    runs = []; subgroup_rows = []; identities = set(); protocols = defaultdict(set)
    for path in sorted(root.rglob('metadata.json')):
        folder = path.parent
        if not (folder / 'COMPLETED.json').exists() or not (folder / 'predictions.npz').exists(): continue
        meta = read_json(path)
        if meta.get('smoke') and not include_smoke: continue
        if meta.get('split') != 'test' or 'protocol_hash' not in meta: continue
        completion = read_json(folder / 'COMPLETED.json')
        if sha256(folder / 'predictions.npz') != meta['predictions_sha256']: raise ValueError(f'Prediction hash mismatch: {folder}')
        if sha256(folder / 'metrics.json') != completion['metrics_sha256']: raise ValueError('Metrics hash mismatch')
        identity = (meta['dataset'], meta['variant'], meta['seed'], meta['smoke'])
        if identity in identities: raise ValueError(f'Duplicate training seed: {identity}')
        identities.add(identity); protocols[(meta['dataset'], meta['smoke'])].add((meta['protocol_hash'], tuple(sorted(meta['manifest_hashes'].items()))))
        saved = read_json(folder / 'metrics.json')
        metrics = saved
        row = {'dataset': meta['dataset'], 'variant': meta['variant'], 'seed': meta['seed'], 'smoke': meta['smoke'],
               **{k: metrics['prediction'][k] for k in ('macro_f1', 'map', 'macro_auroc', 'macro_ece')},
               'routing_competence_gain': metrics['routing']['competence_gain'],
               'normalized_routing_entropy': metrics['routing']['normalized_entropy'],
               'parameters_total': metrics['efficiency']['parameters_total'],
               'latency_ms_per_image': metrics['efficiency']['latency_ms_per_image'],
               'benchmark_hardware': metrics['efficiency'].get('hardware'),
               'benchmark_device': metrics['efficiency'].get('device'),
               'benchmark_precision': metrics['efficiency'].get('precision'),
               'benchmark_batch_size': metrics['efficiency'].get('batch_size'),
               'benchmark_scope': metrics['efficiency'].get('scope'),
               'source': str(folder)}
        runs.append(row)
        E = len(metrics['experts']); title = 'SMOKE — not scientific results' if meta['smoke'] else f'{meta["dataset"]} {meta["variant"]} seed {meta["seed"]}'
        name = f'{meta["dataset"]}_{meta["variant"]}_seed{meta["seed"]}'
        groups = metrics['subgroups']
        for g in groups:
            for e in range(E):
                subgroup_rows.append({'dataset': meta['dataset'], 'variant': meta['variant'], 'seed': meta['seed'],
                    'dimension': g['dimension'], 'category': g['category'], 'expert': e, 'n': g['n'],
                    'positive_counts': str(g['positive_counts']), 'prevalence': str(g['prevalence']),
                    'supported': g['sufficient_support'], 'bce': g['expert_bce'][e],
                    'macro_f1': g['expert_macro_f1'][e], 'mean_routing_weight': g['mean_routing'][e]})
        if groups:
            a = np.array([g['expert_bce'] if g['sufficient_support'] else [np.nan] * E for g in groups])
            fig, ax = plt.subplots(figsize=(6, max(3, len(groups) * .26)))
            im = ax.imshow(np.ma.masked_invalid(a), aspect='auto', cmap='viridis_r', vmin=0, vmax=max(1., float(np.nanmax(a))) if np.isfinite(a).any() else 1.)
            ax.set_yticks(range(len(groups)), [f'{g["dimension"]}: {g["category"]} (n={g["n"]})' for g in groups])
            ax.set_xticks(range(E), [f'Expert {e}' for e in range(E)]); ax.set_title(title + '\nConditional BCE; lower is better; blank = n<30')
            fig.colorbar(im, ax=ax, label='Unweighted BCE'); fig.tight_layout()
            for ext in ('png', 'pdf'): fig.savefig(output / f'{name}_competence.{ext}', dpi=180)
            plt.close(fig)
        fig, axes = plt.subplots(1, 2, figsize=(8, 3))
        axes[0].bar(range(E), metrics['routing']['mean_weight']); axes[0].set_ylabel('Mean routing weight'); axes[0].set_ylim(0, 1)
        axes[1].bar(range(E), metrics['expert_mean_bce']); axes[1].set_ylabel('Standalone expert BCE (lower better)')
        for ax in axes: ax.set_xlabel('Expert'); ax.set_xticks(range(E))
        fig.suptitle(title); fig.tight_layout()
        for ext in ('png', 'pdf'): fig.savefig(output / f'{name}_utilization.{ext}', dpi=180)
        plt.close(fig)
    if not runs: raise ValueError('No eligible completed evaluations. Smoke is excluded by default.')
    if len({r['smoke'] for r in runs}) > 1: raise ValueError('Never combine smoke and full results')
    if any(len(x) > 1 for x in protocols.values()): raise ValueError('Incompatible protocols/manifests in comparison')
    groups = defaultdict(list)
    for row in runs: groups[(row['dataset'], row['variant'], row['smoke'])].append(row)
    aggregate = []
    for (dataset, variant, smoke), rows in sorted(groups.items()):
        for metric in ('macro_f1', 'map', 'macro_auroc', 'macro_ece', 'routing_competence_gain'):
            values = [r[metric] for r in rows if r[metric] is not None]
            aggregate.append({'dataset': dataset, 'variant': variant, 'smoke': smoke, 'metric': metric,
                'n_seeds': len(rows), 'complete_five_seeds': sorted(r['seed'] for r in rows) == [42,43,44,45,46], 'n_defined': len(values), 'mean': float(np.mean(values)) if len(values) == len(rows) else None,
                'seed_sample_sd': float(np.std(values, ddof=1)) if len(values) == len(rows) and len(values) > 1 else None})
    write_csv(output / 'runs.csv', runs); write_csv(output / 'seed_summary.csv', aggregate); write_csv(output / 'subgroups.csv', subgroup_rows)
    for dataset in sorted({r['dataset'] for r in runs}):
        fig, axes = plt.subplots(1, 2, figsize=(12, 6.5), constrained_layout=True)
        for ax, metric in zip(axes, ('macro_f1', 'routing_competence_gain')):
            rows = [r for r in aggregate if r['dataset'] == dataset and r['metric'] == metric and r['mean'] is not None]
            ax.barh(range(len(rows)), [r['mean'] for r in rows], xerr=[r['seed_sample_sd'] or 0 for r in rows], capsize=3)
            ax.set_yticks(range(len(rows)), [f'{r["variant"]} (n={r["n_seeds"]})' for r in rows])
            ax.invert_yaxis()
            ax.set_xlabel({'macro_f1': 'Macro F1', 'routing_competence_gain': 'Routing competence gain'}[metric])
            ax.locator_params(axis='x', nbins=5)
            ax.set_axisbelow(True); ax.grid(axis='x', alpha=.2)
            ax.axvline(0, color='0.3', linewidth=.7)
            if metric == 'macro_f1': ax.set_xlim(0, 1)
        fig.suptitle(dataset + (' — SMOKE only' if all(r['smoke'] for r in runs) else ' — mean ± training-seed sample SD'))
        for ext in ('png', 'pdf'): fig.savefig(output / f'{dataset}_comparison.{ext}', dpi=180)
        plt.close(fig)
    save_json(output / 'report_manifest.json', {'runs': len(runs), 'include_smoke': include_smoke,
        'uncertainty': 'Independent-training-seed sample SD (ddof=1); null for one seed. No image-bootstrap CI claimed.',
        'timing_interpretation': 'Hardware, precision, batch size and scope accompany each latency row. '
                                'GPU contention was not measured; raw timings are not controlled cross-model benchmarks. '
                                'Compare frozen models on the same idle device for efficiency claims.',
        'expected_primary_seeds': [42, 43, 44, 45, 46], 'inputs': [r['source'] for r in runs]})
    return runs

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--root', default='results/v1/runs'); p.add_argument('--output', default='results/v1/report'); p.add_argument('--include-smoke', action='store_true')
    a = p.parse_args(); report(a.root, a.output, a.include_smoke)
