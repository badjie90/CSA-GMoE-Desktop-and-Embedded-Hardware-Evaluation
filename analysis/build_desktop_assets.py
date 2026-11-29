#!/usr/bin/env python3
"""Rebuild compact manuscript assets from the 100 completed desktop runs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

BASE = Path(__file__).resolve().parents[1]
DATASETS = ('bdd100k', 'nuimages')
SEEDS = (42, 43, 44, 45, 46)
PRIMARY = ('shared', 'conventional', 'original', 'context_moe', 'revised')
ABLATIONS = ('no_context', 'no_context_routing', 'no_context_aux', 'no_specialization', 'decoupled')
LABELS = {'shared': 'Shared classifier', 'conventional': 'Conventional MoE',
          'original': 'Original CSA-GMoE', 'context_moe': 'Context MoE',
          'revised': 'Revised CSA-GMoE', 'no_context': 'Without all context',
          'no_context_routing': 'Without context in assignment',
          'no_context_aux': 'Without context auxiliary loss',
          'no_specialization': 'Without weighted expert loss',
          'decoupled': 'Detached routing gradients'}
BLUE = '#0000ff'


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def access(value, path):
    for key in path.split('.'):
        value = value[key]
    return value


def summary(values):
    values = list(values)
    if any(x is None for x in values):
        return {'mean': None, 'sample_sd': None, 'values': values}
    a = np.asarray(values, dtype=np.float64)
    if not np.isfinite(a).all() or len(a) != len(SEEDS):
        raise ValueError('Expected five finite training-seed observations')
    return {'mean': float(a.mean()), 'sample_sd': float(a.std(ddof=1)), 'values': values}


def load_runs(root):
    records = {}
    evidence = []
    protocols = {d: set() for d in DATASETS}
    for dataset in DATASETS:
        for variant in PRIMARY + ABLATIONS:
            group = []
            for seed in SEEDS:
                run = root / dataset / variant / f'seed{seed}'
                ev = run / 'evaluation'
                for marker in (run / 'JOB_COMPLETED.json', run / 'COMPLETED.json', ev / 'COMPLETED.json'):
                    if not marker.is_file():
                        raise ValueError(f'Incomplete run {run}')
                completed, meta, metrics = (read(ev / name) for name in ('COMPLETED.json', 'metadata.json', 'metrics.json'))
                if sha(ev / 'metrics.json') != completed['metrics_sha256']:
                    raise ValueError(f'Metrics hash mismatch {run}')
                if (meta['dataset'], meta['variant'], meta['seed'], meta['smoke'], meta['split']) != (dataset, variant, seed, False, 'test'):
                    raise ValueError(f'Wrong evaluation identity {run}')
                if metrics['prediction']['n'] != {'bdd100k': 10000, 'nuimages': 16445}[dataset]:
                    raise ValueError(f'Wrong test size {run}')
                protocols[dataset].add((meta['protocol_hash'], tuple(sorted(meta['manifest_hashes'].items()))))
                group.append(metrics)
                evidence.append({'dataset': dataset, 'variant': variant, 'seed': seed,
                                 'metrics_sha256': sha(ev / 'metrics.json'),
                                 'metadata_sha256': sha(ev / 'metadata.json'),
                                 'checkpoint_sha256': meta['checkpoint_sha256']})
            records[(dataset, variant)] = group
    if any(len(x) != 1 for x in protocols.values()):
        raise ValueError('Mixed experimental protocols or manifests within a dataset')
    return records, evidence


def aggregate(records):
    metrics = {'macro_f1': 'prediction.macro_f1', 'map': 'prediction.map',
               'macro_auroc': 'prediction.macro_auroc', 'macro_ece': 'prediction.macro_ece',
               'normalized_routing_entropy': 'routing.normalized_entropy',
               'routing_competence_gain': 'routing.competence_gain'}
    groups = {}
    for (dataset, variant), values in records.items():
        group = {name: summary(access(m, path) for m in values) for name, path in metrics.items()}
        group['learned_minus_uniform_f1_pp'] = summary(
            100 * (m['prediction']['macro_f1'] - m['uniform_feature_fusion']['macro_f1']) for m in values)
        group['per_class_f1'] = [summary(m['prediction']['per_class_f1'][j] for m in values) for j in range(3)]
        group['positive_counts'] = values[0]['prediction']['positive_counts']
        if any(m['prediction']['positive_counts'] != group['positive_counts'] for m in values):
            raise ValueError('Inconsistent class support')
        groups.setdefault(dataset, {})[variant] = group
    return groups


def verify_existing_summary(groups, report):
    path = report / 'seed_summary.csv'
    rows = list(csv.DictReader(path.open()))
    if len(rows) != 100:
        raise ValueError('Expected 100 metric rows in the existing report')
    seen = set()
    for row in rows:
        identity = row['dataset'], row['variant'], row['metric']
        if identity in seen:
            raise ValueError('Duplicate report aggregate')
        seen.add(identity)
        if row['n_seeds'] != '5' or row['n_defined'] != '5' or row['complete_five_seeds'] != 'True' or row['smoke'] != 'False':
            raise ValueError('Incomplete or smoke report aggregate')
        expected = groups[row['dataset']][row['variant']][row['metric']]
        if not np.isclose(float(row['mean']), expected['mean'], rtol=0, atol=1e-12):
            raise ValueError('Mean differs from saved evaluation metrics')
        if not np.isclose(float(row['seed_sample_sd']), expected['sample_sd'], rtol=0, atol=1e-12):
            raise ValueError('Sample SD differs from saved evaluation metrics')
    return {'rows_verified': len(rows), 'sha256': sha(path), 'absolute_tolerance': 1e-12}


def cell(group, metric, scale=100, decimals=2):
    stat = group[metric]
    if stat['mean'] is None:
        return '--'
    return rf'${stat["mean"] * scale:.{decimals}f}\,\pm\,{stat["sample_sd"] * scale:.{decimals}f}$'


def tables(groups, directory):
    directory.mkdir(parents=True, exist_ok=True)
    start = ['\\begin{table*}[t]', '\\centering', '\\begingroup\\color{blue}', '\\small',
             '\\setlength{\\tabcolsep}{5pt}', '\\renewcommand{\\arraystretch}{1.10}']
    lines = start + [
        r'\caption{Full-test prediction performance across five training seeds. Entries give the mean and sample standard deviation in percent. Higher macro F1 and mAP are better. Lower classwise expected calibration error is better. mAP measures multilabel image-level classification rather than box detection.}',
        r'\label{tab:desktop-primary}',
        r'\begin{tabular}{lrrrrrr}', r'\toprule',
        r'& \multicolumn{3}{c}{BDD100K} & \multicolumn{3}{c}{nuImages} \\',
        r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}',
        r'Model & Macro F1 & mAP & ECE & Macro F1 & mAP & ECE \\', r'\midrule']
    for variant in PRIMARY:
        values = [cell(groups[dataset][variant], metric) for dataset in DATASETS for metric in ('macro_f1', 'map', 'macro_ece')]
        lines.append(LABELS[variant] + ' & ' + ' & '.join(values) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\endgroup', r'\end{table*}', '']
    (directory / 'desktop_primary.tex').write_text('\n'.join(lines))
    lines = start + [
        r'\caption{Ablations under the same data and optimization protocol. Entries give the mean and sample standard deviation across five training seeds. F1 is expressed in percent. $G$ is the reduction in expected standalone expert BCE relative to uniform expert weighting and is scaled by $10^3$. It does not measure the effect of routing on the fused prediction.}',
        r'\label{tab:desktop-ablations}', r'\begin{tabular}{lrrrr}', r'\toprule',
        r'& \multicolumn{2}{c}{BDD100K} & \multicolumn{2}{c}{nuImages} \\',
        r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}',
        r'Variant & Macro F1 & $10^3G$ & Macro F1 & $10^3G$ \\', r'\midrule']
    for variant in ('revised',) + ABLATIONS:
        values = []
        for dataset in DATASETS:
            values += [cell(groups[dataset][variant], 'macro_f1'), cell(groups[dataset][variant], 'routing_competence_gain', scale=1000, decimals=3)]
        lines.append(LABELS[variant] + ' & ' + ' & '.join(values) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\endgroup', r'\end{table*}', '']
    (directory / 'desktop_ablations.tex').write_text('\n'.join(lines))


def routing_figure(groups, directory):
    directory.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5,
        'text.color': BLUE, 'axes.labelcolor': BLUE, 'axes.edgecolor': BLUE,
        'xtick.color': BLUE, 'ytick.color': BLUE, 'axes.titlecolor': BLUE,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'figure.facecolor': 'white'})
    variants = PRIMARY[1:]
    fig, axes = plt.subplots(2, 2, figsize=(7.35, 5.1), constrained_layout=True)
    offsets = np.linspace(-.14, .14, len(SEEDS))
    for row, dataset in enumerate(DATASETS):
        for column, (metric, scale, xlabel) in enumerate([
                ('normalized_routing_entropy', 1, 'Normalized routing entropy'),
                ('routing_competence_gain', 1000, r'Expert-risk gain ($10^{-3}$ BCE)')]):
            ax = axes[row, column]
            for index, variant in enumerate(variants):
                stat = groups[dataset][variant][metric]
                ax.scatter(np.asarray(stat['values']) * scale, index + offsets,
                           marker='x', color=BLUE, alpha=.4, s=18, linewidths=.65, zorder=2)
                ax.errorbar(stat['mean'] * scale, index, xerr=stat['sample_sd'] * scale,
                            fmt='o', color=BLUE, markersize=4, markerfacecolor='white',
                            markeredgewidth=1, capsize=3, linewidth=1.15, zorder=3)
            ax.set_yticks(np.arange(len(variants)), [LABELS[v] for v in variants])
            ax.set_ylim(len(variants) - .6, -.5)
            ax.set_xlabel(xlabel)
            panel = 'abcd'[2 * row + column]
            ax.set_title(f'({panel}) ' + ('BDD100K' if dataset == 'bdd100k' else 'nuImages'), loc='left', fontsize=9)
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.grid(axis='x', color=BLUE, alpha=.12, linewidth=.5)
            ax.set_axisbelow(True)
            if column == 0:
                ax.set_xlim(.68, 1.025)
                ax.axvline(1, color=BLUE, linestyle=':', linewidth=.7, alpha=.65)
            else:
                ax.axvline(0, color=BLUE, linestyle='--', linewidth=.7, alpha=.7)
    for extension in ('pdf', 'png'):
        fig.savefig(directory / f'desktop_routing.{extension}', dpi=230)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, default=BASE / 'results/v1/runs')
    parser.add_argument('--report', type=Path, default=BASE / 'results/v1/report')
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    records, evidence = load_runs(args.runs)
    groups = aggregate(records)
    verification = verify_existing_summary(groups, args.report)
    contrasts = {}
    for dataset in DATASETS:
        reference = groups[dataset]['revised']
        contrasts[dataset] = {}
        for variant in PRIMARY + ABLATIONS:
            if variant == 'revised':
                continue
            other = groups[dataset][variant]
            contrasts[dataset][variant] = {
                metric: {'revised_minus_other': reference[metric]['mean'] - other[metric]['mean'],
                         'revised_minus_other_percentage_points': 100 * (reference[metric]['mean'] - other[metric]['mean']),
                         'revised_relative_change_percent': 100 * (reference[metric]['mean'] - other[metric]['mean']) / other[metric]['mean']}
                for metric in ('macro_f1', 'map', 'macro_ece')}
    args.output.mkdir(parents=True, exist_ok=True)
    audit = {'runs': len(evidence), 'seeds': list(SEEDS), 'datasets': list(DATASETS),
             'test_counts': {'bdd100k': 10000, 'nuimages': 16445}, 'groups': groups,
             'revised_contrasts': contrasts, 'existing_report_verification': verification,
             'uncertainty': 'Independent training-seed sample SD with ddof=1. No significance test or equivalence test is claimed.',
             'source_evidence': evidence,
             'interpretation': 'The revised method does not consistently improve macro F1. Near-uniform routing must not be interpreted as evidence of functional specialization or sparse computation savings.'}
    (args.output / 'desktop_audit.json').write_text(json.dumps(audit, indent=2, allow_nan=False) + '\n')
    tables(groups, args.output / 'Tables')
    routing_figure(groups, args.output / 'Figures')
    print('Verified 100 completed runs and 100 existing report aggregates.')
    print('Generated two compact desktop tables and one routing figure in PDF and PNG.')


if __name__ == '__main__':
    main()
