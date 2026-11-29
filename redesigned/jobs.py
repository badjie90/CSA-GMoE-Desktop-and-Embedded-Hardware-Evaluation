"""Immutable experiment queues and serial workers; no full queue starts automatically."""
from __future__ import annotations
import argparse
import fcntl
import os
import shutil
import time
from pathlib import Path
import torch
from .common import ROOT, read_json, save_json, sha256
from .train import resolved_config, train
from .evaluate import evaluate_checkpoint

PRIMARY = ['shared', 'conventional', 'original', 'context_moe', 'revised']
ABLATIONS = ['no_context', 'no_context_routing', 'no_context_aux', 'no_specialization', 'decoupled']

def generate(suite, output):
    output = Path(output)
    if output.exists(): raise FileExistsError(f'Queue already exists; reuse it: {output}')
    variants = PRIMARY if suite == 'primary' else ABLATIONS
    jobs = [{'dataset': dataset, 'variant': variant, 'seed': seed,
             'config': 'configs/base.json', 'manifest': f'results/v1/manifests/{dataset}',
             'output': f'results/v1/runs/{dataset}/{variant}/seed{seed}'}
            for dataset in ('bdd100k', 'nuimages') for variant in variants for seed in (42, 43, 44, 45, 46)]
    save_json(output, {'version': 1, 'suite': suite, 'jobs': jobs}); print(f'{len(jobs)} jobs written to {output}')

def complete(job):
    root = Path(job['output'])
    try:
        status = read_json(root / 'COMPLETED.json')
        if status['smoke'] or not status['onnx_validated']: return False
        ckpt = root / 'checkpoints/best.pt'
        saved = torch.load(ckpt, map_location='cpu', weights_only=True)
        expected = resolved_config(job['config'], job['dataset'], job['variant'], job['seed'])
        info = read_json(Path(job['manifest']) / 'info.json')
        expected['model']['context_sizes'] = info['context_sizes']
        if saved['config'] != expected or saved['manifest_hashes'] != info['audit']['partition_hashes']: return False
        if saved['config']['seed'] != job['seed'] or saved['config']['model']['variant'] != job['variant']: return False
        export = read_json(root / 'onnx/manifest.json'); done = read_json(root / 'onnx/COMPLETED.json')
        if sha256(root / 'onnx/manifest.json') != done['manifest_sha256'] or sha256(ckpt) != export['checkpoint_sha256']: return False
        for component in export['components'].values():
            if sha256(root / 'onnx' / component['file']) != component['sha256']: return False
        meta = read_json(root / 'evaluation/metadata.json'); done = read_json(root / 'evaluation/COMPLETED.json')
        if meta['smoke'] or meta['checkpoint_sha256'] != export['checkpoint_sha256']: return False
        if sha256(root / 'evaluation/predictions.npz') != meta['predictions_sha256']: return False
        if sha256(root / 'evaluation/metrics.json') != done['metrics_sha256']: return False
        return True
    except (OSError, ValueError, KeyError, RuntimeError): return False

def preserve_partial(path):
    path = Path(path)
    if path.exists():
        target = ROOT / 'results/failed_artifacts' / f'{time.time_ns()}_{path.name}'
        target.parent.mkdir(parents=True, exist_ok=True); shutil.move(str(path), target)
        print(f'Preserved incomplete artifacts at {target}', flush=True)

def worker(queue, slot, workers, device):
    jobs = read_json(queue)['jobs']
    if not 0 <= slot < workers: raise ValueError('Invalid worker slot')
    for index, job in enumerate(jobs):
        if index % workers != slot: continue
        root = Path(job['output']); root.parent.mkdir(parents=True, exist_ok=True)
        with open(root.parent / (root.name + '.lock'), 'w') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if complete(job): print(f'SKIP complete {root}', flush=True); continue
            print(f'START {root}', flush=True)
            try:
                config = resolved_config(job['config'], job['dataset'], job['variant'], job['seed'])
                if not (root / 'COMPLETED.json').exists():
                    if root.exists() and not (root / 'checkpoints/last.pt').exists(): preserve_partial(root)
                    if (root / 'onnx').exists() and not (root / 'onnx/COMPLETED.json').exists(): preserve_partial(root / 'onnx')
                    train(config, job['manifest'], root, device, resume=(root / 'checkpoints/last.pt').exists())
                elif not (root / 'onnx/COMPLETED.json').exists():
                    raise RuntimeError('Completed training has missing ONNX artifacts; inspect before restarting')
                # Evaluation is deterministic and can be safely restarted into a
                # new directory, preserving the incomplete family for diagnosis.
                if (root / 'evaluation').exists(): preserve_partial(root / 'evaluation')
                evaluate_checkpoint(root / 'checkpoints/best.pt', job['manifest'], root / 'evaluation', device, config['batch_size'], config['workers'])
                if not complete(job): raise RuntimeError('Final artifact validation failed')
                save_json(root / 'JOB_COMPLETED.json', {'queue': str(queue), 'job': job})
                print(f'DONE {root}', flush=True)
            except Exception as exc:
                save_json(root.parent / (root.name + '_FAILED.json'), {'error': repr(exc), 'job': job})
                raise

def audit(queue):
    jobs = read_json(queue)['jobs']; rows = [{'job': job, 'complete': complete(job)} for job in jobs]
    save_json(str(queue) + '.audit.json', rows)
    count = sum(r['complete'] for r in rows); print(f'{count}/{len(rows)} complete; {len(rows)-count} pending/failed')
    return count == len(rows)

if __name__ == '__main__':
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='command',required=True)
    g=sub.add_parser('generate');g.add_argument('--suite',choices=['primary','ablations'],required=True);g.add_argument('--output',required=True)
    w=sub.add_parser('worker');w.add_argument('--queue',required=True);w.add_argument('--slot',type=int,required=True);w.add_argument('--workers',type=int,required=True);w.add_argument('--device',default='cuda:0')
    a=sub.add_parser('audit');a.add_argument('--queue',required=True)
    args=p.parse_args()
    if args.command=='generate':generate(args.suite,args.output)
    elif args.command=='worker':worker(args.queue,args.slot,args.workers,args.device)
    else:raise SystemExit(0 if audit(args.queue) else 1)
