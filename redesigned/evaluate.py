"""Clean evaluation, offline competence diagnostics, and saved per-image evidence."""
from __future__ import annotations
import argparse
import time
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import f1_score, average_precision_score, roc_auc_score
from .common import save_json, sha256
from .data import load_manifest, loader
from .models import CSA


def prediction_metrics(y, p, bins=15):
    y = np.asarray(y); p = np.asarray(p, dtype=np.float64)
    if y.shape != p.shape or y.ndim != 2 or len(y) == 0: raise ValueError('Invalid prediction shape')
    if not np.isin(y, [0, 1]).all() or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)): raise ValueError('Invalid labels/probabilities')
    fs = f1_score(y, p >= .5, average=None, zero_division=0)
    ap = []; auc = []; ece = []
    for j in range(y.shape[1]):
        support = len(np.unique(y[:, j])) == 2
        ap.append(float(average_precision_score(y[:, j], p[:, j])) if support else None)
        auc.append(float(roc_auc_score(y[:, j], p[:, j])) if support else None)
        # Equal width bins [0,1/B), ... with p=1 included in final bin.
        indices = np.minimum((p[:, j] * bins).astype(int), bins - 1)
        ece.append(float(sum(np.mean(indices == b) * abs(p[indices == b, j].mean() - y[indices == b, j].mean())
                       for b in range(bins) if np.any(indices == b))))
    return {'macro_f1': float(fs.mean()), 'bce': float(bce(y, p).mean()), 'per_class_f1': fs.tolist(),
            'map': float(np.mean(ap)) if all(v is not None for v in ap) else None,
            'macro_auroc': float(np.mean(auc)) if all(v is not None for v in auc) else None,
            'per_class_ap': ap, 'per_class_auroc': auc, 'macro_ece': float(np.mean(ece)),
            'per_class_ece': ece, 'ece_bins': bins, 'threshold': .5, 'n': len(y),
            'positive_counts': y.sum(0).astype(int).tolist(), 'prevalence': y.mean(0).tolist(),
            'ranking_metric_policy': 'strict macro; null when any class has no positive or no negative'}

def bce(y, p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return -(y * np.log(p) + (1 - y) * np.log1p(-p)).mean(-1)

def summarize(arrays, info, min_support=30):
    y = arrays['labels']; p = arrays['probabilities']; ep = arrays['expert_probabilities']; r = arrays['routing']
    E = r.shape[1]
    if not np.isfinite(r).all() or np.any(r < 0) or not np.allclose(r.sum(1), 1, atol=1e-5): raise ValueError('Invalid routing probabilities')
    if not np.isfinite(ep).all() or np.any((ep < 0) | (ep > 1)): raise ValueError('Invalid expert probabilities')
    if 'ids' in arrays and len(set(arrays['ids'])) != len(y): raise ValueError('Duplicate evaluation IDs')
    risks = bce(y[:, None, :], ep)
    result = {'prediction': prediction_metrics(y, p), 'experts': [prediction_metrics(y, ep[:, e]) for e in range(E)],
              'expert_mean_bce': risks.mean(0).tolist(), 'subgroups': [], 'exclusions': []}
    entropy = -(r * np.log(np.clip(r, 1e-12, 1))).sum(1) / np.log(E) if E > 1 else np.zeros(len(y))
    centered_r = r - r.mean(1, keepdims=True); competence = -(risks - risks.mean(1, keepdims=True))
    denominator = np.linalg.norm(centered_r, axis=1) * np.linalg.norm(competence, axis=1)
    valid = denominator > 1e-10
    alignment = ((centered_r * competence).sum(1)[valid] / denominator[valid])
    result['routing'] = {'mean_weight': r.mean(0).tolist(), 'dominant_frequency': np.bincount(r.argmax(1), minlength=E).astype(float).__truediv__(len(r)).tolist(),
        'normalized_entropy': float(entropy.mean()) if E > 1 else None, 'competence_correlation': float(alignment.mean()) if valid.any() else None,
        'correlation_support': int(valid.sum()), 'correlation_excluded': int((~valid).sum()), 'competence_gain': float((risks.mean(1) - (r * risks).sum(1)).mean()),
        'offline_oracle_gain': float(risks.mean(0).min() - risks.min(1).mean()),
        'interpretation': 'Expected standalone expert risk gain, not fused prediction gain. Offline oracle is not deployable. Balance alone is not specialization.'}
    for population, selected in [('positive_frames', y.sum(1) > 0), ('empty_frames', y.sum(1) == 0)]:
        result['routing'][population] = {'n': int(selected.sum()), 'competence_gain': float((risks.mean(1) - (r * risks).sum(1))[selected].mean()) if selected.any() else None}
    contexts = arrays['contexts']
    for j, name in enumerate(info['context_names']):
        inverse = {v: k for k, v in info['context_maps'][j].items()}
        for category in [-1] + sorted(inverse):
            selected = contexts[:, j] == category; n = int(selected.sum())
            if not n: continue
            suby = y[selected]; supported = n >= min_support
            class_support = ((suby.sum(0) >= 5) & ((n - suby.sum(0)) >= 5)).all()
            result['subgroups'].append({'dimension': name, 'category': inverse.get(category, 'unknown'), 'n': n,
                'positive_counts': suby.sum(0).astype(int).tolist(), 'prevalence': suby.mean(0).tolist(),
                'sufficient_support': bool(supported), 'f1_supported': bool(supported and class_support),
                'expert_bce': risks[selected].mean(0).tolist(),
                'expert_macro_f1': [prediction_metrics(suby, ep[selected, e])['macro_f1'] for e in range(E)] if supported and class_support else [None] * E,
                'mean_routing': r[selected].mean(0).tolist()})
    if 'uniform_probabilities' in arrays:
        result['uniform_feature_fusion'] = prediction_metrics(y, arrays['uniform_probabilities'])
    if 'excluded_probabilities' in arrays:
        for e in range(E):
            metrics = prediction_metrics(y, arrays['excluded_probabilities'][:, e])
            result['exclusions'].append({'expert': e, 'macro_f1': metrics['macro_f1'],
                'delta_macro_f1': metrics['macro_f1'] - result['prediction']['macro_f1'],
                'mean_absolute_probability_change': float(np.abs(arrays['excluded_probabilities'][:, e] - p).mean())})
    if 'flipped_routing' in arrays:
        q = arrays['flipped_routing']; mid = (r + q) / 2
        js = .5 * ((r * np.log(np.clip(r, 1e-12, 1) / np.clip(mid, 1e-12, 1))).sum(1) + (q * np.log(np.clip(q, 1e-12, 1) / np.clip(mid, 1e-12, 1))).sum(1))
        fp = arrays['flipped_probabilities']
        result['horizontal_flip'] = {'route_agreement': float((r.argmax(1) == q.argmax(1)).mean()),
            'route_js_divergence': float(js.mean()), 'probability_l1': float(np.abs(fp - p).mean()),
            'label_agreement': float(((fp >= .5) == (p >= .5)).mean()), 'macro_f1': prediction_metrics(y, fp)['macro_f1'],
            'interpretation': 'Standard clean transformation; route changes alone do not establish harmful instability.'}
    return result

@torch.no_grad()
def benchmark(model, device, image_size=224, batch_size=1, warmup=5, iterations=20):
    model.eval(); x = torch.zeros(batch_size, 3, image_size, image_size, device=device)
    sync = lambda: torch.cuda.synchronize(device) if device.type == 'cuda' else None
    for _ in range(warmup): model.inference(x)
    sync()
    if device.type == 'cuda': torch.cuda.reset_peak_memory_stats(device)
    elapsed = []
    for _ in range(iterations):
        sync(); start = time.perf_counter(); model.inference(x); sync(); elapsed.append(time.perf_counter() - start)
    return {'device': str(device), 'hardware': torch.cuda.get_device_name(device) if device.type == 'cuda' else __import__('platform').processor(),
            'precision': 'float32', 'batch_size': batch_size, 'warmup': warmup, 'iterations': iterations,
            'latency_ms_per_image': 1000 * float(np.mean(elapsed)) / batch_size,
            'latency_ms_per_batch_p50': 1000 * float(np.median(elapsed)),
            'peak_gpu_allocated_bytes': torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None,
            'scope': 'inference only; excludes preprocessing, I/O and transfer; dense all-expert computation',
            'parameters_total': sum(p.numel() for p in model.parameters()),
            'parameters_trainable': sum(p.numel() for p in model.parameters() if p.requires_grad)}

@torch.no_grad()
def collect(model, batches, device, max_batches=0):
    model.eval(); collected = {}
    def add(key, value): collected.setdefault(key, []).append(value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value))
    for i, batch in enumerate(batches):
        x = batch['image'].to(device); out = model(x)
        add('ids', batch['id']); add('labels', batch['labels']); add('contexts', batch['contexts'])
        add('probabilities', out['logits'].sigmoid()); add('expert_probabilities', out['expert_logits'].sigmoid())
        add('routing', out['routing']); add('expert_features', out['expert_features'])
        add('uniform_probabilities', model.fused_head(out['expert_features'].mean(1)).sigmoid())
        flip_p, flip_r, _ = model.inference(x.flip(-1))
        add('flipped_probabilities', flip_p); add('flipped_routing', flip_r)
        if model.num_experts > 1:
            excluded = []
            for e in range(model.num_experts):
                # Softmax over remaining logits remains defined even when p_e
                # rounds to one; it is exactly renormalized soft routing.
                mask = torch.ones_like(out['gate_logits']); mask[:, e] = 0
                weights = out['gate_logits'].masked_fill(mask == 0, -torch.inf).softmax(-1)
                excluded.append(model.fused_head((out['expert_features'] * weights[:, :, None]).sum(1)).sigmoid())
            add('excluded_probabilities', torch.stack(excluded, 1))
        if max_batches and i + 1 >= max_batches: break
    return {k: np.concatenate(v) for k, v in collected.items()}

def evaluate_checkpoint(checkpoint, manifest, output, device='cpu', batch_size=32, workers=4, max_batches=0):
    output = Path(output)
    if output.exists(): raise FileExistsError(output)
    payload = torch.load(checkpoint, map_location='cpu', weights_only=True); config = payload['config']
    info, splits = load_manifest(manifest)
    if payload['manifest_hashes'] != info['audit']['partition_hashes']: raise ValueError('Evaluation manifest differs from training')
    if payload.get('training_stage', 'stage3') != 'stage3': raise ValueError('Evaluate a completed stage3 model')
    model = CSA({**config['model'], 'pretrained': False}); model.load_state_dict(payload['model']); device = torch.device(device); model.to(device)
    arrays = collect(model, loader(splits['test'], False, batch_size, workers, config['seed']), device, max_batches)
    if not max_batches and len(arrays['labels']) != len(splits['test']): raise ValueError('Incomplete test evaluation')
    metrics = summarize(arrays, info); metrics['efficiency'] = benchmark(model, device, warmup=1 if max_batches else 5, iterations=2 if max_batches else 20)
    output.mkdir(parents=True); np.savez_compressed(output / 'predictions.npz', **arrays)
    smoke = bool(config.get('smoke') or max_batches)
    save_json(output / 'metrics.json', metrics)
    save_json(output / 'metadata.json', {'dataset': info['dataset'], 'variant': config['model']['variant'], 'seed': config['seed'],
        'smoke': smoke, 'split': 'test', 'checkpoint_sha256': sha256(checkpoint), 'checkpoint_epoch': payload['epoch'],
        'manifest_hashes': payload['manifest_hashes'], 'protocol_hash': config['protocol_hash'],
        'source_digest': payload['provenance']['source_digest'], 'classes': info['classes'],
        'context_names': info['context_names'], 'context_maps': info['context_maps'], 'preprocessing': info['preprocessing'],
        'exclusion_policy': 'remove expert, softmax remaining logits, same frozen fused head; no retraining',
        'predictions_sha256': sha256(output / 'predictions.npz'), 'config': config})
    save_json(output / 'COMPLETED.json', {'smoke': smoke, 'n': len(arrays['labels']), 'metrics_sha256': sha256(output / 'metrics.json')})
    return metrics

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--checkpoint', required=True); p.add_argument('--manifest', required=True); p.add_argument('--output', required=True)
    p.add_argument('--device', default='cuda:0'); p.add_argument('--batch-size', type=int, default=32); p.add_argument('--workers', type=int, default=4); p.add_argument('--max-batches', type=int, default=0)
    a = p.parse_args(); evaluate_checkpoint(a.checkpoint, a.manifest, a.output, a.device, a.batch_size, a.workers, a.max_batches)
