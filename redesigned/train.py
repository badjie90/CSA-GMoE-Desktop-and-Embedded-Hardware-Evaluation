"""Matched clean training; validation-only checkpoint selection; epoch-boundary resume."""
from __future__ import annotations
import argparse
import copy
import math
import time
from pathlib import Path
import numpy as np
import torch
from .common import read_json, save_json, seed_all, provenance, digest, atomic_checkpoint
from .data import load_manifest, loader
from .models import CSA, ARCHITECTURE_VERSION, VARIANTS
from .losses import Competence, compute_loss
from .evaluate import prediction_metrics


MAX_CONSECUTIVE_AMP_OVERFLOWS = 32


def optimizer_step(optimizer, scaler, max_norm):
    """Clip finite unscaled gradients; let GradScaler handle FP16 overflow.

    Inspect the norm without changing gradients. On an actual overflow,
    unscale_ has already recorded it, so scaler.step skips the optimizer update
    and scaler.update lowers the scale. Never clip or replace invalid gradients
    before the scaler consumes its recorded overflow state.
    """
    scaler.unscale_(optimizer)
    parameters = [p for group in optimizer.param_groups for p in group['params'] if p.grad is not None]
    if not parameters:
        raise RuntimeError('No parameter gradients were produced')
    gradients = [p.grad for p in parameters]
    norm = torch.nn.utils.get_total_norm(gradients, error_if_nonfinite=False)
    stepped = bool(torch.isfinite(norm))
    if stepped:
        torch.nn.utils.clip_grads_with_norm_(parameters, max_norm, norm)
    else:
        # An overflowing norm reduction with otherwise finite gradients is not
        # an AMP overflow: GradScaler would NOT skip that optimizer update.
        finite_gradients = bool(torch.stack([torch.isfinite(g).all() for g in gradients]).all())
        if finite_gradients:
            raise FloatingPointError('Gradient norm is nonfinite despite finite gradients; optimizer update refused')
        if not scaler.is_enabled():
            raise FloatingPointError('Nonfinite gradients without FP16 gradient scaling; optimizer update refused')
    scale_before = float(scaler.get_scale())
    scaler.step(optimizer)
    scaler.update()
    return {'stepped': stepped, 'gradient_norm': float(norm) if stepped else None,
            'scale_before': scale_before, 'scale_after': float(scaler.get_scale())}


def resolved_config(path, dataset, variant, seed, smoke=False, production_smoke=False):
    c = copy.deepcopy(read_json(path)); c.update(dataset=dataset, seed=seed, smoke=smoke)
    c['model']['variant'] = variant
    if smoke:
        c.update(epochs=3, batch_size=2, workers=0, max_train_batches=2, max_val_batches=2)
        c['model']['pretrained'] = False
        if not production_smoke: c['model']['backbone'] = 'tiny'
        c['loss']['warmup_epochs'] = 1
    # Variant is excluded; all principal models share this budget/data protocol.
    c['protocol_hash'] = digest({**{k: c[k] for k in ('dataset', 'epochs', 'batch_size', 'image_size', 'optimizer', 'selection', 'smoke', 'stages', 'loss')}, 'backbone': c['model']['backbone'], 'pretrained': c['model']['pretrained']})
    return c

@torch.no_grad()
def validate(model, batches, device, max_batches=0):
    model.eval(); labels = []; probabilities = []
    for i, b in enumerate(batches):
        logits = model(b['image'].to(device))['logits']
        labels.append(b['labels'].numpy()); probabilities.append(logits.sigmoid().cpu().numpy())
        if max_batches and i + 1 >= max_batches: break
    return prediction_metrics(np.concatenate(labels), np.concatenate(probabilities))

def train(config, manifest, output, device='cuda:0', resume=False):
    output = Path(output); device = torch.device(device)
    if device.type == 'cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable; use --device cpu only for smoke')
    if device.type == 'cpu' and not config.get('smoke'): raise ValueError('Full training requires CUDA; run smoke on CPU')
    if config.get('image_size') != 224 and not config.get('smoke'): raise ValueError('Production preprocessing must be 224/255')
    if config['model']['backbone'] == 'tiny' and not config.get('smoke'): raise ValueError('Tiny backbone is smoke only')
    info, splits = load_manifest(manifest)
    if info['dataset'] != config['dataset']: raise ValueError('Dataset/config mismatch')
    config = copy.deepcopy(config); config['model']['context_sizes'] = info['context_sizes']
    if output.exists() and not resume: raise FileExistsError(output)
    if resume and not (output / 'checkpoints/last.pt').is_file(): raise FileNotFoundError('No last checkpoint to resume')
    if (output / 'COMPLETED.json').exists(): raise FileExistsError('Training already complete')
    output.mkdir(parents=True, exist_ok=True); seed_all(config['seed'])
    model = CSA({**config['model'], 'pretrained': False if resume else config['model'].get('pretrained', True)}).to(device)
    table = Competence(info['context_sizes'], model.num_experts, config['loss'].get('context_prior', 20.)).to(device)
    opt = config['optimizer']; backbone_ids = {id(p) for p in model.backbone.parameters()}
    optimizer = torch.optim.AdamW([{'params': model.backbone.parameters(), 'lr': opt['backbone_lr']},
        {'params': [p for p in model.parameters() if id(p) not in backbone_ids], 'lr': opt['head_lr']}], weight_decay=opt['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config['epochs'], eta_min=opt['min_lr'])
    amp_enabled = device.type == 'cuda' and config.get('amp', True)
    amp_dtype = torch.float16 if config.get('amp_dtype', 'float16') == 'float16' else torch.bfloat16
    scaler = torch.amp.GradScaler(device.type, enabled=amp_enabled and amp_dtype == torch.float16)
    targets = np.array([r['labels'] for r in splits['train']], dtype=np.float32)
    counts = targets.sum(0)
    val_targets = np.array([r['labels'] for r in splits['val']])
    if np.any(val_targets.sum(0) == 0) or np.any(val_targets.sum(0) == len(val_targets)):
        raise ValueError('Full validation partition must contain both outcomes for every class')
    if np.any(counts == 0): raise ValueError('Training partition lacks a positive class')
    pos_weight = torch.tensor((len(targets) - counts) / counts, device=device)
    history = []; best = -math.inf; stale = 0; start_epoch = 1; training_seconds = 0.; prov = provenance()
    consecutive_amp_overflows = 0
    if resume:
        saved = torch.load(output / 'checkpoints/last.pt', map_location='cpu', weights_only=True)
        if saved['config'] != config or saved['manifest_hashes'] != info['audit']['partition_hashes']: raise ValueError('Resume config or manifests differ')
        if saved['provenance']['source_digest'] != prov['source_digest']: raise ValueError('Source changed since checkpoint; use a new versioned run')
        model.load_state_dict(saved['model']); optimizer.load_state_dict(saved['optimizer']); scheduler.load_state_dict(saved['scheduler'])
        scaler.load_state_dict(saved['scaler']); table.load_state_dict(saved['competence'])
        best = saved['best']; stale = saved['stale']; start_epoch = saved['epoch'] + 1; history = saved['history']; training_seconds = saved['training_seconds']
        consecutive_amp_overflows = saved.get('consecutive_amp_overflows', 0)
    save_json(output / 'config.json', config); save_json(output / 'provenance.json', prov); save_json(output / 'split_audit.json', info['audit'])
    print(f'Training device={device} AMP={amp_enabled} dtype={amp_dtype} batch_size={config["batch_size"]} '
          f'max_epochs={config["epochs"]} smoke={config.get("smoke", False)}', flush=True)
    for epoch in range(start_epoch, config['epochs'] + 1):
        if stale >= config['selection']['patience']: break
        # Epoch-specific worker/shuffle/dropout seeds make boundary resume exact.
        epoch_seed = config['seed'] + epoch * 1009; seed_all(epoch_seed)
        train_loader = loader(splits['train'], True, config['batch_size'], config['workers'], epoch_seed, config['image_size'])
        val_loader = loader(splits['val'], False, config['batch_size'], config['workers'], config['seed'], config['image_size'])
        model.train(); sums = {}; seen = 0; tic = time.perf_counter()
        optimizer_updates = 0; amp_skipped_updates = 0
        loss_config = dict(config['loss'])
        stages = config.get('stages', {'stage1_epochs': 0, 'stage2_epochs': 0})
        n1, n2 = stages['stage1_epochs'], stages['stage2_epochs']
        stage = 'stage1' if epoch <= n1 else 'stage2' if epoch <= n1 + n2 else 'stage3'
        loss_config['stage'] = stage
        for number, b in enumerate(train_loader, 1):
            x, y, c = b['image'].to(device), b['labels'].to(device), b['contexts'].to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                out = model(x); loss, parts, risks = compute_loss(model, out, y, c, pos_weight, table, epoch, loss_config)
            if not torch.isfinite(loss): raise FloatingPointError(f'Nonfinite loss at epoch {epoch}, batch {number}')
            scaler.scale(loss).backward()
            update = optimizer_step(optimizer, scaler, opt['clip_norm'])
            if update['stepped']:
                optimizer_updates += 1; consecutive_amp_overflows = 0
            else:
                amp_skipped_updates += 1; consecutive_amp_overflows += 1
                print(f'AMP overflow: epoch={epoch} batch={number}; optimizer update skipped; '
                      f'loss_scale={update["scale_before"]:g}->{update["scale_after"]:g}; '
                      f'consecutive={consecutive_amp_overflows}', flush=True)
                if consecutive_amp_overflows >= MAX_CONSECUTIVE_AMP_OVERFLOWS:
                    raise FloatingPointError(f'{consecutive_amp_overflows} consecutive AMP overflows; '
                                             'training stopped to avoid silently skipping persistent invalid gradients')
            if risks is not None: table.accumulate(risks, c)
            n = len(x); seen += n
            for k, v in {'total': loss, **parts}.items(): sums[k] = sums.get(k, 0.) + float(v.detach()) * n
            if number == 1 or number % 100 == 0:
                print(f'epoch={epoch} batch={number} loss={sums["total"] / seen:.5f} '
                      f'optimizer_updates={optimizer_updates} amp_skips={amp_skipped_updates} '
                      f'loss_scale={update["scale_after"]:g}', flush=True)
            if config.get('max_train_batches') and number >= config['max_train_batches']: break
        if optimizer_updates == 0:
            raise FloatingPointError(f'Epoch {epoch} had no successful optimizer updates; no checkpoint selected')
        table.finish_epoch(); validation = validate(model, val_loader, device, config.get('max_val_batches', 0))
        scheduler.step(); seconds = time.perf_counter() - tic; training_seconds += seconds
        score = validation[config['selection']['metric']]
        if score is None or not np.isfinite(score): raise ValueError('Undefined checkpoint criterion')
        # Only stage3 fused models are eligible for final selection.
        improved = stage == 'stage3' and score > best + config['selection']['min_delta']
        if improved: best = score; stale = 0
        elif stage == 'stage3': stale += 1
        row = {'epoch': epoch, 'stage': stage, 'train': {k: v / seen for k, v in sums.items()},
               'validation': validation, 'lr': [p['lr'] for p in optimizer.param_groups], 'seconds': seconds,
               'optimizer_updates': optimizer_updates, 'amp_skipped_updates': amp_skipped_updates,
               'amp_loss_scale': float(scaler.get_scale())}
        history.append(row)
        payload = {'architecture_version': ARCHITECTURE_VERSION, 'config': config, 'epoch': epoch, 'training_stage': stage,
            'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
            'scaler': scaler.state_dict(), 'competence': table.state_dict(), 'best': best, 'stale': stale,
            'history': history, 'provenance': prov, 'manifest_hashes': info['audit']['partition_hashes'],
            'classes': info['classes'], 'training_seconds': training_seconds,
            'consecutive_amp_overflows': consecutive_amp_overflows}
        if improved: atomic_checkpoint(output / 'checkpoints/best.pt', payload)
        atomic_checkpoint(output / 'checkpoints/last.pt', payload)
        save_json(output / 'history.json', history)
        print(f'epoch={epoch} train_loss={row["train"]["total"]:.5f} val_macro_f1={score:.5f} best={best:.5f} '
              f'optimizer_updates={optimizer_updates} amp_skips={amp_skipped_updates} elapsed_s={seconds:.1f}', flush=True)
    if not (output / 'checkpoints/best.pt').is_file(): raise RuntimeError('No eligible stage3 checkpoint')
    # A completion marker means the selected checkpoint AND verified ONNX exist.
    from .export import export_bundle
    onnx_dir = output / 'onnx'
    if onnx_dir.exists():
        if not (onnx_dir / 'COMPLETED.json').exists():
            raise RuntimeError('Incomplete ONNX export exists; move it aside then resume to retry safely')
    else: export_bundle(output / 'checkpoints/best.pt', onnx_dir)
    save_json(output / 'COMPLETED.json', {'best_validation_score': best, 'selection_metric': config['selection']['metric'],
        'epochs': len(history), 'training_seconds': training_seconds, 'smoke': config.get('smoke', False),
        'onnx_validated': True, 'test_used_for_selection': False})
    return output / 'checkpoints/best.pt'

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--config', default='configs/base.json'); p.add_argument('--dataset', choices=['bdd100k', 'nuimages'], required=True)
    p.add_argument('--variant', choices=VARIANTS, default='revised'); p.add_argument('--seed', type=int, default=42); p.add_argument('--manifest', required=True); p.add_argument('--output', required=True)
    p.add_argument('--device', default='cuda:0'); p.add_argument('--resume', action='store_true'); p.add_argument('--smoke', action='store_true'); p.add_argument('--production-smoke', action='store_true')
    a = p.parse_args()
    if a.production_smoke and not a.smoke: p.error('--production-smoke requires --smoke')
    c = resolved_config(a.config, a.dataset, a.variant, a.seed, a.smoke, a.production_smoke)
    train(c, a.manifest, a.output, a.device, a.resume)
