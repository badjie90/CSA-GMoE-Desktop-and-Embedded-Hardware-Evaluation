"""Regression coverage for FP16 loss-scale calibration and safe optimizer steps."""
from __future__ import annotations
import copy
from pathlib import Path
import numpy as np
import pytest
import torch
from PIL import Image
from redesigned.train import optimizer_step


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable'))])
def test_real_fp16_overflow_recovers_at_lower_scale(device):
    # A finite FP32 loss with a half-precision intermediate reproduces the
    # startup overflow: 65536 * d(x^2)/dx at x=0.5 exceeds FP16 range.
    parameter = torch.nn.Parameter(torch.tensor([.5], device=device))
    optimizer = torch.optim.SGD([parameter], lr=.1)
    scaler = torch.amp.GradScaler(device, init_scale=65536.)
    original = parameter.detach().clone()
    loss = parameter.to(torch.float16).float().square().sum()
    assert torch.isfinite(loss)
    scaler.scale(loss).backward()
    assert torch.isinf(parameter.grad).any()
    result = optimizer_step(optimizer, scaler, 1.)
    assert not result['stepped'] and result['scale_after'] == 32768.
    torch.testing.assert_close(parameter, original, rtol=0, atol=0)
    optimizer.zero_grad(set_to_none=True)
    scaler.scale(parameter.to(torch.float16).float().square().sum()).backward()
    result = optimizer_step(optimizer, scaler, 1.)
    assert result['stepped'] and torch.isfinite(parameter).all()
    assert not torch.equal(parameter, original)


@pytest.mark.parametrize('invalid', [float('inf'), float('nan')])
def test_overflow_preserves_adamw_parameters_and_moments(invalid):
    parameter = torch.nn.Parameter(torch.tensor([1., 2.]))
    optimizer = torch.optim.AdamW([parameter], lr=.1, weight_decay=.1)
    scaler = torch.amp.GradScaler('cpu', init_scale=128.)
    scaler.scale(parameter.square().sum()).backward()
    assert optimizer_step(optimizer, scaler, 1.)['stepped']
    original = parameter.detach().clone(); state = copy.deepcopy(optimizer.state_dict())
    optimizer.zero_grad(set_to_none=True)
    scaler.scale(parameter.square().sum()).backward()
    parameter.grad[0] = invalid
    result = optimizer_step(optimizer, scaler, 1.)
    assert not result['stepped'] and result['gradient_norm'] is None
    assert result['scale_after'] == result['scale_before'] / 2
    torch.testing.assert_close(parameter, original, rtol=0, atol=0)
    assert state['param_groups'] == optimizer.state_dict()['param_groups']
    for key, tensor in state['state'][0].items():
        torch.testing.assert_close(tensor, optimizer.state_dict()['state'][0][key], rtol=0, atol=0)


@pytest.mark.parametrize('invalid', [float('inf'), float('nan')])
def test_unscaled_nonfinite_gradients_still_fail(invalid):
    parameter = torch.nn.Parameter(torch.ones(2))
    optimizer = torch.optim.AdamW([parameter])
    scaler = torch.amp.GradScaler('cpu', enabled=False)
    scaler.scale(parameter.sum()).backward(); parameter.grad[0] = invalid
    with pytest.raises(FloatingPointError, match='without FP16'):
        optimizer_step(optimizer, scaler, 1.)
    assert not optimizer.state
    torch.testing.assert_close(parameter, torch.ones(2))


def test_finite_gradients_with_overflowing_norm_are_not_amp_skips():
    parameter = torch.nn.Parameter(torch.ones(2))
    optimizer = torch.optim.AdamW([parameter])
    scaler = torch.amp.GradScaler('cpu', init_scale=2.)
    scaler.scale(parameter.sum()).backward(); parameter.grad.fill_(1e30)
    assert torch.isfinite(parameter.grad).all()
    with pytest.raises(FloatingPointError, match='despite finite gradients'):
        optimizer_step(optimizer, scaler, 1.)
    assert not optimizer.state and scaler.get_scale() == 2.


@pytest.mark.parametrize('enabled', [False, True])
def test_finite_steps_match_standard_unscale_and_clipping(enabled):
    a = torch.nn.Parameter(torch.tensor([1., 2.])); b = torch.nn.Parameter(a.detach().clone())
    oa = torch.optim.AdamW([a], lr=.1); ob = torch.optim.AdamW([b], lr=.1)
    sa = torch.amp.GradScaler('cpu', init_scale=128., enabled=enabled)
    sb = torch.amp.GradScaler('cpu', init_scale=128., enabled=enabled)
    sa.scale(a.square().sum()).backward(); sb.scale(b.square().sum()).backward()
    assert optimizer_step(oa, sa, 1.)['stepped']
    sb.unscale_(ob); torch.nn.utils.clip_grad_norm_([b], 1., error_if_nonfinite=True)
    sb.step(ob); sb.update()
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)
    assert sa.state_dict() == sb.state_dict()


@pytest.mark.parametrize('guard', ['consecutive', 'no_successful_updates'])
def test_trainer_refuses_persistent_overflow_without_checkpoint(tmp_path, monkeypatch, guard):
    # Tiny synthetic fixture only: exercise trainer guards without training a
    # dataset or changing the user's full queue/configuration.
    import redesigned.train as training
    from redesigned.common import digest
    path = tmp_path / 'fixture.png'; Image.fromarray(np.full((40, 48, 3), 100, dtype=np.uint8)).save(path)
    rows = [{'id': str(i), 'path': str(path), 'labels': [i % 2] * 3, 'contexts': [0, 1, 2]} for i in range(4)]
    splits = {key: rows for key in ('train', 'val', 'test')}
    info = {'dataset': 'bdd100k', 'context_sizes': [3, 3, 3], 'classes': ['car', 'pedestrian', 'traffic_sign'],
            'audit': {'partition_hashes': {key: digest(value) for key, value in splits.items()}}}
    monkeypatch.setattr(training, 'load_manifest', lambda _: (info, splits))
    monkeypatch.setattr(training, 'optimizer_step', lambda *args: {'stepped': False, 'gradient_norm': None, 'scale_before': 8., 'scale_after': 4.})
    if guard == 'consecutive': monkeypatch.setattr(training, 'MAX_CONSECUTIVE_AMP_OVERFLOWS', 2)
    cfg = training.resolved_config(Path(__file__).parents[1] / 'configs/base.json', 'bdd100k', 'shared', 42, True)
    cfg['image_size'] = 32
    expected = 'consecutive AMP overflows' if guard == 'consecutive' else 'no successful optimizer updates'
    with pytest.raises(FloatingPointError, match=expected): training.train(cfg, 'fixture', tmp_path / 'run', 'cpu')
    assert not (tmp_path / 'run/checkpoints').exists()


def test_queue_restarts_precheckpoint_failure_and_preserves_artifacts(tmp_path, monkeypatch):
    import redesigned.jobs as jobs
    from redesigned.common import read_json, save_json
    run = tmp_path / 'runs/shared/seed42'; run.mkdir(parents=True)
    save_json(run / 'config.json', {'failed_attempt': True})
    job = {'dataset': 'bdd100k', 'variant': 'shared', 'seed': 42,
           'config': str(Path(__file__).parents[1] / 'configs/base.json'),
           'manifest': 'unused_fixture', 'output': str(run)}
    queue = tmp_path / 'primary.json'; save_json(queue, {'jobs': [job]})
    monkeypatch.setattr(jobs, 'ROOT', tmp_path)
    monkeypatch.setattr(jobs, 'complete', lambda _: (run / 'evaluation/done.json').exists())
    def train_fixture(config, manifest, output, device, resume):
        assert not resume and not output.exists()
        assert not config['smoke'] and config['batch_size'] == 32 and config['epochs'] == 100
        output.mkdir(parents=True)
    def evaluate_fixture(checkpoint, manifest, output, device, batch_size, workers):
        save_json(output / 'done.json', {'done': True})
    monkeypatch.setattr(jobs, 'train', train_fixture)
    monkeypatch.setattr(jobs, 'evaluate_checkpoint', evaluate_fixture)
    jobs.worker(queue, 0, 1, 'cuda:0')
    archived = list((tmp_path / 'results/failed_artifacts').glob('*/config.json'))
    assert len(archived) == 1 and read_json(archived[0]) == {'failed_attempt': True}
    assert (run / 'JOB_COMPLETED.json').is_file()
