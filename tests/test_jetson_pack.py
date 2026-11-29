from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from redesigned.common import save_json, sha256
from redesigned import jetson_pack as jp


def complete_hardware(directory, n=4, scope='full_test'):
    save_json(directory / 'COMPLETED.json', {'n': n, 'scope': scope,
        'metadata_sha256': sha256(directory / 'metadata.json'),
        'predictions_sha256': sha256(directory / 'predictions.npz'),
        'benchmark_sha256': sha256(directory / 'benchmark.json')})


def test_selection_is_order_independent_and_does_not_use_labels():
    rows = [{'id': f'image-{i}', 'labels': [i % 2]} for i in range(20)]
    chosen = [r['id'] for r in jp.select_rows(rows, 8, 2026)]
    changed = [{**row, 'labels': [123]} for row in reversed(rows)]
    assert chosen == [r['id'] for r in jp.select_rows(changed, 8, 2026)]
    assert len(set(chosen)) == 8
    assert len(jp.select_rows(rows, 0, 2026)) == 20
    with pytest.raises(ValueError): jp.select_rows(rows, 21)
    with pytest.raises(ValueError): jp.select_rows([rows[0], rows[0]], 0)


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    colors = [(0, 128, 255), (255, 0, 128), (128, 255, 0), (64, 64, 64)]
    ys = [[0, 1, 0], [1, 0, 1], [0, 0, 1], [1, 1, 0]]
    rows = []
    for i, (color, y) in enumerate(zip(colors, ys)):
        path = tmp_path / f'image-{i}.png'
        Image.new('RGB', (300 + i, 250), color).save(path)
        rows.append({'id': f'bdd100k/image-{i}.png', 'path': str(path), 'labels': y, 'contexts': [i % 2]})
    info = {'dataset': 'bdd100k', 'classes': ['car', 'pedestrian', 'traffic_sign'],
            'audit': {'partition_hashes': {'train': 'train-hash', 'val': 'val-hash', 'test': 'test-hash'}},
            'preprocessing': {'short_side': 255, 'crop': 224, 'mean': [.485, .456, .406], 'std': [.229, .224, .225]},
            'context_names': ['weather'], 'context_maps': [{'clear': 0, 'rain': 1}]}
    monkeypatch.setattr(jp, 'load_manifest', lambda _: (info, {'test': rows}))
    pack = tmp_path / 'pack'
    jp.prepare('ignored-by-fixture', pack, samples=0)
    return pack, rows, colors, info


def test_prepare_uses_original_rgb_normalization(prepared):
    pack, rows, colors, info = prepared
    meta, arrays = jp._load_pack(pack)
    images = np.load(pack / 'images.npy', mmap_mode='r')
    colors_by_id = {row['id']: np.asarray(color, np.float32) / 255 for row, color in zip(rows, colors)}
    for index, name in enumerate(arrays['ids']):
        expected = (colors_by_id[name] - np.asarray(info['preprocessing']['mean'])) / np.asarray(info['preprocessing']['std'])
        np.testing.assert_allclose(images[index, :, 0, 0], expected, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(images[index], np.broadcast_to(images[index, :, 0, 0, None, None], (3, 224, 224)))
    assert images.shape == (4, 3, 224, 224)
    assert meta['scope'] == 'full_test'
    assert meta['positive_counts'] == [2, 2, 2]


@pytest.fixture
def comparison_fixture(tmp_path, prepared):
    pack, rows, colors, info = prepared
    pack_meta, arrays = jp._load_pack(pack)
    n = len(arrays['ids'])
    probabilities = np.where(arrays['labels'], .8, .2).astype(np.float32)
    routing = np.array([[.5, .5, 0], [.5, 0, .5], [0, .5, .5], [1, 0, 0]], dtype=np.float32)
    expert_probabilities = np.tile(probabilities[:, None], (1, 3, 1))
    payload = {**arrays, 'probabilities': probabilities, 'routing': routing,
               'expert_probabilities': expert_probabilities}
    reference = tmp_path / 'run' / 'evaluation'
    reference.mkdir(parents=True)
    export_path = reference.parent / 'onnx'
    export_path.mkdir()
    np.savez_compressed(reference / 'predictions.npz', **payload)
    identity = {'dataset': 'bdd100k', 'variant': 'revised', 'seed': 42, 'checkpoint_sha256': 'checkpoint-42'}
    ref = {**identity, 'manifest_hashes': info['audit']['partition_hashes'], 'classes': info['classes'],
           'preprocessing': info['preprocessing'], 'context_names': info['context_names'],
           'context_maps': info['context_maps'], 'smoke': False, 'split': 'test',
           'predictions_sha256': sha256(reference / 'predictions.npz')}
    save_json(reference / 'metadata.json', ref)
    save_json(reference / 'COMPLETED.json', {'n': n, 'smoke': False})
    save_json(export_path / 'manifest.json', {**identity, 'manifest_hashes': ref['manifest_hashes'],
              'classes': info['classes'], 'components': {'model': {'sha256': 'model-42'}}})
    hardware = tmp_path / 'jetson'
    hardware.mkdir()
    np.savez_compressed(hardware / 'predictions.npz', **{k: v[::-1] for k, v in payload.items()})
    save_json(hardware / 'metadata.json', {**identity, 'model_sha256': 'model-42',
              'pack_manifest_sha256': sha256(pack / 'pack.json'),
              'predictions_sha256': sha256(hardware / 'predictions.npz'),
              'requested_provider': 'CPUExecutionProvider', 'session_providers': ['CPUExecutionProvider'],
              'cpu_integration_check': True,
              'fixture_parity': {'passed': True, 'rtol': 2e-4, 'atol': 2e-5}})
    save_json(hardware / 'benchmark.json', {'skipped': True})
    complete_hardware(hardware)
    return reference, hardware, pack, tmp_path / 'comparison'


def test_compare_aligns_ids_and_uses_per_image_entropy(comparison_fixture):
    result = jp.compare(*comparison_fixture)
    assert result['n'] == 4
    assert result['numerical_agreement']['label_agreement'] == 1
    assert result['desktop']['prediction']['macro_f1'] == 1
    assert result['desktop']['prediction']['map'] == 1
    assert result['jetson']['routing']['normalized_entropy'] == pytest.approx(.75 * np.log(2) / np.log(3))
    assert all(row['jetson_minus_desktop'] == 0 for row in result['comparison'])
    assert result['numerical_agreement']['routing']['max_absolute_error'] == 0
    assert result['output_validity']['completed_hardware_artifacts_verified']
    assert not result['output_validity']['numerical_equivalence_claimed']
    assert result['fixture_parity']['passed'] is True


def test_compare_refuses_partial_hardware_output(comparison_fixture):
    reference, hardware, pack, output = comparison_fixture
    (hardware / 'COMPLETED.json').unlink()
    with pytest.raises(ValueError, match='completed run'):
        jp.compare(reference, hardware, pack, output)
    assert not output.exists()


@pytest.mark.parametrize('filename', ['metadata.json', 'predictions.npz', 'benchmark.json'])
def test_compare_refuses_tampered_completed_hardware_artifacts(comparison_fixture, filename):
    reference, hardware, pack, output = comparison_fixture
    with (hardware / filename).open('ab') as stream:
        stream.write(b'\n')
    with pytest.raises(ValueError, match='Hardware completion hash mismatch'):
        jp.compare(reference, hardware, pack, output)
    assert not output.exists()


def test_compare_preserves_failed_fixture_parity_for_review(comparison_fixture):
    reference, hardware, pack, output = comparison_fixture
    meta = json.loads((hardware / 'metadata.json').read_text())
    meta['fixture_parity']['passed'] = False
    save_json(hardware / 'metadata.json', meta)
    complete_hardware(hardware)
    result = jp.compare(reference, hardware, pack, output)
    assert result['fixture_parity']['passed'] is False
    assert result['output_validity']['fixture_parity_passed'] is False
    assert result['output_validity']['numerical_equivalence_claimed'] is False


def test_compare_rejects_wrong_model(comparison_fixture):
    reference, hardware, pack, output = comparison_fixture
    meta = json.loads((hardware / 'metadata.json').read_text())
    meta['model_sha256'] = 'different-model'
    save_json(hardware / 'metadata.json', meta)
    complete_hardware(hardware)
    with pytest.raises(ValueError, match='model hash'):
        jp.compare(reference, hardware, pack, output)
    assert not output.exists()


@pytest.mark.parametrize('failure', ['duplicate_ids', 'missing_ids', 'labels', 'contexts'])
def test_compare_rejects_unpaired_arrays(comparison_fixture, failure):
    reference, hardware, pack, output = comparison_fixture
    with np.load(hardware / 'predictions.npz', allow_pickle=False) as source:
        values = {key: source[key] for key in source.files}
    if failure == 'duplicate_ids': values['ids'][0] = values['ids'][1]
    if failure == 'missing_ids': values['ids'][0] = 'unknown-image'
    if failure == 'labels': values['labels'][0, 0] = 1 - values['labels'][0, 0]
    if failure == 'contexts': values['contexts'][0, 0] = -1
    np.savez_compressed(hardware / 'predictions.npz', **values)
    meta = json.loads((hardware / 'metadata.json').read_text())
    meta['predictions_sha256'] = sha256(hardware / 'predictions.npz')
    save_json(hardware / 'metadata.json', meta)
    complete_hardware(hardware)
    with pytest.raises(ValueError): jp.compare(reference, hardware, pack, output)
    assert not output.exists()


def test_compare_rejects_modified_pack(comparison_fixture):
    reference, hardware, pack, output = comparison_fixture
    images = np.load(pack / 'images.npy', mmap_mode='r+')
    images[0, 0, 0, 0] += 1
    images.flush()
    with pytest.raises(ValueError, match='Pack hash mismatch'):
        jp.compare(reference, hardware, pack, output)


def test_prepare_refuses_overwrite(prepared):
    pack = prepared[0]
    with pytest.raises(FileExistsError): jp.prepare('ignored', pack, samples=2)
