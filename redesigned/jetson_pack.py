"""Prepare exact inference tensors and compare paired desktop/Jetson outputs.

Run this module on the existing experiment server. The resulting pack is plain
NumPy/JSON and does not require PyTorch or torchvision on the Jetson.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

from .common import digest, read_json, save_json, sha256
from .data import PresenceDataset, load_manifest
from .evaluate import summarize


def select_rows(rows, samples=1000, selection_seed=2026):
    """A reproducible selection independent of labels, model scores and row order."""
    if samples < 0 or samples > len(rows):
        raise ValueError(f'samples must be 0 (all) or at most {len(rows)}')
    ids = [r['id'] for r in rows]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError('Test IDs must be nonempty and unique')
    ordered = sorted(rows, key=lambda r: (hashlib.sha256(
        f'{selection_seed}:{r["id"]}'.encode('utf-8')).hexdigest(), r['id']))
    return [dict(r) for r in ordered[:samples or len(ordered)]]


def prepare(manifest, output, samples=1000, selection_seed=2026, image_root=None):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    info, splits = load_manifest(manifest)
    rows = select_rows(splits['test'], samples, selection_seed)
    if image_root:
        marker = '/images/100k/' if info['dataset'] == 'bdd100k' else '/samples/'
        for row in rows:
            if marker not in row['path']:
                raise ValueError(f'Cannot remap image path: {row["path"]}')
            row['path'] = str(Path(image_root) / row['path'].split(marker, 1)[1])
    output.mkdir(parents=True)
    images = np.lib.format.open_memmap(output / 'images.npy', mode='w+',
        dtype=np.float32, shape=(len(rows), 3, 224, 224))
    dataset = PresenceDataset(rows, train=False, image_size=224)
    for index in range(len(dataset)):
        image = dataset[index]['image'].numpy()
        if image.shape != (3, 224, 224) or not np.isfinite(image).all():
            raise ValueError(f'Invalid preprocessed image: {rows[index]["id"]}')
        images[index] = image
    images.flush()
    del images
    labels = np.asarray([row['labels'] for row in rows], dtype=np.float32)
    contexts = np.asarray([row['contexts'] for row in rows], dtype=np.int64)
    np.savez_compressed(output / 'metadata.npz', ids=np.asarray([r['id'] for r in rows]),
        labels=labels, contexts=contexts)
    positive = labels.sum(0).astype(int)
    meta = {'version': 1, 'dataset': info['dataset'], 'classes': info['classes'],
        'manifest_hashes': info['audit']['partition_hashes'],
        'preprocessing': info['preprocessing'], 'context_names': info['context_names'],
        'context_maps': info['context_maps'], 'n': len(rows), 'full_test_n': len(splits['test']),
        'scope': 'full_test' if len(rows) == len(splits['test']) else 'paired_subset',
        'selection': {'samples_requested': samples, 'selection_seed': selection_seed,
            'method': 'First N IDs sorted by SHA256(UTF8(f"{selection_seed}:{id}")); 0 means all'},
        'positive_counts': positive.tolist(), 'negative_counts': (len(rows) - positive).tolist(),
        'all_classes_have_positive_and_negative': bool(((positive > 0) & (positive < len(rows))).all()),
        'files': {name: {'sha256': sha256(output / name)} for name in ('images.npy', 'metadata.npz')},
        'interpretation': 'Fixed paired deployment evaluation. A subset is not the full test set. '
                          'The selection does not use labels or model performance.'}
    save_json(output / 'pack.json', meta)
    print(f'Prepared {meta["scope"]}: {len(rows)}/{len(splits["test"])} images at {output}', flush=True)
    print(f'Class positive counts: {positive.tolist()}; negative counts: {(len(rows) - positive).tolist()}', flush=True)
    return meta


def _unique_ids(array, name):
    ids = np.asarray(array)
    if ids.ndim != 1 or ids.dtype.kind not in ('U', 'S'):
        raise ValueError(f'{name} IDs must be a one-dimensional string array')
    ids = ids.astype(str)
    if len(ids) == 0 or len(set(ids.tolist())) != len(ids):
        raise ValueError(f'{name} IDs must be nonempty and unique')
    return ids


def _load_pack(pack):
    pack = Path(pack)
    meta = read_json(pack / 'pack.json')
    if meta.get('version') != 1 or meta.get('scope') not in ('paired_subset', 'full_test'):
        raise ValueError('Unsupported pack version or evaluation scope')
    for name in ('images.npy', 'metadata.npz'):
        if sha256(pack / name) != meta['files'][name]['sha256']:
            raise ValueError(f'Pack hash mismatch: {name}')
    with np.load(pack / 'metadata.npz', allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in ('ids', 'labels', 'contexts')}
    arrays['ids'] = _unique_ids(arrays['ids'], 'Pack')
    n = len(arrays['ids'])
    if n != meta['n'] or n > meta['full_test_n']:
        raise ValueError('Pack image count mismatch')
    if (meta['scope'] == 'full_test') != (n == meta['full_test_n']):
        raise ValueError('Pack scope/count mismatch')
    if arrays['labels'].shape != (n, len(meta['classes'])) or not np.isin(arrays['labels'], [0, 1]).all():
        raise ValueError('Pack labels invalid')
    if arrays['contexts'].shape != (n, len(meta['context_names'])):
        raise ValueError('Pack context dimensions invalid')
    image = np.load(pack / 'images.npy', mmap_mode='r', allow_pickle=False)
    if image.shape != (n, 3, 224, 224) or image.dtype != np.float32:
        raise ValueError('Pack must contain FP32 NCHW 224x224 inputs')
    return meta, arrays


def _align_predictions(path, wanted_ids, expected_labels, expected_contexts, require_exact, name):
    with np.load(path, allow_pickle=False) as archive:
        ids = _unique_ids(archive['ids'], name)
        lookup = {value: index for index, value in enumerate(ids.tolist())}
        if not set(wanted_ids.tolist()).issubset(lookup):
            raise ValueError(f'{name} is missing selected IDs')
        if require_exact and set(ids.tolist()) != set(wanted_ids.tolist()):
            raise ValueError(f'{name} IDs differ from the selected pack')
        indices = np.asarray([lookup[value] for value in wanted_ids.tolist()])
        result = {'ids': wanted_ids, 'labels': expected_labels, 'contexts': expected_contexts}
        for key in ('probabilities', 'routing', 'expert_probabilities'):
            raw = archive[key]
            if raw.shape[0] != len(ids):
                raise ValueError(f'{name} {key} does not match its ID count')
            result[key] = raw[indices]
        for key, expected in [('labels', expected_labels), ('contexts', expected_contexts)]:
            if key not in archive:
                if name == 'Desktop':
                    raise ValueError(f'Desktop {key} missing')
                continue
            raw = archive[key]
            if raw.shape[0] != len(ids) or not np.array_equal(raw[indices], expected):
                raise ValueError(f'{name} {key} differ from the selected pack')
    n, classes = expected_labels.shape
    p, r, ep = (result[k] for k in ('probabilities', 'routing', 'expert_probabilities'))
    if p.shape != (n, classes) or r.ndim != 2 or r.shape[0] != n or r.shape[1] < 1:
        raise ValueError(f'{name} prediction/routing shapes invalid')
    if ep.shape != (n, r.shape[1], classes):
        raise ValueError(f'{name} expert output shape invalid')
    return result


def _metric_values(summary, classes):
    values = {key: summary['prediction'][key] for key in ('macro_f1', 'map', 'macro_ece')}
    values.update(normalized_routing_entropy=summary['routing']['normalized_entropy'],
                  routing_competence_gain=summary['routing']['competence_gain'])
    values.update({f'mean_routing_weight_expert_{i}': value
                   for i, value in enumerate(summary['routing']['mean_weight'])})
    values.update({f'f1_{name}': value
                   for name, value in zip(classes, summary['prediction']['per_class_f1'])})
    return values


def compare(reference, hardware, pack, output):
    reference, hardware, pack, output = map(Path, (reference, hardware, pack, output))
    if output.exists():
        raise FileExistsError(output)
    pack_meta, labels = _load_pack(pack)
    ref = read_json(reference / 'metadata.json')
    if not (hardware / 'COMPLETED.json').is_file() or (hardware / 'FAILED.json').exists():
        raise ValueError('Hardware output must be a completed run without FAILED.json')
    hardware_completion = read_json(hardware / 'COMPLETED.json')
    for name, key in [('metadata.json', 'metadata_sha256'), ('predictions.npz', 'predictions_sha256'),
                      ('benchmark.json', 'benchmark_sha256')]:
        if not (hardware / name).is_file() or key not in hardware_completion:
            raise ValueError(f'Incomplete hardware artifacts: {name} or its completion hash is missing')
        if sha256(hardware / name) != hardware_completion[key]:
            raise ValueError(f'Hardware completion hash mismatch: {name}')
    if hardware_completion.get('n') != pack_meta['n'] or hardware_completion.get('scope') != pack_meta['scope']:
        raise ValueError('Hardware completion image count or scope differs from the input pack')
    hw = read_json(hardware / 'metadata.json')
    export_path = reference.parent / 'onnx' / 'manifest.json'
    export = read_json(export_path)
    if not (reference / 'COMPLETED.json').exists() or ref.get('smoke') or ref.get('split') != 'test':
        raise ValueError('Reference must be a completed full test evaluation')
    for directory, meta, name in [(reference, ref, 'Desktop'), (hardware, hw, 'Jetson')]:
        if sha256(directory / 'predictions.npz') != meta['predictions_sha256']:
            raise ValueError(f'{name} predictions hash mismatch')
    for key in ('dataset', 'variant', 'seed', 'checkpoint_sha256'):
        if ref[key] != export[key] or hw[key] != ref[key]:
            raise ValueError(f'Paired checkpoint identity mismatch: {key}')
    if hw['model_sha256'] != export['components']['model']['sha256']:
        raise ValueError('Jetson ONNX model hash differs from the reference export')
    if hw['pack_manifest_sha256'] != sha256(pack / 'pack.json'):
        raise ValueError('Jetson input pack manifest hash differs')
    if pack_meta['dataset'] != ref['dataset'] or pack_meta['manifest_hashes'] != ref['manifest_hashes']:
        raise ValueError('Pack dataset/manifest differs from the desktop reference')
    if export['manifest_hashes'] != ref['manifest_hashes']:
        raise ValueError('Export manifest differs from the desktop reference')
    if pack_meta['classes'] != ref['classes'] or export['classes'] != ref['classes']:
        raise ValueError('Class order mismatch')
    if 'classes' in hw and hw['classes'] != ref['classes']:
        raise ValueError('Jetson class order mismatch')
    if pack_meta['preprocessing'] != ref['preprocessing']:
        raise ValueError('Pack preprocessing differs from the desktop reference')
    for key in ('context_names', 'context_maps'):
        if pack_meta[key] != ref[key]:
            raise ValueError(f'Pack {key} differs from the desktop reference')
    desktop = _align_predictions(reference / 'predictions.npz', labels['ids'], labels['labels'],
                                  labels['contexts'], pack_meta['scope'] == 'full_test', 'Desktop')
    board = _align_predictions(hardware / 'predictions.npz', labels['ids'], labels['labels'],
                                labels['contexts'], True, 'Jetson')
    if desktop['routing'].shape != board['routing'].shape:
        raise ValueError('Different number of experts across platforms')
    desktop_summary = summarize(desktop, pack_meta)
    board_summary = summarize(board, pack_meta)
    desktop_values = _metric_values(desktop_summary, ref['classes'])
    board_values = _metric_values(board_summary, ref['classes'])
    rows = [{'metric': key, 'desktop': value, 'jetson': board_values[key],
             'jetson_minus_desktop': board_values[key] - value
             if value is not None and board_values[key] is not None else None}
            for key, value in desktop_values.items()]
    differences = {}
    for key in ('probabilities', 'routing', 'expert_probabilities'):
        difference = np.abs(board[key].astype(np.float64) - desktop[key].astype(np.float64))
        differences[key] = {'max_absolute_error': float(difference.max()),
                            'mean_absolute_error': float(difference.mean())}
    differences['label_agreement'] = float(np.mean((board['probabilities'] >= .5) == (desktop['probabilities'] >= .5)))
    result = {'dataset': ref['dataset'], 'variant': ref['variant'], 'seed': ref['seed'],
        'checkpoint_sha256': ref['checkpoint_sha256'], 'model_sha256': hw['model_sha256'],
        'pack_manifest_sha256': hw['pack_manifest_sha256'], 'ids_sha256': digest(labels['ids'].tolist()),
        'scope': pack_meta['scope'], 'n': pack_meta['n'], 'full_test_n': pack_meta['full_test_n'],
        'classes': ref['classes'], 'selection': pack_meta['selection'],
        'positive_counts': labels['labels'].sum(0).astype(int).tolist(),
        'negative_counts': (pack_meta['n'] - labels['labels'].sum(0)).astype(int).tolist(),
        'all_classes_have_positive_and_negative': bool(((labels['labels'].sum(0) > 0)
            & (labels['labels'].sum(0) < pack_meta['n'])).all()),
        'requested_provider': hw.get('requested_provider'), 'session_providers': hw.get('session_providers'),
        'precision_policy': hw.get('precision_policy'), 'provider_options': hw.get('provider_options'),
        'cpu_integration_check': hw.get('cpu_integration_check', False),
        'profile_audit': hw.get('profile_audit'),
        'fixture_parity': hw.get('fixture_parity'),
        'output_validity': {'completed_hardware_artifacts_verified': True,
            'matched_checkpoint_and_input_identity': True,
            'prediction_and_routing_validation_passed': True,
            'fixture_parity_available': hw.get('fixture_parity') is not None,
            'fixture_parity_passed': (hw.get('fixture_parity') or {}).get('passed'),
            'numerical_equivalence_claimed': False,
            'interpretation': 'Integrity, identity and probability checks permit this paired comparison. '
                'They do not establish numerical equivalence; inspect fixture parity and real-image differences.'},
        'desktop': desktop_summary, 'jetson': board_summary, 'comparison': rows,
        'numerical_agreement': differences,
        'interpretation': 'Paired comparison of one frozen checkpoint on identical image IDs. '
            'Desktop metrics are recomputed on these IDs, not copied from a full-test or five-seed mean. '
            'mAP is image-level multilabel average precision, not detection mAP. '
            'Routing entropy is the mean of per-image normalized entropies; balance alone is not specialization. '
            'Numerical differences include backend/precision and any original desktop inference differences.'}
    output.mkdir(parents=True)
    save_json(output / 'comparison.json', result)
    with (output / 'comparison.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['metric', 'desktop', 'jetson', 'jetson_minus_desktop'])
        writer.writeheader(); writer.writerows(rows)
    print(f'Paired comparison saved: {output} ({pack_meta["n"]} images, {pack_meta["scope"]}, seed {ref["seed"]})', flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prep = commands.add_parser('prepare', help='Prepare exact test tensors on the experiment server')
    prep.add_argument('--manifest', required=True); prep.add_argument('--output', required=True)
    prep.add_argument('--samples', type=int, default=1000, help='0 means the complete test set')
    prep.add_argument('--selection-seed', type=int, default=2026); prep.add_argument('--image-root')
    comp = commands.add_parser('compare', help='Compare saved Jetson outputs with matching desktop IDs')
    comp.add_argument('--reference', required=True); comp.add_argument('--hardware', required=True)
    comp.add_argument('--pack', required=True); comp.add_argument('--output', required=True)
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.manifest, args.output, args.samples, args.selection_seed, args.image_root)
    else:
        compare(args.reference, args.hardware, args.pack, args.output)


if __name__ == '__main__':
    main()
