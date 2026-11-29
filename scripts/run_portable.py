#!/usr/bin/env python3
"""Run an unchanged experiment module with verified portable manifest paths."""
from __future__ import annotations
import argparse
import copy
import json
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def portable_loader(directory, image_root):
    from redesigned.common import digest
    from redesigned.data import EXPECTED, audit_splits
    directory = Path(directory)
    info = json.loads((directory / 'info.json').read_text())
    bridge = info.get('portable_manifest')
    if not bridge or bridge.get('version') != 1:
        raise ValueError('This entry point requires a released portable manifest')
    splits = {name: json.loads((directory / (name + '.json')).read_text())
              for name in ('train', 'val', 'test')}
    audited = audit_splits(splits, info['context_sizes'], EXPECTED[info['dataset']])
    if audited['partition_hashes'] != bridge['portable_partition_hashes']:
        raise ValueError('Portable manifest contents have changed')
    if audited['membership_hashes'] != info['audit']['membership_hashes']:
        raise ValueError('Released image membership has changed')
    if info['audit']['partition_hashes'] != bridge['source_partition_hashes']:
        raise ValueError('Original checkpoint identity bridge has changed')
    semantic = {name: digest([{k: r[k] for k in ('id', 'labels', 'contexts')}
                             for r in rows]) for name, rows in splits.items()}
    if semantic != bridge['semantic_hashes']:
        raise ValueError('Released labels, contexts or image order have changed')
    if isinstance(image_root, dict):
        image_root = image_root.get(info['dataset']) or image_root.get('default')
    if not image_root:
        raise ValueError('Supply a local image root for ' + info['dataset'])
    image_root = Path(image_root).expanduser().resolve()
    for rows in splits.values():
        for row in rows:
            relative = Path(row['path'])
            if relative.is_absolute() or '..' in relative.parts:
                raise ValueError('Image path must stay inside the selected dataset root')
            row['path'] = str(image_root / relative)
    # The canonical source hashes identify the original checkpoints. The actual
    # portable-file hashes were checked separately before remapping any paths.
    # Both identities are retained in info for transparent provenance.
    return copy.deepcopy(info), splits


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--image-root')
    p.add_argument('--bdd100k-root')
    p.add_argument('--nuimages-root')
    p.add_argument('--module', choices=['redesigned.train', 'redesigned.evaluate',
        'redesigned.jetson_pack', 'redesigned.hardware', 'redesigned.jobs'])
    p.add_argument('--check-manifest')
    p.add_argument('arguments', nargs=argparse.REMAINDER)
    args = p.parse_args()
    roots = {'default': args.image_root, 'bdd100k': args.bdd100k_root, 'nuimages': args.nuimages_root}
    if not any(roots.values()):
        p.error('Supply --image-root or dataset-specific image roots')
    if args.check_manifest:
        info, splits = portable_loader(args.check_manifest, roots)
        print(json.dumps({'dataset': info['dataset'],
            'counts': {k: len(v) for k, v in splits.items()},
            'portable_content_and_original_identity_verified': True,
            'image_files_checked': False}, indent=2))
        return
    if not args.module:
        p.error('--module or --check-manifest is required')
    import redesigned.data as data
    data.load_manifest = lambda directory: portable_loader(directory, roots)
    forwarded = args.arguments[1:] if args.arguments[:1] == ['--'] else args.arguments
    sys.argv = [args.module] + forwarded
    runpy.run_module(args.module, run_name='__main__')


if __name__ == '__main__':
    main()
