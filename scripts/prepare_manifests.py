#!/usr/bin/env python3
"""Verify and unpack the published portable manifests without dataset images."""
from __future__ import annotations
import argparse
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def prepare(output):
    index = json.loads((ROOT / 'data/manifests/INDEX.json').read_text())
    pending = []
    for item in index['files']:
        archive = ROOT / item['file']
        packed = archive.read_bytes()
        if hashlib.sha256(packed).hexdigest() != item['sha256']:
            raise ValueError('Compressed manifest hash mismatch: ' + str(archive))
        raw = gzip.decompress(packed)
        if len(raw) != item['uncompressed_bytes'] or hashlib.sha256(raw).hexdigest() != item['uncompressed_sha256']:
            raise ValueError('Uncompressed manifest hash mismatch: ' + str(archive))
        relative = Path(item['destination'])
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Unsafe manifest destination')
        target = output / relative
        if target.exists() and target.read_bytes() != raw:
            raise FileExistsError('Existing manifest differs; preserve it and choose a new output: ' + str(target))
        pending.append((target, raw))
    # Verify every input and existing destination before writing anything.
    for target, raw in pending:
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            with target.open('xb') as stream:
                stream.write(raw)
    print(f'Verified {len(pending)} manifest files in {output}')
    print('Next run scripts/run_portable.py --check-manifest with your local image root.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=ROOT / 'results/v1/manifests')
    prepare(p.parse_args().output)
