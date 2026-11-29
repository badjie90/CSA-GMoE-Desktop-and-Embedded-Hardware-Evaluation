#!/usr/bin/env python3
"""Summarize matched scientific metrics without comparing incompatible timing scopes."""
import argparse
import csv
import json
from pathlib import Path


def summarize(root, output):
    rows = []
    seen = set()
    for path in sorted(root.rglob('comparison.json')):
        result = json.loads(path.read_text())
        identity = (result['dataset'], result['variant'], result['seed'], result['checkpoint_sha256'])
        if identity in seen:
            raise ValueError('Duplicate comparison identity: ' + str(identity))
        seen.add(identity)
        for row in result['comparison']:
            desktop, jetson = row['desktop'], row['jetson']
            delta = None if desktop is None or jetson is None else jetson - desktop
            rows.append({'dataset': result['dataset'], 'variant': result['variant'], 'seed': result['seed'],
                'n': result['n'], 'metric': row['metric'], 'desktop': desktop, 'jetson': jetson,
                'absolute_change': delta,
                'percentage_point_change': 100 * delta if delta is not None and row['metric'] in ('macro_f1', 'map', 'macro_ece') else None,
                'relative_change_percent': 100 * delta / desktop if delta is not None and desktop != 0 else None})
    if not rows:
        raise ValueError('No comparison.json files under ' + str(root))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    print(f'Wrote {len(rows)} matched metric rows from {len(seen)} model comparisons to {output}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args(); summarize(args.root, args.output)
