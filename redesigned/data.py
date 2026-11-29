"""Versioned, audited membership; historic object slot 2 is a cone in nuImages."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T
from .common import BASELINE, read_json, save_json, sha256, digest, seed_worker

SLOTS = ('weather', 'scene', 'time')
OBJECT_KEYS = ('car_present', 'pedestrian_present', 'traffic_sign_present')
EXPECTED = {'bdd100k': {'train': 62877, 'val': 6986, 'test': 10000},
            'nuimages': {'train': 60552, 'val': 6727, 'test': 16445}}
MEAN = [0.485, 0.456, 0.406]; STD = [0.229, 0.224, 0.225]

def defaults(dataset):
    if dataset == 'bdd100k':
        return BASELINE / 'BDD100k/data/metadata_files/metadata-New'
    if dataset == 'nuimages': return BASELINE / 'Nuimages/metaoutputs/nuimages_metadata'
    raise ValueError(dataset)

def identity(row, dataset):
    # Basename is unique in these datasets; never trust a partition-qualified ID
    # to detect leakage of the same file under a different split name.
    return dataset + '/' + Path(row['image_path']).name

def resolve_path(path, dataset):
    p = Path(path)
    if p.is_file(): return str(p.resolve())
    candidates = []
    if dataset == 'nuimages' and '/samples/' in path:
        candidates = [BASELINE / 'Nuimages/nuimages/samples' / path.split('/samples/', 1)[1]]
    if dataset == 'bdd100k' and '/images/100k/' in path:
        suffix = path.split('/images/100k/', 1)[1]
        candidates = [BASELINE / 'BDD100k/data/bdd100k_kaggle/bdd100k/bdd100k/images/100k' / suffix,
                      Path('/path/to/source/100k') / suffix]
    found = sorted({str(x.resolve()) for x in candidates if x.is_file()})
    if len(found) != 1: raise FileNotFoundError(f'Missing/ambiguous {path}: {found}')
    return found[0]

def validate_rows(rows, sizes):
    ids = [r['id'] for r in rows]
    if len(ids) != len(set(ids)): raise ValueError('Duplicate image identifiers')
    paths = [r['path'] for r in rows]
    if len(paths) != len(set(paths)): raise ValueError('Duplicate resolved image paths')
    for r in rows:
        if len(r['labels']) != 3 or any(x not in (0, 1) for x in r['labels']): raise ValueError('Nonbinary objects')
        if len(r['contexts']) != len(sizes): raise ValueError('Context dimensions')
        if any(x < -1 or x >= n for x, n in zip(r['contexts'], sizes)): raise ValueError('Invalid context IDs')

def audit_splits(splits, sizes, expected=None):
    for rows in splits.values(): validate_rows(rows, sizes)
    counts = {s: len(r) for s, r in splits.items()}
    if expected and counts != expected: raise ValueError(f'Unexpected partition sizes {counts}; expected {expected}')
    overlaps = {}
    for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
        common = {r['id'] for r in splits[a]} & {r['id'] for r in splits[b]}
        paths = {r['path'] for r in splits[a]} & {r['path'] for r in splits[b]}
        overlaps[a + '__' + b] = len(common)
        if common or paths: raise ValueError(f'Partition overlap {a}/{b}')
    return {'counts': counts, 'overlap': overlaps,
            'partition_hashes': {k: digest(v) for k, v in splits.items()},
            'membership_hashes': {k: digest(sorted(r['id'] for r in v)) for k, v in splits.items()},
            'missing_context_counts': {k: (np.array([r['contexts'] for r in v]) < 0).sum(0).tolist() for k, v in splits.items()}}

def illumination(timestamp, location):
    zones = {'boston-seaport': 'America/New_York', 'singapore-onenorth': 'Asia/Singapore',
             'singapore-queenstown': 'Asia/Singapore', 'singapore-hollandvillage': 'Asia/Singapore'}
    if location not in zones or timestamp is None: return None
    t = float(timestamp)
    if not np.isfinite(t) or t <= 0: return None
    t = t / 1e6 if t > 1e14 else t / 1e3 if t > 1e11 else t
    hour = datetime.fromtimestamp(t, timezone.utc).astimezone(ZoneInfo(zones[location])).hour
    return 'day' if 7 <= hour < 18 else 'twilight' if 5 <= hour < 7 or 18 <= hour < 20 else 'night'

def motion(speed):
    if speed is None: return None
    speed = float(speed)
    if not np.isfinite(speed): return None
    # The source field is signed driving-direction speed. Preserve the
    # documented <0.5 rule, including tiny negative stationary noise.
    return 'stopped' if speed < .5 else 'urban' if speed < 8 else 'fast'

def verify_raw(dataset, splits, maps):
    """Verify ALL manifest labels against original annotations (no image decoding)."""
    all_rows = {r['id']: r for rows in splits.values() for r in rows}
    seen = set(); source_hashes = {}; repaired = 0
    def compare(key, labels, contexts):
        nonlocal repaired
        if key not in all_rows: return
        r = all_rows[key]
        if r['labels'] != labels: raise ValueError(f'Object category mismatch: {key}')
        for j, (given, expected) in enumerate(zip(r['contexts'], contexts)):
            if expected == -1 and given != -1:
                # Unknown metadata is unavailable, never silently 'stopped'/UTC.
                r['contexts'][j] = -1; repaired += 1
            elif given != expected: raise ValueError(f'Context conversion mismatch: {key}: {r["contexts"]} vs {contexts}')
        seen.add(key)
    def load(path):
        source_hashes[str(path)] = sha256(path)
        return read_json(path)
    if dataset == 'bdd100k':
        root = Path('/path/to/source/labels')
        aliases = {'car': 0, 'person': 1, 'pedestrian': 1, 'traffic sign': 2, 'traffic_sign': 2, 'traffic-sign': 2}
        for split in ['train', 'val']:
            frames = load(root / f'det_v2_{split}_release.json')
            for f in frames:
                y = [0, 0, 0]
                for label in (f.get('labels') or []):
                    category = str(label.get('category', '')).lower().strip()
                    if category in aliases: y[aliases[category]] = 1
                attrs = f.get('attributes', {})
                c = [maps[j].get(str(attrs.get(k, '')).lower().strip(), -1) for j, k in enumerate(['weather', 'scene', 'timeofday'])]
                compare(dataset + '/' + f['name'], y, c)
            del frames
    else:
        root = BASELINE / 'Nuimages/nuimages/nuimages-metadata'
        for split in ['train', 'val']:
            d = root / ('v1.0-' + split)
            samples = load(d / 'sample.json')
            needed = {s['key_camera_token'] for s in samples}
            sd = {s['token']: s for s in load(d / 'sample_data.json') if s['token'] in needed}
            poses_needed = {s['ego_pose_token'] for s in sd.values()}
            poses = {p['token']: p for p in load(d / 'ego_pose.json') if p['token'] in poses_needed}
            logs = {p['token']: p for p in load(d / 'log.json')}
            cats = {p['token']: p['name'] for p in load(d / 'category.json')}
            objects = {}
            for a in load(d / 'object_ann.json'):
                if a['category_token'] not in cats: raise ValueError('Unknown nuImages category token')
                token = a['sample_data_token']
                if token not in needed: continue
                c = cats[a['category_token']]; y = objects.setdefault(token, [0, 0, 0])
                if c == 'vehicle.car': y[0] = 1
                if c.startswith('human.pedestrian.'): y[1] = 1
                if c == 'movable_object.trafficcone': y[2] = 1
            for sample in samples:
                token = sample['key_camera_token']; frame = sd[token]
                location = logs[sample['log_token']]['location'].strip().lower()
                values = [location, illumination(frame.get('timestamp'), location), motion(poses[frame['ego_pose_token']].get('speed'))]
                c = [maps[j].get(v, -1) for j, v in enumerate(values)]
                compare(dataset + '/' + Path(frame['filename']).name, objects.get(token, [0, 0, 0]), c)
    if seen != set(all_rows): raise ValueError(f'{len(set(all_rows) - seen)} images absent from raw annotations')
    return {'verified_images': len(seen), 'invalid_context_values_masked': repaired, 'raw_sha256': source_hashes}

def prepare(dataset, output):
    output = Path(output)
    if output.exists(): raise FileExistsError(f'Immutable manifest directory already exists: {output}')
    directory = defaults(dataset); bundle = read_json(directory / 'metadata_bundle.json')
    maps = [bundle[k + '_to_id'] for k in SLOTS]
    for m in maps:
        if sorted(m.values()) != list(range(len(m))): raise ValueError('Noncontiguous mapping')
    splits = {}; original_counts = {}; source_hashes = {}
    for split, filename in [('train', 'train'), ('val', 'val'), ('test', 'test_fixed')]:
        path = directory / (filename + '.json'); source_hashes[str(path)] = sha256(path)
        records = read_json(path); rows = []
        for r in records:
            c = []
            for j, slot in enumerate(SLOTS):
                label = r[slot + '_id']; mask = r[slot + '_mask']
                if mask not in (0, 1) or (mask == 1 and not 0 <= label < len(maps[j])) or (mask == 0 and label != -1):
                    raise ValueError(f'Invalid availability mask: {r}')
                c.append(label if mask else -1)
            rows.append({'id': identity(r, dataset), 'path': resolve_path(r['image_path'], dataset),
                         'labels': [r[k] for k in OBJECT_KEYS], 'contexts': c})
        validate_rows(rows, [len(m) for m in maps]); original_counts[split] = len(rows)
        splits[split] = rows
    test_ids = {r['id'] for r in splits['test']}
    historical_overlap = len(test_ids & {r['id'] for r in splits['val']})
    if dataset == 'bdd100k': splits['val'] = [r for r in splits['val'] if r['id'] not in test_ids]
    # All membership checked before expensive raw-annotation verification.
    audit_splits(splits, [len(m) for m in maps], EXPECTED[dataset])
    raw_audit = verify_raw(dataset, splits, maps)
    splits = {s: sorted(rows, key=lambda r: r['id']) for s, rows in splits.items()}
    audit = audit_splits(splits, [len(m) for m in maps], EXPECTED[dataset])
    audit.update({'original_counts': original_counts, 'historical_val_test_overlap': historical_overlap,
                  'source_sha256': source_hashes, 'raw_annotation_audit': raw_audit})
    classes = ['car', 'pedestrian', 'traffic_sign' if dataset == 'bdd100k' else 'traffic_cone']
    info = {'version': 1, 'dataset': dataset, 'classes': classes, 'context_sizes': [len(m) for m in maps],
            'context_names': list(SLOTS) if dataset == 'bdd100k' else ['location', 'illumination', 'motion'],
            'context_maps': maps, 'audit': audit, 'preprocessing': {'short_side': 255, 'crop': 224, 'mean': MEAN, 'std': STD}}
    output.mkdir(parents=True)
    for split, rows in splits.items(): save_json(output / (split + '.json'), rows)
    save_json(output / 'info.json', info)
    print({ 'dataset': dataset, **audit['counts'], 'historical_overlap_removed': historical_overlap}, flush=True)
    return info

def load_manifest(directory):
    directory = Path(directory); info = read_json(directory / 'info.json')
    splits = {s: read_json(directory / (s + '.json')) for s in ('train', 'val', 'test')}
    audit = audit_splits(splits, info['context_sizes'], EXPECTED[info['dataset']])
    if audit['partition_hashes'] != info['audit']['partition_hashes']: raise ValueError('Manifest hash mismatch')
    return info, splits

def transform(train=False, image_size=224):
    resize = 255 if image_size == 224 else int(image_size * 1.14)
    ops = [T.Resize(resize, interpolation=T.InterpolationMode.BILINEAR, antialias=True)]
    ops += [T.RandomResizedCrop(image_size, scale=(.8, 1.), antialias=True), T.RandomHorizontalFlip(),
            T.ColorJitter(.15, .15, .10, .02)] if train else [T.CenterCrop(image_size)]
    return T.Compose(ops + [T.ToTensor(), T.Normalize(MEAN, STD)])

class PresenceDataset(Dataset):
    def __init__(self, rows, train=False, image_size=224):
        self.rows = rows; self.transform = transform(train, image_size)
    def __len__(self): return len(self.rows)
    def __getitem__(self, index):
        r = self.rows[index]
        with Image.open(r['path']) as image: x = self.transform(image.convert('RGB'))
        return {'image': x, 'labels': torch.tensor(r['labels'], dtype=torch.float32),
                'contexts': torch.tensor(r['contexts'], dtype=torch.long), 'id': r['id']}

def loader(rows, train, batch_size, workers, seed, image_size=224):
    return DataLoader(PresenceDataset(rows, train, image_size), batch_size=batch_size, shuffle=train,
                      num_workers=workers, pin_memory=torch.cuda.is_available(), worker_init_fn=seed_worker,
                      generator=torch.Generator().manual_seed(seed), persistent_workers=False)

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--dataset', choices=EXPECTED, required=True); p.add_argument('--output', required=True)
    a = p.parse_args(); prepare(a.dataset, a.output)
