"""Run the exported image model on clean manifest images, including on a Jetson."""
from __future__ import annotations
import argparse
import time
from pathlib import Path
import numpy as np
from .common import read_json, save_json, sha256
from .data import load_manifest, loader
from .evaluate import prediction_metrics


def run(bundle, manifest, output, image_root=None, provider='CPUExecutionProvider', batch_size=1, max_batches=0):
    import onnxruntime as ort
    output = Path(output); bundle = Path(bundle)
    if output.exists(): raise FileExistsError(output)
    meta = read_json(bundle / 'manifest.json'); info, splits = load_manifest(manifest)
    if meta['manifest_hashes'] != info['audit']['partition_hashes']: raise ValueError('Dataset differs from export')
    if provider not in ort.get_available_providers(): raise RuntimeError(f'{provider} unavailable; available: {ort.get_available_providers()}')
    model_file = bundle / meta['components']['model']['file']
    if sha256(model_file) != meta['components']['model']['sha256']: raise ValueError('ONNX hash mismatch')
    rows = [dict(r) for r in splits['test']]
    if image_root:
        marker = '/images/100k/' if info['dataset'] == 'bdd100k' else '/samples/'
        for r in rows:
            if marker not in r['path']: raise ValueError('Cannot remap image path')
            r['path'] = str(Path(image_root) / r['path'].split(marker, 1)[1])
    options = ort.SessionOptions(); options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(model_file), sess_options=options, providers=[provider])
    result = {}; timings = []; preprocessing = []; last = time.perf_counter()
    for i, b in enumerate(loader(rows, False, batch_size, 0, 42)):
        x = b['image'].numpy(); preprocessing.append(time.perf_counter() - last)
        if i == 0:
            for _ in range(5): session.run(None, {'image': x})
        begin = time.perf_counter(); p, r, ep = session.run(None, {'image': x}); timings.append((time.perf_counter() - begin, len(x)))
        for k, v in [('ids', np.asarray(b['id'])), ('labels', b['labels'].numpy()), ('contexts', b['contexts'].numpy()),
                     ('probabilities', p), ('routing', r), ('expert_probabilities', ep)]: result.setdefault(k, []).append(v)
        if max_batches and i + 1 >= max_batches: break
        last = time.perf_counter()
    result = {k: np.concatenate(v) for k, v in result.items()}; output.mkdir(parents=True)
    np.savez_compressed(output / 'predictions.npz', **result)
    save_json(output / 'metrics.json', {'prediction': prediction_metrics(result['labels'], result['probabilities']),
        'runtime': {'requested_provider': provider, 'session_providers': session.get_providers(), 'onnxruntime': ort.__version__,
            'batch_size': batch_size, 'warmup_batches': 5, 'measured_batches': len(timings),
            'latency_ms_per_image': 1000 * sum(t[0] for t in timings) / sum(t[1] for t in timings),
            'image_loading_preprocessing_seconds': sum(preprocessing), 'forward_seconds': sum(t[0] for t in timings),
            'scope': 'ORT session.run includes host/device transfers; preprocessing measured separately; provider fallback may occur per operator'}})
    save_json(output / 'metadata.json', {'smoke': bool(meta['smoke'] or max_batches), 'export': meta, 'dataset': info['dataset'],
        'platform': __import__('platform').platform(), 'predictions_sha256': sha256(output / 'predictions.npz')})
    save_json(output / 'COMPLETED.json', {'n': len(result['labels'])})

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--bundle', required=True); p.add_argument('--manifest', required=True); p.add_argument('--output', required=True)
    p.add_argument('--image-root'); p.add_argument('--provider', default='CPUExecutionProvider'); p.add_argument('--batch-size', type=int, default=1); p.add_argument('--max-batches', type=int, default=0)
    a = p.parse_args(); run(a.bundle, a.manifest, a.output, a.image_root, a.provider, a.batch_size, a.max_batches)
