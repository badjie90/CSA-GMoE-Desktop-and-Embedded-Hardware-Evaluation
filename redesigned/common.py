from __future__ import annotations
import hashlib
import json
import os
import platform
import random
import subprocess
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT.parent

def read_json(path):
    return json.loads(Path(path).read_text())

def clean_json(value):
    if isinstance(value, dict): return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [clean_json(v) for v in value]
    if isinstance(value, np.ndarray): return clean_json(value.tolist())
    if isinstance(value, np.generic): return clean_json(value.item())
    if isinstance(value, Path): return str(value)
    if isinstance(value, float) and not np.isfinite(value): return None
    return value

def save_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(clean_json(value), indent=2, sort_keys=True, allow_nan=False) + '\n')
    os.replace(temp, path)

def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''): h.update(block)
    return h.hexdigest()

def digest(value):
    return hashlib.sha256(json.dumps(clean_json(value), sort_keys=True, separators=(',', ':')).encode()).hexdigest()

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)

def seed_worker(_):
    seed = torch.initial_seed() % 2**32
    random.seed(seed); np.random.seed(seed)

def provenance():
    import timm, torchvision, sklearn, onnx, onnxruntime
    result = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True)
    sources = {str(p.relative_to(ROOT)): sha256(p) for folder in ('redesigned', 'configs', 'scripts')
               for p in sorted((ROOT / folder).rglob('*')) if p.is_file() and '__pycache__' not in str(p)}
    return {'git_commit': result.stdout.strip() if result.returncode == 0 else None,
            'source_sha256': sources, 'source_digest': digest(sources),
            'python': platform.python_version(), 'torch': str(torch.__version__),
            'torchvision': torchvision.__version__, 'timm': timm.__version__,
            'sklearn': sklearn.__version__, 'onnx': onnx.__version__, 'onnxruntime': onnxruntime.__version__}

def atomic_checkpoint(path, payload):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp'); torch.save(payload, temp); os.replace(temp, path)
