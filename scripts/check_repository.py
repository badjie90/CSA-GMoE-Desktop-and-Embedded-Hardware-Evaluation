#!/usr/bin/env python3
"""Check source candidates for large files, model payloads and common secrets."""
from __future__ import annotations
import argparse
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXCLUDED_DIRS = {'.git', '.venv', 'venv', '__pycache__', '.pytest_cache', '.mypy_cache', '.ruff_cache',
                 'results', 'artifacts', 'models', 'packs', 'datasets', 'checkpoints', 'logs', 'environment', 'Manuscript'}
PAYLOAD_SUFFIXES = {'.pt', '.pth', '.onnx', '.engine', '.plan', '.npy', '.npz', '.zip', '.tar', '.tgz',
                    '.safetensors', '.jpg', '.jpeg', '.png', '.mp4', '.pem', '.key'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--staged', action='store_true', help='Inspect the actual Git index instead of source candidates')
    p.add_argument('--max-file-mib', type=float, default=5, help='Project upload budget, not a GitHub platform limit')
    args = p.parse_args()
    if args.staged:
        raw = subprocess.check_output(['git', 'ls-files', '-z', '--cached'], cwd=ROOT)
        files = [Path(x.decode()) for x in raw.split(b'\0') if x]
    else:
        files = [x.relative_to(ROOT) for x in ROOT.rglob('*') if x.is_file()
                 and not set(x.relative_to(ROOT).parts[:-1]).intersection(EXCLUDED_DIRS)]
    problems, sizes = [], []
    for relative in sorted(files):
        path = ROOT / relative
        if args.staged:
            raw = subprocess.check_output(['git', 'show', ':' + relative.as_posix()], cwd=ROOT)
        else:
            if path.is_symlink():
                problems.append(f'Symlink requires manual review: {relative}'); continue
            raw = path.read_bytes()
        sizes.append((len(raw), str(relative)))
        allowed_manifest = relative.as_posix().startswith('data/manifests/') and relative.name.endswith('.json.gz')
        if relative.suffix in PAYLOAD_SUFFIXES or (relative.name.endswith('.gz') and not allowed_manifest):
            problems.append(f'Binary artifact should be stored outside Git: {relative}')
        if set(relative.parts[:-1]).intersection(EXCLUDED_DIRS):
            problems.append(f'Generated/private directory staged: {relative}')
        if len(raw) > args.max_file_mib * 1024 ** 2:
            problems.append(f'File exceeds project upload budget: {relative}')
        if relative.name.startswith('.env') and relative.name != '.env.example':
            problems.append(f'Environment secrets file: {relative}')
        if not allowed_manifest:
            text = raw.decode('utf-8', errors='ignore')
            patterns = [r'-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----',
                        r'gh[pousr]_[A-Za-z0-9]{30,}', r'github_pat_[A-Za-z0-9_]{50,}',
                        r'AKIA[0-9A-Z]{16}']
            if any(re.search(pattern, text) for pattern in patterns):
                problems.append(f'Possible credential in {relative}')
    summary = {'files_checked': len(sizes), 'total_bytes': sum(s for s, _ in sizes),
               'largest_files': [{'bytes': s, 'file': n} for s, n in sorted(sizes, reverse=True)[:5]],
               'problems': problems, 'scope': 'Git index' if args.staged else 'source candidates',
               'note': 'This lightweight check does not replace reviewing the staged file list.'}
    print(json.dumps(summary, indent=2))
    raise SystemExit(1 if problems else 0)


if __name__ == '__main__':
    main()
