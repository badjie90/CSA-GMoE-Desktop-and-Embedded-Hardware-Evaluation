#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
suite=${1:?Usage: run_experiments.sh primary|ablations GPU_ID [GPU_ID ...]}
shift
case "$suite" in primary|ablations) ;; *) echo 'Choose primary or ablations' >&2; exit 2;; esac
(( $# > 0 )) || { echo 'Provide GPU IDs' >&2; exit 2; }
: "${BDD100K_ROOT:?Set BDD100K_ROOT}"
: "${NUIMAGES_ROOT:?Set NUIMAGES_ROOT}"
python scripts/run_portable.py --image-root "$BDD100K_ROOT" --check-manifest results/v1/manifests/bdd100k
python scripts/run_portable.py --image-root "$NUIMAGES_ROOT" --check-manifest results/v1/manifests/nuimages
queue="results/v1/jobs/$suite.json"
if [[ ! -f "$queue" ]]; then
  python -m redesigned.jobs generate --suite "$suite" --output "$queue"
else
  printf 'Reusing existing queue %s\n' "$queue"
fi
bash scripts/launch_workers.sh "$queue" "$@"
