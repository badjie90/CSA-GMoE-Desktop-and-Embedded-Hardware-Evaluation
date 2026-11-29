#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
dry_run=false
if [[ "${1:-}" == --dry-run ]]; then dry_run=true; shift; fi
queue=${1:?Usage: launch_workers.sh [--dry-run] QUEUE.json GPU_ID [GPU_ID ...]}
shift
(( $# > 0 )) || { echo 'Provide at least one GPU ID' >&2; exit 2; }
: "${BDD100K_ROOT:?Set BDD100K_ROOT to the directory containing train/ and val/ images}"
: "${NUIMAGES_ROOT:?Set NUIMAGES_ROOT to the directory containing camera sample directories}"
[[ -f "$queue" ]] || { echo "Missing queue: $queue" >&2; exit 2; }
[[ -d "$BDD100K_ROOT" && -d "$NUIMAGES_ROOT" ]] || { echo 'Dataset root directory is missing' >&2; exit 2; }
python_bin=$(command -v python)
root_dir=$PWD
workers=$#
suite=$(basename "$queue" .json)
[[ "$suite" =~ ^[a-zA-Z0-9_-]+$ ]] || { echo 'Use an alphanumeric queue filename' >&2; exit 2; }
if ! $dry_run; then
  command -v tmux >/dev/null
  python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"'
fi
declare -A seen
for gpu in "$@"; do
  [[ "$gpu" =~ ^[0-9]+$ && -z "${seen[$gpu]:-}" ]] || { echo 'GPU IDs must be distinct nonnegative integers' >&2; exit 2; }
  seen[$gpu]=1
  if ! $dry_run && tmux has-session -t "csa_${suite}_gpu${gpu}" 2>/dev/null; then
    echo "Session already exists: csa_${suite}_gpu${gpu}" >&2; exit 2
  fi
done
slot=0
for gpu in "$@"; do
  session="csa_${suite}_gpu${gpu}"
  log="$root_dir/results/logs/$session.log"
  printf -v command 'set -euo pipefail; cd %q; export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=%q; %q scripts/run_portable.py --bdd100k-root %q --nuimages-root %q --module redesigned.jobs -- worker --queue %q --slot %q --workers %q --device cuda:0 2>&1 | tee -a %q' "$root_dir" "$gpu" "$python_bin" "$BDD100K_ROOT" "$NUIMAGES_ROOT" "$queue" "$slot" "$workers" "$log"
  if $dry_run; then
    printf '%s\n%s\n' "$session" "$command"
  else
    mkdir -p results/logs
    tmux new-session -d -s "$session" "bash -c $(printf '%q' "$command")"
    printf 'Started %s; log %s\n' "$session" "$log"
  fi
  slot=$((slot + 1))
done
