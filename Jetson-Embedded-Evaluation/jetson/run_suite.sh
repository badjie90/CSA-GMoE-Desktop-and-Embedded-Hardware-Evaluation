#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

CSA_PROVIDER="${1:-CUDAExecutionProvider}"
CSA_OUTPUT_ROOT="${2:-results/fp32}"
case "$CSA_PROVIDER" in
  CUDAExecutionProvider|TensorrtExecutionProvider) ;;
  *) echo "Choose CUDAExecutionProvider or TensorrtExecutionProvider." >&2; exit 2 ;;
esac
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
mkdir -p logs

for dataset in bdd100k nuimages; do
  for variant in conventional revised; do
    output="$CSA_OUTPUT_ROOT/$dataset/$variant/seed42"
    if [[ -f "$output/COMPLETED.json" ]]; then
      python3 - "$output" "$CSA_PROVIDER" <<'PY'
import hashlib, json, sys
from pathlib import Path
p = Path(sys.argv[1])
done = json.loads((p / 'COMPLETED.json').read_text())
meta = json.loads((p / 'metadata.json').read_text())
if meta['requested_provider'] != sys.argv[2]:
    raise SystemExit('Existing result used another provider; choose a new output root as the second argument.')
for filename, key in [('metadata.json', 'metadata_sha256'), ('predictions.npz', 'predictions_sha256'), ('benchmark.json', 'benchmark_sha256')]:
    if hashlib.sha256((p / filename).read_bytes()).hexdigest() != done[key]:
        raise SystemExit('Completed output integrity check failed: ' + str(p / filename))
if json.loads((p / 'benchmark.json').read_text()).get('skipped'):
    raise SystemExit('Existing output has no benchmark; choose a new output root.')
PY
      echo "SKIP verified completed $output"
      continue
    fi
    if [[ -e "$output" ]]; then
      echo "Partial output exists: $output. Inspect and rename it before retrying." >&2
      exit 1
    fi
    python3 -u jetson/run_onnx.py \
      --bundle "models/$dataset/$variant/seed42" \
      --pack "packs/$dataset" --output "$output" \
      --provider "$CSA_PROVIDER" \
      --warmup-seconds 30 --idle-seconds 30 --duration 60 --repeats 3 \
      --power-rail VDD_IN --power-interval-ms 100 \
      2>&1 | tee "logs/${dataset}_${variant}_seed42.log"
  done
done
