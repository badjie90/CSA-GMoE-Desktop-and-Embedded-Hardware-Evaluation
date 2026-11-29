# CSA-GMoE: Jetson Hardware Evaluation

Reproducible deployment evaluation of the conventional Mixture-of-Experts (MoE) and Condition-Supervised Adaptive Gating Mixture-of-Experts (CSA-GMoE) models on NVIDIA Jetson Orin Nano. The experiment measures predictive fidelity, inference latency, throughput, module power and energy per inference using frozen ONNX models. No training, fine-tuning, adversarial evaluation or quantization is required.

## 1. Experimental design

| Dataset  | Model directory      | Checkpoint seed | Test images |
|----------|----------------------|----------------:|------------:|
| BDD100K  | `conventional`       |              42 |       1,000 |
| BDD100K  | `revised` (CSA-GMoE) |              42 |       1,000 |
| nuImages | `conventional`       |              42 |       1,000 |
| nuImages | `revised` (CSA-GMoE) |              42 |       1,000 |

Both models use identical preprocessed inputs within each dataset. The subset selection seed is 2026. Each full ONNX graph contains the backbone, gate, three experts and learned feature-fusion head. All three outputs (`probabilities`, `routing`, `expert_probabilities`) are retained. The models are dense MoEs; all experts execute regardless of routing weights.

| Setting                     | Value                                      |
|-----------------------------|--------------------------------------------|
| Runtime                     | ONNX Runtime CUDA execution provider       |
| Precision                   | FP32, TF32 disabled                        |
| Batch size                  | 1                                          |
| Input                       | RGB preprocessed tensor, 1 × 3 × 224 × 224 |
| Power mode                  | 15 W on the reference device               |
| Repetitions                 | 3 per configuration                        |
| Model-loaded idle           | 30 s                                       |
| Warmup                      | 30 s                                       |
| Active inference            | At least 60 s                              |
| Power rail                  | `VDD_IN`                                   |
| Requested sampling interval | 100 ms                                     |

The accuracy pass processes all 1,000 images per configuration. Timing and energy measurements cycle through the first 32 preloaded tensors in the same pack. The four configurations comprise 4,000 accuracy inferences and 12 timed repetitions. The minimum planned measurement windows total 24 minutes, excluding accuracy inference and setup. This is a fixed-subset, single-checkpoint deployment study, not a replacement for the original full-test, five-seed desktop evaluation.

## 2. Reference hardware and software

| Component    | Reference configuration                                                                        |
|--------------|------------------------------------------------------------------------------------------------|
| Device       | NVIDIA Jetson Orin Nano 8GB; Seeed reComputer J3011 / J401 carrier as specified in the runbook |
| Storage      | 128 GB NVMe                                                                                    |
| Architecture | aarch64                                                                                        |
| OS           | Ubuntu 24.04 (Noble)                                                                           |
| Jetson Linux | L4T 39.2.1                                                                                     |
| Python       | 3.12.3                                                                                         |
| CUDA runtime | 13.2.86                                                                                        |
| TensorRT     | 10.16.2.10 (installed, not the benchmark provider)                                             |
| cuDNN        | 9.20.0.46                                                                                      |
| NumPy        | 1.26.4                                                                                         |
| ONNX Runtime | 1.28.0+reachy.jp72.cu132.sm87                                                                  |
| Power mode   | 15 W, index 0 on reference device                                                              |

The device-tree reports NVIDIA Jetson Orin Nano Developer Kit. The carrier/product details above come from the original runbook. The `nvidia-jetpack` metapackage was absent; the L4T release was checked directly. Do not infer the software version or power-mode index from a board's name. The recorded environment files are the authoritative experimental configuration.

## 3. Required files and directory layout

The following is the expected **execution workspace**, not a guarantee that all assets are tracked in GitHub. Large models and input packs must be acquired separately if not provided as release assets. Do not proceed without the matching files.

```text
csa_jetson/
├── jetson/
│   ├── run_onnx.py           # corrected power parser
│   └── run_suite.sh
├── models/
│   ├── bdd100k/
│   │   ├── conventional/seed42/
│   │   └── revised/seed42/
│   └── nuimages/
│       ├── conventional/seed42/
│       └── revised/seed42/
├── packs/
│   ├── bdd100k/
│   └── nuimages/
├── environment/              # generated configuration records
└── results/                  # generated predictions and measurements
```

Each model directory must contain `model.onnx`, `manifest.json` and `parity_example.npz`. Each pack must contain `images.npy`, `metadata.npz` and `pack.json`. In the reference kit each ONNX file is approximately 168 MiB and each image array approximately 575 MiB. The board does not need PyTorch, torchvision, timm, scikit-learn or the raw training datasets.

The original prepared archive is `CSA_GMoE_Jetson_OrinNano_seed42_v1.tar.gz` with a sibling `.sha256` file. From its download directory on the Jetson:

```bash
sha256sum -c CSA_GMoE_Jetson_OrinNano_seed42_v1.tar.gz.sha256
# Stop if the checksum fails. Use a fresh destination if ~/csa_jetson exists.
tar -xzf CSA_GMoE_Jetson_OrinNano_seed42_v1.tar.gz -C ~
cd ~/csa_jetson
sha256sum -c SHA256SUMS
find models -name model.onnx
```

The original archive contains the pre-correction runner. Verify the original archive before replacing its runner with the corrected repository version (Section 6). Keep the original checksum as provenance, not as a checksum of the modified workspace.

## 4. Inspect the Jetson and install dependencies

All commands in Sections 4–10 run on the Jetson unless otherwise indicated. Use Bash. Check the installed stack first:

```bash
cat /proc/device-tree/model; echo
cat /etc/nv_tegra_release
dpkg-query -W nvidia-l4t-core nvidia-jetpack
dpkg-query -W '*nvinfer*' 'cuda-cudart-*' 'libcudnn*'
python3 --version
sudo nvpmodel -q --verbose
sudo jetson_clocks --show
free -h
df -h /
command -v tegrastats
tegrastats --interval 100
```

Stop `tegrastats` with Ctrl+C after several lines. Confirm that `VDD_IN` is present. Keep the same power mode, cooling, display state and peripherals throughout. Avoid other GPU workloads. The reference mode is 15 W; mode indices differ on other installations. Do not upgrade or reflash a working board just to match these instructions.

### 4.1 Create an isolated Python environment

For Ubuntu 24.04 and Python 3.12:

```bash
sudo apt update
sudo apt install -y python3.12-venv
python3 -m venv --system-site-packages ~/csa_jetson_env
source ~/csa_jetson_env/bin/activate
python --version
python -m pip --version
```

If an earlier attempt failed because `ensurepip` was missing, recreate that incomplete environment after installing `python3.12-venv`. Do not clear an unrelated environment. For a different OS/Python version, use the matching venv package.

### 4.2 Install CUDA-enabled ONNX Runtime

The reference experiment used the NVIDIA AI-IOT wheel below, built for Python 3.12, ARM64, CUDA 13.2 and Orin SM87. It successfully executed the models on the reference L4T 39.2.1 device. Other software stacks require a compatible GPU build; this is not a universal Jetson wheel.

```bash
mkdir -p ~/jetson_wheels
cd ~/jetson_wheels
wget 'https://github.com/NVIDIA-AI-IOT/reachy-mini-jetson-assistant/releases/download/native-jp72-cu132-py312-sm87-r1/onnxruntime_gpu-1.28.0+reachy.jp72.cu132.sm87-cp312-cp312-linux_aarch64.whl'
python -m pip install 'numpy==1.26.4'
python -m pip install ./onnxruntime_gpu-1.28.0+reachy.jp72.cu132.sm87-cp312-cp312-linux_aarch64.whl
python -m pip check
```

The reference installation already had NumPy 1.26.4; the explicit pin above documents that version. Inspect dependency conflicts rather than upgrading NVIDIA libraries blindly. A generic CPU-only `onnxruntime` installation is not a substitute.

```bash
python - <<'PY'
import numpy as np
import onnxruntime as ort
print('NumPy:', np.__version__)
print('ORT:', ort.__version__)
print('Device:', ort.get_device())
print('Providers:', ort.get_available_providers())
assert 'CUDAExecutionProvider' in ort.get_available_providers()
PY
```

Expected providers on the reference board: `CUDAExecutionProvider`, `CPUExecutionProvider`. Provider availability is necessary but not proof of actual GPU execution. The reference run emitted DRM discovery warnings for `card1` and `card2`; these did not prevent CUDA inference. Investigate other errors rather than treating all warnings as harmless.

## 5. Record the experimental environment

```bash
cd ~/csa_jetson
mkdir -p environment
{
  date -u
  cat /proc/device-tree/model; echo
  uname -a
  cat /etc/os-release
  cat /etc/nv_tegra_release
  dpkg-query -W nvidia-l4t-core nvidia-jetpack
  dpkg-query -W '*nvinfer*' 'cuda-cudart-*' 'libcudnn*'
  python --version
  python -m pip show numpy onnxruntime-gpu
  free -h
  df -h /
} > environment/software.txt 2>&1
sudo nvpmodel -q --verbose > environment/power_mode.txt 2>&1
sudo jetson_clocks --show > environment/clocks.txt 2>&1
python -m pip freeze > environment/pip-freeze.txt
ls -lh environment/
```

The added OS, memory and pip-freeze records are useful for future reproductions; they were not all present in the initial environment capture. Do not overwrite original records when documenting a later run.

## 6. Power parser compatibility

The original runner accepted two-field telemetry (`VDD_IN 5000mW/4900mW`). L4T 39.2.1 emits a third field, for example `VDD_IN 8924mW/8500mW/9000mW`. The original regex rejected it. The corrected runner accepts either format and uses only the first (current) reading. Neither the averaging field nor the third field enters energy integration.

Use the corrected `jetson/run_onnx.py` from the repository. If starting from the original archive, back up the original runner once, then replace it with the corrected copy, or replace only its `parse_power()` function with the implementation below. Preserve the rest of the file.

```python
def parse_power(line, rail):
    """Return the current rail power in watts."""
    match = re.search(
        r'(?:^|\s)' + re.escape(rail) +
        r'\s+([+-]?\d+(?:\.\d+)?)\s*(mW|W)?'
        r'(?:\s*/\s*[+-]?\d+(?:\.\d+)?\s*(?:mW|W)?){1,2}'
        r'(?=\s|$)', line)
    if match is None:
        return None
    value = float(match.group(1))
    if value < 0:
        raise ValueError('A negative rail power reading is invalid')
    return value if match.group(2) == 'W' else value / 1000.
```

The original script already imports `re`. The correction does not change model execution, timing, sampling interval or energy integration. Test the parser from the workspace root:

```bash
python - <<'PY'
from jetson.run_onnx import parse_power
for line, expected in [
    ('VDD_IN 5000mW/4900mW', 5.0),
    ('VDD_IN 8924mW/8500mW/9000mW', 8.924),
    ('VDD_IN 5000/4900', 5.0),
    ('VDD_IN 5W/4W/6W', 5.0),
]:
    assert parse_power(line, 'VDD_IN') == expected
print('Parser tests passed')
PY
# Capture a short live trace (timeout exit status 124 is expected).
timeout 5s tegrastats --interval 100 > environment/telemetry_preflight.log
python - <<'PY'
from pathlib import Path
from jetson.run_onnx import parse_power
lines = Path('environment/telemetry_preflight.log').read_text().splitlines()
values = [parse_power(line, 'VDD_IN') for line in lines if 'VDD_IN' in line]
assert values and all(v is not None for v in values), values
print('Valid power readings:', len(values))
PY
sha256sum jetson/run_onnx.py jetson/run_suite.sh > environment/runner_sha256.txt
```

If retaining an original runner, save `diff -u jetson/run_onnx.py.original jetson/run_onnx.py > environment/power_parser_patch.diff` (diff exit status 1 means differences were found). In the reference experiment all four synthetic tests and 47/47 real log readings passed.

## 7. Validate actual CUDA inference

```bash
cd ~/csa_jetson
source ~/csa_jetson_env/bin/activate
python jetson/run_onnx.py --help
python -u jetson/run_onnx.py \
  --bundle models/bdd100k/revised/seed42 \
  --pack packs/bdd100k \
  --output results/validation/bdd100k/revised/seed42 \
  --provider CUDAExecutionProvider \
  --skip-benchmark
```

Use a fresh output path if the validation already exists. Inspect `metadata.json`, `COMPLETED.json` and the profiling trace:

```bash
python - <<'PY'
import json
from pathlib import Path
from collections import Counter
p = Path('results/validation/bdd100k/revised/seed42')
m = json.loads((p/'metadata.json').read_text())
print(json.dumps(m, indent=2))
assert m['fixture_parity']['passed']
for f in p.glob('accuracy_profile*.json'):
    events = json.loads(f.read_text())
    counts = Counter(e.get('args', {}).get('provider') for e in events
                     if e.get('cat') == 'Node' and e.get('args', {}).get('provider'))
    print(f.name, counts)
PY
```

Confirm CUDA execution, disabled TF32 and fixture parity. CPU shape/control operations can be legitimate; disclose mixed-provider execution when present. Do not use `--allow-cpu` for the GPU benchmark.

Reference CSA-GMoE BDD100K fixture results (absolute tolerance 2e-5, relative tolerance 2e-4):

| Output               | Maximum absolute error | Status |
|----------------------|-----------------------:|--------|
| Fused probabilities  |         5.365745892e-8 | Pass   |
| Routing weights      |         2.980232239e-8 | Pass   |
| Expert probabilities |         1.192092896e-7 | Pass   |

These are initial export-fixture errors, not real-image desktop/Jetson discrepancies.

## 8. Run the official hardware evaluation

Close unnecessary applications. Maintain the recorded power mode and cooling. Use a terminal or optionally `tmux` (install separately if unavailable). Inside the session activate the same environment:

```bash
cd ~/csa_jetson
source ~/csa_jetson_env/bin/activate
bash jetson/run_suite.sh CUDAExecutionProvider
```

The suite runs the four configurations serially and saves results under `results/fp32/`. Each run performs the accuracy pass and three idle/warmup/active repetitions. The terminal can be quiet during timed intervals. Do not launch competing inference jobs.

To run just one configuration with the same protocol:

```bash
python -u jetson/run_onnx.py \
  --bundle models/bdd100k/revised/seed42 \
  --pack packs/bdd100k \
  --output results/fp32/bdd100k/revised/seed42 \
  --provider CUDAExecutionProvider \
  --idle-seconds 30 --warmup-seconds 30 --duration 60 --repeats 3 \
  --power-rail VDD_IN --power-interval-ms 100
```

Use the suite for the complete study. It checks completed output directories before skipping them on subsequent invocations. Preserve incomplete directories under a separate failed-run location before retrying; never overwrite completed records. If using `tmux`, Ctrl+B then D detaches; `tmux attach -t csa_jetson` reattaches a session created with `tmux new -s csa_jetson`.

## 9. Inspect and validate hardware results

```bash
cd ~/csa_jetson
find results/fp32 -name COMPLETED.json | sort
for dataset in bdd100k nuimages; do
  for variant in conventional revised; do
    p="results/fp32/$dataset/$variant/seed42"
    echo "=== $dataset / $variant ==="
    ls -lh "$p"
    cat "$p/COMPLETED.json" "$p/benchmark.json" "$p/metadata.json"
  done
done
```

Each configuration should contain a completion marker, `predictions.npz`, `metadata.json`, profiling records, `benchmark.csv`, `benchmark.json`, `power_raw.log` and `power_samples.csv`. Preserve all additional generated files. Inspect each run for three valid repetitions, fixture parity, GPU placement, precision settings, finite measurements, valid power integration, and telemetry gaps. Examine temperatures and frequencies in the raw logs for throttling. Completion alone is not proof that every energy estimate is valid. Retain and explain failed or invalid measurements rather than silently dropping them.

## 10. Package results for transfer

Copy rather than move the original results. Use a fresh destination to avoid mixing experiments:

```bash
cd ~/csa_jetson
DEST="$HOME/Desktop/Jetson-based_hardware-results"
mkdir "$DEST" && mkdir -p "$DEST/evaluation_scripts"
# Stop if the destination already existed; select a new destination instead.
cp -a results/fp32 environment results/validation "$DEST/"
cp -a jetson/run_onnx.py jetson/run_suite.sh "$DEST/evaluation_scripts/"
if [ -f jetson/run_onnx.py.original ]; then
  cp -a jetson/run_onnx.py.original "$DEST/evaluation_scripts/"
fi
cp -a JETSON_RUNBOOK.md DOWNLOAD_CONTENTS.json SHA256SUMS "$DEST/"
for dataset in bdd100k nuimages; do
  for variant in conventional revised; do
    target="$DEST/model_metadata/$dataset/$variant/seed42"
    mkdir -p "$target"
    cp models/$dataset/$variant/seed42/{manifest.json,parity_example.npz} "$target/"
  done
  mkdir -p "$DEST/dataset_metadata/$dataset"
  cp packs/$dataset/{pack.json,metadata.npz} "$DEST/dataset_metadata/$dataset/"
done
(cd "$DEST" && find . -type f ! -name RESULTS_SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > RESULTS_SHA256SUMS)
cd ~/Desktop
tar -czf Jetson-based_hardware-results.tar.gz Jetson-based_hardware-results
sha256sum Jetson-based_hardware-results.tar.gz > Jetson-based_hardware-results.tar.gz.sha256
```

Transfer the archive and its checksum to the analysis machine. Verify the archive before extracting, then verify `RESULTS_SHA256SUMS` from inside the extracted folder. The copied `SHA256SUMS` documents the original input kit and is not a manifest of this results-only archive. Keep failed-run records privately for audit. Large models and image arrays remain on the original server/workspace.

## 11. Prepare or rebuild input packs (desktop/server only)

Skip this section if using the original verified archive. The preparation and comparison commands require the original `redesigned` Python package, experiment manifests, model exports and server-side dependencies. These are not dependencies of the Jetson runner. Paths below are relative to the original experiment repository root; activate its existing Python environment first.

Dataset sources:

- [BDD100K](https://www.bdd100k.com/): image-level presence targets are car, pedestrian and traffic sign.
- [nuImages](https://www.nuscenes.org/nuimages): image-level presence targets are car, pedestrian and traffic cone.

Obtain the datasets under their respective terms. Use the original experiment manifests, preprocessing and class order; a fresh arbitrary split does not reproduce this evaluation.

```bash
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
mkdir -p results/jetson_transfer_v1/jetson
cp jetson/run_onnx.py jetson/run_suite.sh results/jetson_transfer_v1/jetson/
cp JETSON_RUNBOOK.md results/jetson_transfer_v1/
for dataset in bdd100k nuimages; do
  python -m redesigned.jetson_pack prepare \
    --manifest "results/v1/manifests/$dataset" \
    --output "results/jetson_transfer_v1/packs/$dataset" \
    --samples 1000 --selection-seed 2026
  for variant in conventional revised; do
    mkdir -p "results/jetson_transfer_v1/models/$dataset/$variant"
    cp -a "results/v1/runs/$dataset/$variant/seed42/onnx" \
      "results/jetson_transfer_v1/models/$dataset/$variant/seed42"
  done
done
```

Use a new directory if rebuilding; packs are immutable. Check per-class positive/negative counts. A full-test study can use `--samples 0`, but is a different protocol (10,000 BDD100K and 16,445 nuImages test images). Preserve the packs used by the Jetson for the paired comparison. The original RGB resize, center crop, normalization, labels, contexts and sample IDs are encoded by the preparation helper.

Transfer the prepared workspace by external storage or `rsync` from a machine that can reach the Jetson:

```bash
# Replace the account and address with your own.
rsync -avh --progress results/jetson_transfer_v1/ JETSON_USER@JETSON_ADDRESS:~/csa_jetson/
```

Use a fresh destination and generate a file manifest/checksums when distributing a newly built kit. The original ready-to-download archive additionally contains `DOWNLOAD_CONTENTS.json` and `SHA256SUMS`. If those provenance files do not exist in a new kit, do not fabricate them.

## 12. Desktop versus Jetson predictive fidelity

The Jetson saves predictions; the desktop comparison uses the original scientific metric implementation and existing desktop predictions. It does not retrain or perform new desktop inference. The desktop full-test aggregate scores cannot be compared directly to the Jetson subset scores.

On the original server, from the experiment repository root, copy the consolidated result folder from Section 10 to `results/jetson_received_v1/` so that the directory contains `fp32/` and `environment/` directly. For example, with the extracted folder accessible on the server:

```bash
mkdir -p results/jetson_received_v1
rsync -avh /path/to/Jetson-based_hardware-results/ results/jetson_received_v1/
```

Activate the original server environment and execute:

```bash
for dataset in bdd100k nuimages; do
  for variant in conventional revised; do
    python -m redesigned.jetson_pack compare \
      --reference "results/v1/runs/$dataset/$variant/seed42/evaluation" \
      --hardware "results/jetson_received_v1/fp32/$dataset/$variant/seed42" \
      --pack "results/jetson_transfer_v1/packs/$dataset" \
      --output "results/jetson_comparison_v1/$dataset/$variant/seed42"
  done
done
```

Replace the example transfer path with the actual path. The comparison helper checks image IDs, labels, class order, checkpoint hash, model hash and pack hash. It writes `comparison.csv` and `comparison.json` for each configuration. Do not bypass identity checks or select a different subset after viewing results. Preserve the paired outputs with the original hardware records.

### 12.1 Predictive metrics

| Metric                     | Definition                                                                                                      |
|----------------------------|-----------------------------------------------------------------------------------------------------------------|
| Macro F1                   | Mean of three class F1 scores with independent sigmoid threshold >= 0.5                                         |
| mAP                        | Mean image-level multilabel average precision; not bounding-box detection mAP                                   |
| Normalized routing entropy | Mean of per-image gate entropy divided by log(number of experts)                                                |
| Output discrepancies       | Mean and maximum absolute probability and routing differences                                                   |
| Prediction agreement       | Agreement of thresholded labels                                                                                 |
| Routing competence gain    | Uniform expected standalone expert BCE minus gate-weighted expected standalone expert BCE, averaged over images |
| Mean expert weights        | Mean routing weights over the selected images                                                                   |
| Per-class F1, macro ECE    | Supplementary metrics; ECE uses the original 15-bin definition                                                  |

For routing weights `r[i,e]` and `E=3` experts:

```text
H_norm = mean_i(-sum_e r[i,e] * log(max(r[i,e], 1e-12)) / log(E))
```

This is not entropy of the average routing vector. Keep at least six decimal places for entropy comparisons and full precision in raw records. Positive competence gain favors the gate under the stated diagnostic; it is not an observed improvement of fused prediction over uniform feature fusion. High entropy alone does not establish specialization or efficiency. Undefined ranking metrics should remain undefined; inspect class counts instead of substituting zero.

Report desktop value, Jetson value and Jetson minus desktop for each metric. Inspect actual discrepancies and agreement before claiming deployment fidelity. The export fixture alone is insufficient to establish real-image parity or statistical equivalence.

## 13. Hardware metrics and reporting conventions

| Metric                                  | Definition                                                                                         | Unit     |
|-----------------------------------------|----------------------------------------------------------------------------------------------------|----------|
| Mean/median/p95 host latency            | Synchronous ONNX Runtime `session.run` calls, including host/device copies and output availability | ms/image |
| Throughput                              | Completed inferences / actual active-window duration                                               | images/s |
| Idle module power                       | Time-weighted model-loaded idle rail power                                                         | W        |
| Active module power                     | Time-weighted active rail power                                                                    | W        |
| Module energy per inference             | Integrated active-window module energy / completed inferences                                      | J/image  |
| Incremental module energy per inference | Active-window energy minus idle baseline energy, divided by completed inferences                   | J/image  |

For active duration `T`, completed inferences `N`, timestamped module power `P(t)` and measured idle mean `P_idle`:

```text
E_active = integral(P(t), active_start, active_end)
P_active = E_active / T
throughput = N / T
energy_per_image = E_active / N
incremental_energy = (E_active - P_idle*T) / N
```

The runner timestamps received samples with a monotonic host clock, interpolates window boundaries and applies trapezoidal integration. It uses the current rail reading, not the running average. Missing or excessively gapped telemetry invalidates the affected energy result. A negative incremental result is retained and flagged, not clipped. Do not multiply latency from one run by power from another.

`VDD_IN` measures total module power on Orin Nano according to the NVIDIA documentation cited in the original runbook. It does not establish total carrier-board, NVMe, peripheral or wall-plug consumption. Do not add CPU/GPU sub-rails to `VDD_IN`. Use a logging external DC input meter for a separately scoped whole-device measurement. An AC meter additionally includes power-supply losses.

Latency excludes decoding, image preprocessing, model loading and engine building. Throughput is for continuous batch-one inference on ready tensors, not a full camera-to-decision pipeline. Shared system RAM is not dedicated GPU memory. Report mean and sample standard deviation over the three repetitions; this quantifies measurement repeatability, not variability across independently trained models.

### 13.1 Fair cross-platform timing comparison (optional)

The original desktop `runs.csv` uses PyTorch with device-resident input, five warmup passes and 20 measured passes. Jetson host latency includes ONNX Runtime transfer/output costs. Do not divide these numbers to claim a hardware speedup.

If a matched timing comparison is needed, use an otherwise idle desktop GPU, the same graph, pack, CUDA provider, FP32/TF32 setting, batch size and timing scope. Match ORT versions where compatible and report any software differences. Example on the server, selecting GPU 0 only if it is available:

```bash
nvidia-smi
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
python jetson/run_onnx.py \
  --bundle results/v1/runs/bdd100k/revised/seed42/onnx \
  --pack results/jetson_transfer_v1/packs/bdd100k \
  --output results/desktop_onnx_timing_v1/bdd100k/revised/seed42 \
  --provider CUDAExecutionProvider \
  --warmup-seconds 30 --idle-seconds 0 --duration 60 --repeats 3
```

Repeat for the other three configurations if reporting matched timing. No desktop energy is measured by this command. Without matched timing, present Jetson timing independently and reuse desktop predictions only for predictive fidelity. Native TensorRT, FP16, INT8 and component-only timing are separate experimental conditions, not part of the reported CUDA FP32 protocol. See the original runbook for optional TensorRT instructions; do not pool its results with the CUDA benchmark.

### 13.2 Suggested manuscript tables

**Table A: Paired deployment fidelity**

| Dataset  | Model            |    N | Desktop macro F1 | Jetson macro F1 | Delta F1 | Desktop mAP | Jetson mAP | Delta mAP | Desktop entropy | Jetson entropy | Delta entropy |
|----------|------------------|-----:|-----------------:|----------------:|---------:|------------:|-----------:|----------:|----------------:|---------------:|--------------:|
| BDD100K  | Conventional MoE | 1000 |                — |               — |        — |           — |          — |         — |               — |              — |             — |
| BDD100K  | CSA-GMoE         | 1000 |                — |               — |        — |           — |          — |         — |               — |              — |             — |
| nuImages | Conventional MoE | 1000 |                — |               — |        — |           — |          — |         — |               — |              — |             — |
| nuImages | CSA-GMoE         | 1000 |                — |               — |        — |           — |          — |         — |               — |              — |             — |

**Table B: Jetson inference cost (mean ± sample SD over three repetitions)**

| Dataset  | Model            | Mean latency (ms) | p95 latency (ms) | Throughput (images/s) | Idle module power (W) | Active module power (W) | Module energy (J/image) |
|----------|------------------|------------------:|-----------------:|----------------------:|----------------------:|------------------------:|------------------------:|
| BDD100K  | Conventional MoE |                 — |                — |                     — |                     — |                       — |                       — |
| BDD100K  | CSA-GMoE         |                 — |                — |                     — |                     — |                       — |                       — |
| nuImages | Conventional MoE |                 — |                — |                     — |                     — |                       — |                       — |
| nuImages | CSA-GMoE         |                 — |                — |                     — |                     — |                       — |                       — |

The dashes indicate unfilled cells, not zero values. Populate only from verified records. Include runtime, precision, batch size, power mode, rail and sampling interval in the caption or methods. A latency-versus-energy plot can show the four configurations and repeat variation.

## 14. Troubleshooting

| Symptom                                         | Action                                                                                                                    |
|-------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------|
| `ensurepip is not available`                    | Install the matching Python venv package and recreate the incomplete environment.                                         |
| `No module named onnxruntime`                   | Activate the intended venv and install the compatible GPU wheel.                                                          |
| Only CPU provider appears                       | Stop; check wheel architecture, Python ABI, CUDA and cuDNN compatibility.                                                 |
| DRM device-discovery warnings                   | Inspect actual CUDA placement and successful inference; the reference warnings alone were nonfatal.                       |
| `No valid VDD_IN reading from tegrastats`       | Inspect `power_raw.log`, check live telemetry and apply Section 6 if the original two-field parser is present.            |
| Power trace fails to bracket window or has gaps | Preserve logs; inspect sampling, competing workloads and logger failures; repeat under the same controlled configuration. |
| Out-of-memory error                             | Close unnecessary applications and inspect available memory; retain batch size 1 and memory-mapped packs.                 |
| Existing incomplete output directory            | Move only that incomplete directory to an audit location and rerun the suite.                                             |
| Checksum or parity failure                      | Stop and investigate asset identity, preprocessing, runtime and precision; do not relax tolerances to force a pass.       |

The original failed run was preserved separately after the parser correction. The subsequent official suite completed all four configurations on 26 November 2026. Benchmark summaries, thermal logs, power validity and paired desktop comparisons were not provided for inspection when this README was prepared; no numerical performance claim is made here.

## 15. Repository publication checklist

The recommended public repository contents are:

```text
README.md
jetson/run_onnx.py                 # corrected version
jetson/run_suite.sh
JETSON_RUNBOOK.md                  # historical protocol, supplemented by README
reproducibility/                   # original runner/patch, configuration, checksums
results/fp32/                      # verified hardware outputs, if suitable for release
results/validation/                # initial parity and CUDA evidence
model_metadata/                    # manifests and export fixtures, if publishable
dataset_metadata/                 # pack metadata, if publishable
```

The leading directory names are a proposed repository layout; preserve the execution workspace layout in Section 3 when running. Include the `redesigned.jetson_pack` preparation/comparison helper and its actual supporting modules if the repository is intended to reproduce paired scientific metrics independently. The two Jetson scripts alone are sufficient for inference given valid model bundles and input packs, not for rebuilding packs or reproducing the original scientific metric reductions.

Do not commit private server paths, credentials, personal information, virtual environments, caches or training datasets. Review prediction files, manifests, sample IDs, logs and dataset metadata before making them public. Use Git LFS or release/external assets for large files, subject to hosting limits and dataset/model redistribution rights. Do not assume that preprocessed image tensors can be redistributed merely because they are not JPEG files. Provide actual asset locations and checksums when they are published, and document acquisition or rebuilding otherwise. Do not invent a license or citation DOI; add the actual project license and paper citation when available.

## 16. Documentation and references

- [NVIDIA Jetson Orin power and performance documentation](https://docs.nvidia.com/jetson/archives/r36.4.4/DeveloperGuide/SD/PlatformPowerAndPerformance/JetsonOrinNanoSeriesJetsonOrinNxSeriesAndJetsonAgxOrinSeries.html) (reference cited by original runbook; check corresponding documentation for installed release).
- [NVIDIA tegrastats documentation](https://docs.nvidia.com/jetson/archives/r36.4.4/DeveloperGuide/AT/JetsonLinuxDevelopmentTools/TegrastatsUtility.html).
- [ONNX Runtime CUDA execution provider](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html).
- [ONNX Runtime TensorRT execution provider](https://onnxruntime.ai/docs/execution-providers/TensorRT-ExecutionProvider.html).
- [Reference NVIDIA AI-IOT wheel release](https://github.com/NVIDIA-AI-IOT/reachy-mini-jetson-assistant/releases/tag/native-jp72-cu132-py312-sm87-r1).
- [Seeed J401 carrier documentation](https://wiki.seeedstudio.com/J401_carrierboard_Hardware_Interfaces_Usage/).

The original `JETSON_RUNBOOK.md` documents the initial protocol and optional native TensorRT microbenchmark. This README documents the CUDA FP32 execution path, including the telemetry compatibility correction and the observed reference software configuration.