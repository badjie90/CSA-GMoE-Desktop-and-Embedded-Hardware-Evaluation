# CSA-GMoE-Desktop-and-Embedded-Hardware-Evaluation
Official implementation, reproducibility artifacts, and embedded hardware evaluation of CSA-GMoE with context-conditioned competence supervision and gradient-decoupled routing for autonomous driving perception.



# CSA-GMoE: training, evaluation and Jetson reproduction

This repository contains the implementation and reproducible workflows for Condition-Supervised Adaptive Gating Mixture-of-Experts (CSA-GMoE). It covers image-level multi-label classification on BDD100K and nuImages, the complete 100-run desktop experiment, checkpoint evaluation, ONNX export and the paired Jetson Orin Nano deployment study.

The Git repository is deliberately lightweight. It includes code, configurations, tests, compact reference results, compressed portable manifests and a SHA-256 index of the 100 selected checkpoints. **It does not include dataset images, checkpoint weights, ONNX binaries or preprocessed image packs.** Train the models yourself or obtain a separately published, matching checkpoint deposit. `<GITHUB_REPOSITORY_URL>` and `<CHECKPOINT_DEPOSIT_URL>` are publication placeholders; no public repository or checkpoint download is implied by those names.


## Contents

1. [Experiment scope](#1-what-is-reproduced)
2. [Desktop environment](#2-set-up-the-desktopserver-environment)
3. [Datasets and manifests](#3-obtain-the-datasets-and-prepare-portable-manifests)
4. [Validation and optional smoke check](#4-validate-the-implementation-and-optionally-run-a-smoke-check)
5. [Primary training with tmux](#5-run-all-50-primary-experiments-in-persistent-tmux-sessions)
6. [Ablations and recovery](#6-run-all-50-ablations-and-recover-interrupted-work)
7. [Desktop evaluation, ONNX and reports](#7-evaluate-checkpoints-export-onnx-and-build-desktop-reports)
8. [Downloaded checkpoints](#8-use-downloaded-checkpoints-instead-of-retraining)
9. [Jetson evaluation and paired comparisons](#9-reproduce-jetson-hardware-evaluation)
10. [Archiving and GitHub publication](#10-archive-results-and-publish-the-code-repository)

## 1. What is reproduced

| Experiment | Variants | Datasets | Training seeds | Runs |
|---|---|---|---|---:|
| Primary comparison | `shared`, `conventional`, `original`, `context_moe`, `revised` | BDD100K, nuImages | 42–46 | 50 |
| Focused ablations | `no_context`, `no_context_routing`, `no_context_aux`, `no_specialization`, `decoupled` | BDD100K, nuImages | 42–46 | 50 |
| Jetson deployment | `conventional`, `revised` | BDD100K, nuImages | Checkpoint seed 42 | 4 configurations |

`revised` is the proposed CSA-GMoE. `original` retrains the historical model/objective on the same corrected, disjoint partitions as the other primary variants. The three-expert MoEs evaluate every expert; routing weights do not skip expert computation. Context labels supervise training but are not inference inputs.

The standard configuration uses ConvNeXt-V2 Tiny (`convnextv2_tiny.fcmae_ft_in1k`), pretrained initialization, batch size 32, FP16 AMP, AdamW, a maximum of 100 epochs and validation macro-F1 checkpoint selection with early stopping. See `configs/base.json` for the complete configuration. Two- and four-expert configurations are optional experiments and are outside the standard 100-run comparison.

| Dataset | Class order | Training | Validation | Test |
|---|---|---:|---:|---:|
| BDD100K | car, pedestrian, traffic sign | 62,877 | 6,986 | 10,000 |
| nuImages | car, pedestrian, traffic cone | 60,552 | 6,727 | 16,445 |

All train/validation/test intersections are empty. In particular, the third nuImages output is **traffic cone**, despite a legacy field name referring to a sign. These are image-level presence predictions, not bounding-box detection. The released `info.json` files record authoritative class order, context mappings and preprocessing.

```text
CSA-GMoE-GitHub/
├── README.md
├── requirements.txt
├── configs/
├── redesigned/                   # training, evaluation, export and reporting
├── scripts/                      # portable preparation and persistent workers
├── jetson/                       # standalone ONNX deployment runner
├── tests/
├── reference_sources/            # historical trainers used by equivalence tests
├── data/manifests/               # compressed portable labels and split membership
├── analysis/                     # compact paper asset generators
├── reference_results/            # small published summaries, not model weights
├── provenance/checkpoint_index.json
└── results/                      # generated locally; ignored by Git
```

Use Bash and run server commands from the repository root. Replace every `<...>` placeholder before running its command.

## 2. Set up the desktop/server environment

Use a Linux machine with an NVIDIA GPU for full training. CPU execution is supported for the small smoke check. The reference desktop environment used Python 3.9.25, PyTorch 2.8.0 with CUDA 12.8, torchvision 0.23.0, timm 1.0.28, scikit-learn 1.6.1, ONNX 1.19.1 and ONNX Runtime 1.19.2. A different stack can change numerical results.

If starting from a published repository:

```bash
git clone '<GITHUB_REPOSITORY_URL>' CSA-GMoE-GitHub
cd CSA-GMoE-GitHub
```

If using the prepared local folder or a source archive, enter that folder instead. Create an isolated environment with Python 3.9–3.12; use Python 3.9.25 when matching the recorded environment:

```bash
python3.9 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.8.0 torchvision==0.23.0 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip check
```


The pinned NumPy version does not target Python 3.13. If `python3.9` is unavailable, create the environment with an installed Python 3.10–3.12 interpreter and record that deviation. The local reference version is recorded in `provenance/desktop_environment.json`.

The CUDA wheel command follows the [official PyTorch 2.8 installation instructions](https://pytorch.org/get-started/previous-versions/). Select a compatible PyTorch 2.8/torchvision 0.23 CUDA build if the server cannot support CUDA 12.8. Keep PyTorch 2.8 for this implementation: the AMP gradient-handling code uses its gradient-norm APIs. Install `tmux` through the machine's package manager if it is unavailable.

```bash
nvidia-smi
command -v tmux
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export CUDA_DEVICE_ORDER=PCI_BUS_ID
python - <<'PY'
import sys, torch, torchvision, timm, onnx, onnxruntime
print('Python:', sys.version)
print('PyTorch:', torch.__version__, 'torchvision:', torchvision.__version__)
print('timm:', timm.__version__, 'ONNX:', onnx.__version__)
print('ORT:', onnxruntime.__version__, 'CUDA available:', torch.cuda.is_available())
for i in range(torch.cuda.device_count()):
    print('GPU', i, torch.cuda.get_device_name(i))
PY
mkdir -p results/environment
python -m pip freeze > results/environment/desktop-pip-freeze.txt
```

Full training requires `torch.cuda.is_available()` to be true. Choose idle GPU IDs from `nvidia-smi`. Desktop ONNX validation uses the CPU ONNX Runtime package; Jetson CUDA inference has its own environment below.

## 3. Obtain the datasets and prepare portable manifests

Acquire the images independently under the dataset providers' terms: [BDD100K download instructions](https://github.com/bdd100k/bdd100k/blob/master/doc/source/download.rst) and [nuImages](https://www.nuscenes.org/nuimages). Obtain the complete image archives needed by the released manifests, not a mini dataset. The manifests already contain the audited presence labels and context conversions; raw annotation processing is unnecessary for the standard reproduction.

Arrange your local data as follows, preserving original filenames:

```text
<BDD100K_IMAGE_ROOT>/
├── train/*.jpg
└── val/*.jpg

<NUIMAGES_IMAGE_ROOT>/
├── CAM_FRONT/*.jpg
├── CAM_BACK/*.jpg
└── ... other camera directories ...
```

The BDD100K root is its `images/100k` directory. The nuImages root is its `samples` directory. Set these variables in every new server shell used to launch experiments:

```bash
export BDD100K_ROOT='<BDD100K_IMAGE_ROOT>'
export NUIMAGES_ROOT='<NUIMAGES_IMAGE_ROOT>'
python scripts/prepare_manifests.py
python scripts/run_portable.py --image-root "$BDD100K_ROOT" \
  --check-manifest results/v1/manifests/bdd100k
python scripts/run_portable.py --image-root "$NUIMAGES_ROOT" \
  --check-manifest results/v1/manifests/nuimages
```

Preparation expands the tracked compressed manifests into `results/v1/manifests/{bdd100k,nuimages}/{train,val,test,info}.json`. The wrapper verifies split membership, labels, contexts, ordering and the portable-file hashes before resolving local paths. It retains the original path-sensitive partition identities through the documented bridge, allowing the released checkpoints to be evaluated without editing their provenance.

The `--check-manifest` result explicitly says `image_files_checked: false`: it validates metadata and path mapping, not the availability or contents of independently downloaded images. Check every referenced file before launching a long queue:

```bash
python - <<'PY'
import os
from pathlib import Path
from scripts.run_portable import portable_loader
for dataset, variable in [('bdd100k', 'BDD100K_ROOT'), ('nuimages', 'NUIMAGES_ROOT')]:
    _, splits = portable_loader(Path('results/v1/manifests') / dataset, os.environ[variable])
    missing = [row['path'] for rows in splits.values() for row in rows
               if not Path(row['path']).is_file()]
    print(dataset, 'missing files:', len(missing))
    if missing:
        raise SystemExit('\n'.join(missing[:10]))
PY
```

This file-presence check does not certify image pixels. Preserve archive checksums from the dataset provider when available. Do not edit or reshuffle prepared manifests after training starts. Use `scripts/run_portable.py` for all commands that load them; invoking those modules directly bypasses local root mapping.

## 4. Validate the implementation and optionally run a smoke check

```bash
python -m pytest -q tests
```

These tests cover model/loss behavior, historical source equivalence, AMP recovery, pack alignment and deployment telemetry. They do not launch the full experiment. A CUDA-specific test may be skipped on a CPU machine. The separate historical-checkpoint provenance audit is not a portable reproduction prerequisite.

The following optional check trains the small test backbone for three short epochs, exports ONNX and evaluates four test images. It uses local licensed images and downloads no pretrained weights:

```bash
export SMOKE_ROOT="results/smoke_$(date -u +%Y%m%dT%H%M%S)"
python scripts/run_portable.py --image-root "$BDD100K_ROOT" \
  --module redesigned.train -- \
  --dataset bdd100k --variant revised --seed 42 \
  --manifest results/v1/manifests/bdd100k \
  --output "$SMOKE_ROOT/bdd100k/revised/seed42" --device cpu --smoke
python scripts/run_portable.py --image-root "$BDD100K_ROOT" \
  --module redesigned.evaluate -- \
  --checkpoint "$SMOKE_ROOT/bdd100k/revised/seed42/checkpoints/best.pt" \
  --manifest results/v1/manifests/bdd100k \
  --output "$SMOKE_ROOT/bdd100k/revised/seed42/evaluation" \
  --device cpu --batch-size 2 --workers 0 --max-batches 2
```

Add `--production-smoke` to the training command to exercise the production ConvNeXt-V2 architecture with random initialization. Use a fresh output directory for that separate check. Smoke results are implementation checks and are excluded from normal scientific reports.

Before full training, download/cache the required pretrained backbone once in this same environment:

```bash
python - <<'PY'
import timm
m = timm.create_model('convnextv2_tiny.fcmae_ft_in1k', pretrained=True,
                      num_classes=0, global_pool='avg')
print('Feature dimensions:', m.num_features)
PY
```

Expect 768 feature dimensions. If the weights are not already cached, this step needs network access. Keep pretrained initialization enabled for the full comparison.

## 5. Run all 50 primary experiments in persistent tmux sessions

The launcher generates an immutable queue when it is absent and starts one serial worker per selected GPU. It uses the active Python environment, portable data roots and persistent `tmux` sessions. All artifacts are written under `results/v1/runs/`.

For one idle GPU numbered 0:

```bash
source .venv/bin/activate
export BDD100K_ROOT='<BDD100K_IMAGE_ROOT>'
export NUIMAGES_ROOT='<NUIMAGES_IMAGE_ROOT>'
export CUDA_DEVICE_ORDER=PCI_BUS_ID
bash scripts/run_experiments.sh primary 0
```

For three idle GPUs numbered 0, 1 and 2, use `bash scripts/run_experiments.sh primary 0 1 2` instead. Choose one launch command. The queue contains both datasets, five primary variants and seeds 42–46; the workers run assigned jobs serially.

Monitor and attach:

```bash
tmux ls
tail -f results/logs/csa_primary_gpu0.log
tmux attach -t csa_primary_gpu0
```

Stop `tail` with Ctrl+C before issuing the attach command. Detach from a worker by pressing Ctrl+B, releasing both keys, then pressing D. The worker continues when SSH disconnects or the laptop closes. Ctrl+C inside an attached worker stops that worker. Session names and log paths are printed by the launcher; finished sessions disappear while logs and artifacts remain.

After the workers finish, audit the queue:

```bash
python -m redesigned.jobs audit --queue results/v1/jobs/primary.json
```

The audit exits nonzero while jobs remain incomplete and writes `primary.json.audit.json`. Success means all 50 expected jobs have matching checkpoint, export and evaluation artifacts. A queue file or completion marker alone is not sufficient verification.

## 6. Run all 50 ablations and recover interrupted work

After the primary workers have finished and their GPUs are free, launch the ablation queue:

```bash
bash scripts/run_experiments.sh ablations 0
```

Use `bash scripts/run_experiments.sh ablations 0 1 2` instead for the same three-GPU allocation. This adds the remaining 50 runs. Do not run both suites on the same occupied GPUs.

```bash
tmux ls
tail -f results/logs/csa_ablations_gpu0.log
python -m redesigned.jobs audit --queue results/v1/jobs/ablations.json
```

Following an interrupted session or server restart, reactivate `.venv`, set the two dataset roots again and rerun the same launch command with the original queue. Completed jobs are skipped after verification. Incomplete training resumes from `checkpoints/last.pt` at an epoch boundary, replaying an interrupted epoch. Partial export/evaluation artifacts are preserved under `results/failed_artifacts/`. Locks prevent two workers from writing the same run. Reuse the original configuration and source; deliberate protocol changes belong in a fresh experiment directory.

A failed worker writes a sibling `seed<SEED>_FAILED.json` file. Inspect it and the worker log before retrying. FP16 loss-scale overflow can be recovered by the trainer through skipped updates and a reduced loss scale; persistent overflow, a nonfinite forward loss or an epoch without any successful update stops the run.

One completed run has this structure:

```text
results/v1/runs/bdd100k/revised/seed42/
├── config.json
├── provenance.json
├── split_audit.json
├── history.json
├── checkpoints/{best,last}.pt
├── onnx/                         # validated full graph and component exports
├── evaluation/
│   ├── predictions.npz
│   ├── metrics.json
│   ├── metadata.json
│   └── COMPLETED.json
├── COMPLETED.json
└── JOB_COMPLETED.json
```

For a single manual training run, choose a fresh output directory:

```bash
python scripts/run_portable.py --image-root "$BDD100K_ROOT" \
  --module redesigned.train -- \
  --dataset bdd100k --variant revised --seed 42 --config configs/base.json \
  --manifest results/v1/manifests/bdd100k \
  --output results/manual/bdd100k/revised/seed42 --device cuda:0
```

Add `--resume` to resume that exact manual run. Do not manually resume an output owned by an active queue worker. The queue launcher handles recovery of partial export/evaluation directories automatically.

## 7. Evaluate checkpoints, export ONNX and build desktop reports

The full workers already evaluate `best.pt` on the complete test split and export ONNX. For a separate evaluation, use a new output path:

```bash
export CHECKPOINT='results/v1/runs/bdd100k/revised/seed42/checkpoints/best.pt'
python scripts/run_portable.py --image-root "$BDD100K_ROOT" \
  --module redesigned.evaluate -- \
  --checkpoint "$CHECKPOINT" --manifest results/v1/manifests/bdd100k \
  --output results/reevaluation/bdd100k/revised/seed42 \
  --device cuda:0 --batch-size 32 --workers 4
```

Use the matching dataset manifest and local image root for each checkpoint. Leaving out `--max-batches` evaluates the full test set. Predictions use independent sigmoid probabilities and a 0.5 classification threshold. The evaluator verifies the checkpoint's partition identities against the manifest bridge.

Re-export a checkpoint to a fresh directory:

```bash
python -m redesigned.export --checkpoint "$CHECKPOINT" \
  --output results/reexport/bdd100k/revised/seed42
```

Export does not read dataset manifests and therefore needs no portable wrapper. A three-expert export contains `model.onnx`, `backbone.onnx`, `gate.onnx`, `expert_0.onnx` through `expert_2.onnx`, `fusion.onnx`, `manifest.json`, `parity_example.npz` and `COMPLETED.json`. Preserve the manifest and parity fixture with the full model. The full graph takes an RGB FP32 NCHW image tensor and emits `probabilities`, `routing` and `expert_probabilities`.

After both queues pass audit, generate figures and CSV summaries from your completed runs:

```bash
python -m redesigned.jobs audit --queue results/v1/jobs/primary.json
python -m redesigned.jobs audit --queue results/v1/jobs/ablations.json
python -m redesigned.report --root results/v1/runs --output results/v1/report
```

The report includes `runs.csv`, `seed_summary.csv`, `subgroups.csv` and PNG/PDF figures. Uncertainty across five independently trained seeds is sample standard deviation. A single seed has no across-seed SD. The report can summarize a partial root, so passing both audits is the completeness check for the full 100-run claim. It requires per-image `predictions.npz` archives; lightweight saved metric records alone do not replace those inputs.


For the compact desktop tables and routing figure used in the manuscript, run the supplied asset generator after both full queues and the report finish.

```bash
python analysis/build_desktop_assets.py --runs results/v1/runs \
  --report results/v1/report --output results/paper_desktop
```

`reference_results/` contains the original desktop seed summaries and paired Jetson summaries for inspection. It does not contain full prediction arrays or claim a new completed reproduction. `analysis/build_hardware_assets.py` can regenerate the hardware paper assets when given the separate full audited hardware evidence directory through `--audit`; that raw evidence is deliberately excluded from Git. Standard new measurements use the comparison workflow below.

## 8. Use downloaded checkpoints instead of retraining

`provenance/checkpoint_index.json` records identities and SHA-256 checksums for all 100 selected `best.pt` files and their ONNX components. **An index is not the checkpoint payload.** Obtain an author-published versioned deposit from `<CHECKPOINT_DEPOSIT_URL>` once available. A selected payload contains the four conventional/revised seed-42 models used on Jetson; a complete payload contains all 100 checkpoints. Dataset images remain separate.

Download and extract into an artifact directory outside the new training run tree. Verify the archive checksum supplied by the publisher before extracting, then verify its internal file checksum manifest:

```bash
mkdir -p artifacts/downloads
cd artifacts/downloads
# Place the published archive and its matching .sha256 file here.
sha256sum -c '<CHECKPOINT_ARCHIVE>.tar.gz.sha256'
tar -xzf '<CHECKPOINT_ARCHIVE>.tar.gz'
cd '<EXTRACTED_RELEASE_DIRECTORY>'
sha256sum -c SHA256SUMS
```

Return to the repository root and compare the downloaded checkpoint with its index entry. For example:

```bash
export CHECKPOINT='<PATH_TO_DOWNLOADED_BDD100K_REVISED_SEED42_BEST_PT>'
python - <<'PY'
import hashlib, json, os
from pathlib import Path
index = json.loads(Path('provenance/checkpoint_index.json').read_text())
entry = next(row for row in index['checkpoints']
             if (row['dataset'], row['variant'], row['seed']) == ('bdd100k', 'revised', 42))
h = hashlib.sha256()
with open(os.environ['CHECKPOINT'], 'rb') as handle:
    for block in iter(lambda: handle.read(1024 * 1024), b''):
        h.update(block)
assert h.hexdigest() == entry['checkpoint_sha256'], 'Checkpoint checksum mismatch'
print('Verified:', os.environ['CHECKPOINT'])
PY
```

Use that `$CHECKPOINT` in the evaluation and export commands above. Original checkpoint files may retain optimizer/scheduler state; preserve the supplied bytes when comparing hashes. Newly retrained checkpoints have new identities and are not expected to match historical hashes exactly.

For Jetson, use the matching complete ONNX bundle from the deposit or export it from the verified checkpoint. Downloaded metric-only evidence may omit desktop `predictions.npz`; regenerate the full desktop evaluation before attempting image-paired comparison with your Jetson results. Keep downloaded evidence separate from newly generated run directories so queue completeness refers to your actual reproduction.

## 9. Reproduce Jetson hardware evaluation

The recorded deployment condition uses the conventional and revised seed-42 models on both datasets, with 1,000 selected test images per dataset (`selection_seed=2026`). Accuracy uses all 1,000 images; timing cycles through the first 32 preloaded tensors. Run the complete `model.onnx`, retaining `probabilities`, `routing`, and `expert_probabilities`: every expert executes. Model weights, ONNX binaries, image packs, and saved predictions are separate artifacts, not supplied by this lightweight GitHub tree.

The measured environment was Orin Nano 8GB, L4T 39.2.1, Python 3.12.3, CUDA runtime 13.2.86, cuDNN 9.20.0.46, NumPy 1.26.4, and custom ARM64 ONNX Runtime `1.28.0+reachy.jp72.cu132.sm87`. TensorRT 10.16.2.10 was installed, but the measured provider was **CUDAExecutionProvider**, with TF32 disabled. The board used 15 W mode (index 0 on that installation), dynamic CPU/GPU clocks, and dynamic fan control. These are archived conditions, not a universal reinstall recipe. The wheel name does not establish the installed JetPack metapackage version.

### Prepare and transfer inputs on the workstation

Use the workstation Python environment and verified portable manifests described above. Replace the two local dataset paths and the SSH destination. Each pack needs about 575 MiB; each full ONNX model is about 168 MiB. The four matching ONNX bundles must already exist at the paths below, from the selected artifact deposit or your completed exports. For reproduction with the original checkpoints, verify their identities against the artifact index.

```bash
export BDD100K_ROOT='<BDD100K_IMAGE_ROOT>'
export NUIMAGES_ROOT='<NUIMAGES_IMAGE_ROOT>'
export JETSON_DEST='<JETSON_USER>@<JETSON_ADDRESS>'

for dataset in bdd100k nuimages; do
  python scripts/run_portable.py \
    --bdd100k-root "$BDD100K_ROOT" --nuimages-root "$NUIMAGES_ROOT" \
    --module redesigned.jetson_pack -- prepare \
    --manifest "results/v1/manifests/$dataset" \
    --output "results/reproduction_jetson/transfer/packs/$dataset" \
    --samples 1000 --selection-seed 2026
done

mkdir -p results/reproduction_jetson/transfer/jetson results/reproduction_jetson/transfer/scripts
cp jetson/run_onnx.py jetson/run_suite.sh results/reproduction_jetson/transfer/jetson/
cp scripts/verify_jetson_results.py results/reproduction_jetson/transfer/scripts/
for dataset in bdd100k nuimages; do
  for variant in conventional revised; do
    target="results/reproduction_jetson/transfer/models/$dataset/$variant/seed42"
    mkdir -p "$target"
    cp "results/v1/runs/$dataset/$variant/seed42/onnx/"{model.onnx,manifest.json,parity_example.npz} "$target/"
  done
done
rsync -avh --progress results/reproduction_jetson/transfer/ \
  "$JETSON_DEST:~/csa_jetson/"
```

Use a fresh transfer directory and a fresh board workspace for each experiment. Pack preparation refuses to overwrite a previous pack. Matching model/pack hashes, class order, preprocessing, and source partition identity are checked by the runner. The Jetson needs only the prepared tensors and ONNX bundles; PyTorch, timm, and raw datasets stay on the workstation.

### Inspect the Jetson and select its runtime

On the Jetson, activate an existing compatible GPU environment, or create a separate environment using the venv package matching the installed Python. A new environment needs NumPy and an **ARM64 GPU ONNX Runtime wheel compatible with that board's Python, CUDA, and cuDNN**. For the exact archived Python/CUDA/SM87 stack, the recorded wheel filename was `onnxruntime_gpu-1.28.0+reachy.jp72.cu132.sm87-cp312-cp312-linux_aarch64.whl`. The recorded wheel is published in the [NVIDIA-AI-IOT release](https://github.com/NVIDIA-AI-IOT/reachy-mini-jetson-assistant/releases/tag/native-jp72-cu132-py312-sm87-r1), which also provides checksums and dependency evidence. That release targets CPython 3.12, Orin SM87 and CUDA 13.2, not JetPack 6 or another Python ABI. Obtain the compatible wheel and verify its publisher checksum; do not install the desktop requirements file on the board or substitute a CPU-only ONNX Runtime package.

For the matching reference stack only, download the recorded wheel. For another stack, use its compatible GPU build instead.

```bash
mkdir -p ~/jetson_wheels
wget --no-clobber --directory-prefix="$HOME/jetson_wheels" \
  'https://github.com/NVIDIA-AI-IOT/reachy-mini-jetson-assistant/releases/download/native-jp72-cu132-py312-sm87-r1/onnxruntime_gpu-1.28.0+reachy.jp72.cu132.sm87-cp312-cp312-linux_aarch64.whl'
```

```bash
# Optional new environment; install the matching OS venv package first if needed.
python3 -m venv --system-site-packages ~/csa_jetson_env
source ~/csa_jetson_env/bin/activate
JETSON_ORT_WHEEL='<PATH_TO_COMPATIBLE_ARM64_GPU_WHEEL>'
python -m pip install 'numpy==1.26.4' "$JETSON_ORT_WHEEL"
python -m pip check
```

The NumPy pin above matches the archived environment; assess compatibility before using it on another stack. Record the actual board configuration without changing it. Use a fresh `environment` directory when repeating a run.

```bash
cd ~/csa_jetson
mkdir -p environment
{
  date -u
  tr '\0' '\n' </proc/device-tree/model
  uname -a
  cat /etc/os-release /etc/nv_tegra_release
  dpkg-query -W nvidia-l4t-core nvidia-jetpack
  dpkg-query -W '*nvinfer*' 'cuda-cudart-*' 'libcudnn*'
  python --version
  python -m pip show numpy onnxruntime-gpu
} >environment/software.txt 2>&1
sudo nvpmodel -q --verbose >environment/power_mode.txt 2>&1
sudo jetson_clocks --show >environment/clocks.txt 2>&1
python -m pip freeze >environment/pip-freeze.txt
python - <<'PY'
import numpy as np
import onnxruntime as ort
print('NumPy:', np.__version__, 'ORT:', ort.__version__)
print('Providers:', ort.get_available_providers())
assert 'CUDAExecutionProvider' in ort.get_available_providers()
PY
```

Inspect these records and maintain one supported power mode, cooling configuration, display state, and peripheral configuration throughout. Power-mode indices vary; do not assume index 0 means 15 W on another board. The recorded experiment did not use a command to lock all clocks at maximum. Avoid simultaneous GPU workloads.

### Validate the measured runner, then benchmark

`jetson/run_onnx.py` in this GitHub package preserves the returned board script byte for byte. It accepts both two-field and three-field `tegrastats` records and uses the first/current reading. The original server helper accepted only two fields; do not replace this packaged runner with that older copy. The packaged `run_suite.sh` calls the corrected runner; the explicit commands below make the four conditions visible. The measured file's SHA-256 is `73ba12dcc8d5da2f9c333c32f4695d214d801ffb3e8ac86963d16ae364081f24`.

```bash
python - <<'PY'
import hashlib
from pathlib import Path
from jetson.run_onnx import parse_power
assert hashlib.sha256(Path('jetson/run_onnx.py').read_bytes()).hexdigest() == '73ba12dcc8d5da2f9c333c32f4695d214d801ffb3e8ac86963d16ae364081f24'
assert parse_power('VDD_IN 5000mW/4900mW', 'VDD_IN') == 5.0
assert parse_power('VDD_IN 8924mW/8500mW/9000mW', 'VDD_IN') == 8.924
PY
# timeout status 124 is expected after five seconds.
timeout 5s tegrastats --interval 100 >environment/telemetry_preflight.log
python - <<'PY'
from pathlib import Path
from jetson.run_onnx import parse_power
lines = Path('environment/telemetry_preflight.log').read_text().splitlines()
readings = [parse_power(line, 'VDD_IN') for line in lines if 'VDD_IN' in line]
assert readings and all(value is not None for value in readings)
print('Valid telemetry readings:', len(readings))
PY

export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python -u jetson/run_onnx.py \
  --bundle models/bdd100k/revised/seed42 --pack packs/bdd100k \
  --output results/validation/bdd100k/revised/seed42 \
  --provider CUDAExecutionProvider --skip-benchmark
python - <<'PY'
import json
from pathlib import Path
m = json.loads(Path('results/validation/bdd100k/revised/seed42/metadata.json').read_text())
assert m['fixture_parity']['passed']
assert m['precision_policy']['cuda_use_tf32_effective'] == '0'
assert m['profile_audit']['provider_node_event_counts'].get('CUDAExecutionProvider', 0) > 0
print(m['profile_audit'])
PY
python scripts/verify_jetson_results.py \
  --single results/validation/bdd100k/revised/seed42 --accuracy-only

for dataset in bdd100k nuimages; do
  for variant in conventional revised; do
    python -u jetson/run_onnx.py \
      --bundle "models/$dataset/$variant/seed42" --pack "packs/$dataset" \
      --output "results/fp32/$dataset/$variant/seed42" \
      --provider CUDAExecutionProvider \
      --idle-seconds 30 --warmup-seconds 30 --duration 60 --repeats 3 \
      --power-rail VDD_IN --power-interval-ms 100 || exit 1
  done
done
python scripts/verify_jetson_results.py --root results/fp32
```

For a persistent board session, start `tmux new -s csa_jetson`, activate the same environment, enter `~/csa_jetson`, and run the benchmark loop there. Detach with Ctrl+B then D; reattach with `tmux attach -t csa_jetson`.

The verifier rejects missing or mismatched hashes, failed fixture parity, an incorrect provider or TF32 mode, and invalid or inconsistent benchmark values. It checks recorded telemetry arithmetic, not the physical calibration of the sensor. Keep every completed output and inspect any partial output before retrying with a fresh path. Each run writes predictions, metadata, a profiling trace, three latency arrays, raw power logs, sampled power CSV, benchmark CSV/JSON, and a completion marker. Check each model's fixture result, effective TF32 setting, provider audit, completion hashes, and three valid power-integrated repetitions. The runner records fixture failure without automatically rejecting the run, so explicitly inspect `fixture_parity.passed`. Available CUDA providers and a completion marker alone do not certify the full experiment. The provider audit covers a prepared image and the export fixture; disclose observed CPU operations. The recorded four audits contained CUDA node events only.

Each repeat measures 30 seconds of model-loaded idle, 30 seconds of warmup, and at least 60 seconds of active inference, for at least 24 minutes across four models and three repeats, plus accuracy/setup. Batch size is one, FP32 input/output, and CUDA `use_tf32=0` is requested by the code (requires ORT >=1.18). Host latency includes synchronous runtime dispatch, transfers, and returned outputs; it excludes JPEG decoding, preprocessing, and session construction. `VDD_IN` measures module power/energy, excluding the carrier, SSD, peripherals, and wall-plug losses. Sensor timestamps are host receipt times. Review raw logs for thermal/frequency changes and telemetry gaps.

TensorRT, FP16, alternate power modes, or a stripped output graph are separate conditions requiring fresh validation. The optional TensorRT provider does not control internal TF32 in this runner. Archived desktop PyTorch latency has a different execution scope and cannot establish a controlled desktop-to-Jetson speedup.

### Return results and compare matching predictions

On the workstation, use a fresh destination:

```bash
rsync -avh --progress "$JETSON_DEST:~/csa_jetson/results/" \
  results/reproduction_jetson/received/
rsync -avh "$JETSON_DEST:~/csa_jetson/environment/" \
  results/reproduction_jetson/received/environment/
```

The comparison requires a completed desktop test evaluation for the same checkpoint, including `predictions.npz`, `metadata.json`, and `COMPLETED.json`, plus its sibling `onnx/manifest.json`. These prediction artifacts are not in the lightweight GitHub tree. Training/evaluating/exporting into `results/v1/runs/...` as described above supplies this layout; downloading weights alone does not. If evaluating downloaded checkpoints separately, preserve the same `RUN/evaluation` and `RUN/onnx` sibling layout and change `--reference` accordingly. Never compare a new checkpoint to saved predictions from another checkpoint.

```bash
for dataset in bdd100k nuimages; do
  for variant in conventional revised; do
    python -m redesigned.jetson_pack compare \
      --reference "results/v1/runs/$dataset/$variant/seed42/evaluation" \
      --hardware "results/reproduction_jetson/received/fp32/$dataset/$variant/seed42" \
      --pack "results/reproduction_jetson/transfer/packs/$dataset" \
      --output "results/reproduction_jetson/comparisons/$dataset/$variant/seed42"
  done
done
```

This aligns identical image IDs, labels, contexts, and checkpoint identities, then computes scientific metrics and probability differences from saved outputs. A passed export fixture is only an initial check; inspect real-image metrics too. The recorded deployment comparison preserved threshold-0.5 decisions but did not preserve all ranking metrics, so do not assume bitwise or metric equivalence.



### Summarize comparable metrics and energy

```bash
python scripts/summarize_jetson_comparisons.py \
  --root results/reproduction_jetson/comparisons \
  --output results/reproduction_jetson/paired_metrics.csv
```

The output gives the absolute difference, percentage-point change where appropriate, and `100 * (Jetson - desktop) / desktop`. A zero desktop denominator produces an undefined relative change. For example, revised BDD100K mAP in the recorded subset changed from 0.884009 to 0.877852, which is about -0.6157 percentage points or -0.6965% relative. Its thresholded predictions and macro F1 did not change. Compare matched subsets and checkpoint identities, not a Jetson seed-42 subset against five-seed full-test means.

| Metric | Purpose and measurement boundary |
|---|---|
| Macro F1 and label agreement | Check thresholded predictions at 0.5 on identical images |
| mAP | Check score ranking; preserved decisions do not guarantee preserved ranking |
| Normalized routing entropy | Mean per-image gate entropy divided by log(number of experts) |
| Classwise ECE | Optional probability-calibration comparison using the same bins |
| Mean and p95 host latency | Synchronous batch-one ONNX calls including transfers and returned outputs |
| Throughput | Completed images divided by the same active measurement duration |
| Idle and active module power | Mean VDD_IN watts over the defined idle and active intervals |
| Total module energy per image | Integral of active module power divided by completed images |
| Incremental energy per image | Active energy minus idle power times active duration, divided by completed images |

`benchmark.json` contains each of the three measurements and their summary; `benchmark.csv`, the latency arrays and the raw power logs retain the evidence. Energy uses trapezoidal integration with interpolated interval boundaries. Total and idle-subtracted energy must both be reported because changes in the idle baseline can reverse model comparisons. Mean GPU-only compute time and whole-system wall energy are not measured by this protocol. Do not rename host latency as GPU compute time or module energy as whole-board energy.

For the archived experiment all four paired F1 differences were zero, while one revised BDD100K mAP comparison showed the decrease above. Newly retrained weights need not reproduce those exact scores or hashes. Near-uniform routing does not establish useful expert specialization, and dense routing does not reduce the number of executed experts.

## 10. Archive results and publish the code repository

Keep dataset images, image packs, checkpoints, ONNX binaries, raw outputs and environment caches out of ordinary Git commits. Retain complete run directories in local/shared storage and publish permitted model artifacts in a separate versioned deposit with checksums. Keep compact metrics, configuration/provenance and checkpoint indexes alongside the source when useful. Checkpoint and ONNX storage can reach tens of gigabytes for all 100 runs; plan additional space for per-image prediction archives and image packs.

For a completed reproduction, create an archive outside the directory being archived:

```bash
mkdir -p artifacts/archives
tar -czf artifacts/archives/csa_gmoe_reproduction.tar.gz \
  results/v1 results/environment
sha256sum artifacts/archives/csa_gmoe_reproduction.tar.gz \
  > artifacts/archives/csa_gmoe_reproduction.tar.gz.sha256
```

Use a new filename for each version; preserve original artifacts and failed-run records needed for audit. Record the code commit, resolved configurations, split identities, environment, model hashes and hardware measurement conditions with each deposit. Publish dataset-derived image tensors only when redistribution is permitted by the applicable dataset terms.

To publish the prepared source folder into a new empty GitHub repository, first create that repository in your account. From this folder:

```bash
git init
git branch -M main
python scripts/check_repository.py
git add .
python scripts/check_repository.py --staged
git status --short
git diff --cached --stat
```

The checker applies a conservative 5 MiB per-file project budget and rejects staged model binaries and common credential patterns. It is not a complete secret scanner. Inspect the staged list before committing. It should contain code, documentation, compressed manifests and small provenance/evidence files; generated `results/`, `artifacts/`, environments, images, `.pt` and `.onnx` files should be excluded by `.gitignore`. Check that no personal paths, access tokens or dataset archives are staged. Then publish the reviewed source:

```bash
git commit -m "Add CSA-GMoE reproducibility code and portable manifests"
git remote add origin '<GITHUB_REPOSITORY_URL>'
git push -u origin main
```

For an existing checkout, reuse its repository and remote rather than initializing a nested repository. After the code and artifact deposit have public, versioned locations, replace the placeholders in this README and the manuscript with those actual links. Select the repository licence and update `CITATION.cff` before publication. This package does not assign a licence on the authors’ behalf. See `NOTICE.md` for source provenance and separate dataset/model terms.
