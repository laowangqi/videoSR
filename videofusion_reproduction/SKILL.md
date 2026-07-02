---
name: videofusion-reproduction
description: Reproduce the CVPR 2026 paper "VideoFusion: A Spatio-Temporal Collaborative Network for Multi-modal Video Fusion" from a local workspace containing the paper PDF, official source code, M3SVD data, and optionally pretrained weights. Build an isolated conda environment named videofusion, audit paper-code-data consistency, run staged smoke tests, inference, training, evaluation, and produce evidence-backed reproduction reports.
---

# VideoFusion Reproduction Skill

## 1. Mission

Reproduce the local VideoFusion paper and official implementation as faithfully and transparently as the available code, data, checkpoints, hardware, and metric implementations permit.

The workspace is expected to already contain:

- the VideoFusion paper PDF;
- the official or author-provided VideoFusion source code;
- the M3SVD dataset;
- optionally pretrained weights and prior experiment outputs.

Do not begin by downloading another copy. Discover and use the local assets first.

The required conda environment name is exactly:

```bash
videofusion
```

The reproduction must distinguish:

1. **Code-faithful reproduction**: execute the current local official implementation with only compatibility fixes.
2. **Paper-faithful reproduction**: create separate configurations matching the paper settings.
3. **Numerical reproduction**: compare locally obtained metrics with the paper without concealing discrepancies.

Never silently mix these three modes.

---

## 2. Primary references and precedence

Use the following evidence order:

1. Local source code and local YAML files for what is actually executable.
2. Local paper PDF for claimed architecture, losses, training settings, datasets, and target results.
3. Local README and comments for intended commands and directory layouts.
4. Official project page only when a required detail is absent locally.

When paper, README, YAML, and implementation disagree:

- do not choose silently;
- record the discrepancy in `reproduction/07_discrepancies.md`;
- preserve the original files;
- create separate code-faithful and paper-faithful configs;
- state which setting was used in every run.

Official project URL recorded by the paper:

```text
https://github.com/Linfeng-Tang/VideoFusion
```

---

## 3. Non-negotiable safety rules

- Do not delete, rename, move, or rewrite the original dataset.
- Do not overwrite the original paper, source files, YAML files, requirements file, checkpoints, or results.
- Put new work under `reproduction/`, `tools/repro/`, and `options/repro/`.
- Use symlinks or generated index files for subsets; do not duplicate the full dataset.
- Do not run a full multi-hour training job before all smoke tests pass.
- Do not install packages into `base`.
- Do not create another environment name. Use `videofusion`.
- Do not run `pip install -r requirements.txt` blindly.
- Do not claim success merely because the program starts.
- Do not claim paper-level numerical reproduction unless the split, checkpoint/training, preprocessing, metric implementation, and output table are documented.
- Never invent missing metrics, weights, dataset splits, or paper settings.
- Preserve all terminal commands and important outputs in logs.
- Prefer minimal compatibility patches. Every patch must be documented with file, reason, and behavioral impact.
- Before a destructive or expensive action, show the exact command and expected impact.

---

## 4. Paper facts that must be checked against local code

Read the local PDF directly and verify these items rather than trusting this summary.

### 4.1 Dataset

The paper describes M3SVD as:

- 220 synchronized and spatially registered infrared-visible videos;
- 153,797 aligned frames;
- registered resolution of 640 x 480;
- 30 FPS;
- 200 videos used for training and 20 for evaluation in the reported setup;
- clean/enhanced and degraded inputs, including visible blur and infrared stripe noise.

The commonly used modality folders are:

```text
infrared_Enhance
visible_Enhance
infrared_noise
visible_Blur
```

Do not assume the local split names. Discover whether the workspace uses `train`, `val`, `test`, or another organization.

### 4.2 Model

The paper describes:

- infrared and visible video inputs;
- shallow temporal extraction with 3D convolution;
- cross-modal differential reinforcement, CmDRM;
- complete modality-guided fusion, CMGF;
- bi-temporal co-attention, BiCAM;
- transformer-based enhancement;
- modality unmixing;
- fusion, infrared-restoration, and visible-restoration outputs.

Map these claims to the implementation. In the current official naming, likely mappings include:

```text
CmDRM  -> CrossModalityDiffEnhance + CrossModalAggregation
CMGF   -> FusionModule
BiCAM  -> CoAttentionModule / StackedCoAttention
Unmix  -> VideoDecomposition
Model  -> VideoFusion_Trans
```

Verify these mappings from the local code and include file and line references in the report.

### 4.3 Paper training settings

The paper reports approximately:

```text
training frames T: 7
testing frames T: 25
blocks [N1, N2, N3]: [2, 2, 4]
channels [C1, C2, C3]: [32, 64, 128]
optimizer: AdamW
betas: [0.9, 0.999]
initial learning rate: 1e-4
minimum/final learning rate: 1e-5
epochs: 20
lambda_grad: 1
lambda_sf: 10
lambda_int: 15
lambda_color: 100
lambda_var: 100
visible degradation: Gaussian blur, kernel 15, sigma in [0.9, 2.1]
infrared degradation: physics-inspired stripe noise
```

The current local YAML may differ. Expected discrepancies to explicitly check include:

- training `num_frame`;
- validation and test `num_frame`;
- 10 versus 20 epochs;
- scheduler minimum learning rate;
- one-channel infrared in the paper versus three-channel tensors expected by code;
- loss weights implemented inside loss classes versus exposed in YAML;
- extra losses present in code but not emphasized by the paper;
- commented-out augmentation despite enabled YAML flags;
- platform-specific backslashes in checkpoint paths.

Do not modify anything merely because it differs. Diagnose first.

### 4.4 Paper metrics

The reported main metrics are:

```text
EN, MI, SD, SSIM, VIF, flowD
```

Search the local workspace for the exact author implementations. Do not substitute an arbitrary implementation while calling the result paper-comparable.

If `flowD` or another metric implementation is absent:

- mark exact numerical reproduction as blocked for that metric;
- search other local folders first;
- implement a clearly labeled non-author reference version only when useful;
- report it separately and never merge it into the paper-comparable table.

Reference values to compare against, not hard-coded pass criteria:

```text
M3SVD degraded:
EN 7.167, MI 4.008, SD 52.465, SSIM 0.632, VIF 0.526, flowD 3.294

M3SVD normal:
EN 7.199, MI 4.191, SD 53.375, SSIM 0.646, VIF 0.605, flowD 3.494

Efficiency reference:
6.743 M parameters, 267.78 G FLOPs, 0.067 s on the paper hardware/setup
```

---

## 5. Required output layout

Create this structure without disturbing original assets:

```text
reproduction/
├── 00_inventory.md
├── 01_environment.md
├── 02_data_audit.md
├── 03_paper_code_alignment.md
├── 04_smoke_test.md
├── 05_inference.md
├── 06_training.md
├── 07_discrepancies.md
├── 08_evaluation.md
├── 09_final_report.md
├── commands.sh
├── environment/
│   ├── conda-environment.yml
│   ├── pip-freeze.txt
│   ├── pip-check.txt
│   └── system-info.txt
├── configs/
├── logs/
├── metrics/
├── results/
│   ├── smoke/
│   ├── inference/
│   └── full/
└── artifacts/

tools/repro/
├── locate_assets.py
├── audit_m3svd.py
├── probe_dataset.py
├── probe_model.py
├── probe_losses.py
├── evaluate_fusion.py
├── compare_with_paper.py
└── make_video.py

options/repro/
├── train_smoke.yml
├── train_code_faithful.yml
├── train_paper_faithful.yml
├── test_code_faithful.yml
└── test_paper_faithful.yml
```

Create only files that are useful for the discovered repository. Keep this logical structure even when exact filenames need adaptation.

---

## 6. Stage A - Inventory before modification

### 6.1 Locate assets

From the workspace root, locate:

- paper PDFs whose names or contents include `VideoFusion`;
- code roots containing `train.py`, `test.py`, `basicsr/`, and `options/`;
- M3SVD roots containing the modality directories;
- `.pth`, `.pt`, `.ckpt`, or saved training states;
- existing conda environments;
- GPU, CUDA driver, disk, RAM, and CPU information.

Do not infer paths from filenames alone. Confirm with filesystem inspection.

Suggested commands:

```bash
pwd
find . -maxdepth 4 -type f \( -iname '*videofusion*.pdf' -o -iname '*.pth' -o -iname '*.pt' -o -iname '*.ckpt' \) | sort
find . -maxdepth 5 -type d \( -name 'infrared_Enhance' -o -name 'visible_Enhance' -o -name 'infrared_noise' -o -name 'visible_Blur' \) | sort
find . -maxdepth 4 -type f \( -name 'train.py' -o -name 'test.py' -o -name 'train_VideoFusion.yml' -o -name 'test_VideoFusion.yml' \) | sort
nvidia-smi || true
df -h
free -h || true
```

Record:

- resolved paper path;
- resolved code root;
- resolved data root and split layout;
- checkpoint paths;
- Git commit and dirty state when `.git` exists;
- file counts and disk sizes;
- ambiguities or missing assets.

Write `reproduction/00_inventory.md` before installing packages or editing configs.

### 6.2 Create a command ledger

Append every meaningful command to:

```text
reproduction/commands.sh
```

Use comments to separate stages. Do not store secrets or access tokens.

---

## 7. Stage B - Create the required environment

### 7.1 Create or validate `videofusion`

Use Python 3.9 unless the local project explicitly proves another version is required.

```bash
source "$(conda info --base)/etc/profile.d/conda.sh"

if conda env list | awk '{print $1}' | grep -qx videofusion; then
  echo "Environment videofusion already exists; validating it instead of recreating."
else
  conda create -n videofusion python=3.9 -y
fi

conda run -n videofusion python --version
conda run -n videofusion python -m pip --version
```

Never install dependencies into `base`.

Use `conda run -n videofusion ...` in scripts so execution does not depend on an interactive shell.

### 7.2 Do not blindly install the original requirements

Audit `requirements.txt` first.

The official repository has historically included potentially brittle entries such as:

- an editable SSH dependency pointing to another repository while naming the package `basicsr`;
- a CUDA-version-specific CuPy wheel;
- old or mutually sensitive `mmcv`, `mmcls`, `timm`, `triton`, Pillow, and PyTorch combinations;
- no single universally correct PyTorch wheel for every installed driver.

Required process:

1. Preserve the original `requirements.txt`.
2. Run an import scan over the local project.
3. Create `reproduction/environment/requirements.repro.txt`.
4. Explain every removed, replaced, or newly pinned dependency.
5. Install a PyTorch build compatible with the actual machine.
6. Prefer the vendored local `basicsr/` over installing an unrelated package with the same name.
7. Install only packages required by the executed path before adding optional packages.
8. Run `pip check`.
9. Run import smoke tests.

Do not remove a dependency merely because it looks old. Confirm whether the local code imports it.

Example validation:

```bash
conda run -n videofusion python - <<'PY'
import sys
print(sys.version)
import torch
print("torch", torch.__version__)
print("cuda build", torch.version.cuda)
print("cuda available", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu", torch.cuda.get_device_name(0))
PY

conda run -n videofusion python -m pip check
```

Set the local code root explicitly when needed:

```bash
export PYTHONPATH="$CODE_ROOT:${PYTHONPATH:-}"
```

### 7.3 Freeze the environment

After successful smoke imports, save:

```bash
conda env export -n videofusion > reproduction/environment/conda-environment.yml
conda run -n videofusion python -m pip freeze > reproduction/environment/pip-freeze.txt
conda run -n videofusion python -m pip check > reproduction/environment/pip-check.txt 2>&1 || true
```

Record CUDA driver, PyTorch CUDA build, GPU model, and whether custom CUDA extensions are used.

Write `reproduction/01_environment.md`.

---

## 8. Stage C - Data audit

Create `tools/repro/audit_m3svd.py`.

It must inspect all discovered splits and produce both human-readable Markdown and machine-readable JSON or CSV.

For every sequence and each of the four modalities, verify:

- corresponding sequence directory exists;
- natural-sorted frame counts match;
- frame filenames match exactly, or record the mapping rule;
- frames decode successfully;
- width, height, dtype, and channel count;
- grayscale versus replicated three-channel infrared;
- no zero-byte or obviously corrupt files;
- sequence length supports requested temporal windows;
- total videos and frame counts;
- train/validation/test overlap;
- whether clean and degraded pairs are truly paired.

Generate:

```text
reproduction/02_data_audit.md
reproduction/metrics/data_audit.json
reproduction/metrics/data_audit.csv
```

The audit must fail loudly for mismatched modalities rather than allowing Python `zip(...)` to silently truncate unequal lists.

### 8.1 Tensor probe

Use the real dataloader to load one sample and record:

```text
lq_ir shape/range
lq_vi shape/range
gt_ir shape/range
gt_vi shape/range
key/folder
```

Explicitly check the paper's one-channel infrared description against the implementation's expected `in_channels`.

Do not silently repeat channels or convert color space. If an adaptation is required, make it a named compatibility mode and document it.

---

## 9. Stage D - Paper-to-code alignment report

Create `reproduction/03_paper_code_alignment.md`.

Include a table with:

```text
Paper component | Equation/section | Code class/function | File | Input/output shape | Status | Notes
```

At minimum map:

- Conv3D shallow temporal extraction;
- CmDRM;
- adaptive contribution weighting plus channel/spatial attention;
- CMGF;
- BiCAM and boundary-frame handling;
- stacked BiCAM count at each scale;
- transformer enhancement;
- modality unmixing;
- three decoders;
- intensity, gradient, color, scene-fidelity, and temporal-variation losses;
- optimizer, scheduler, epochs, frame windows, crop size, and channels.

Also inspect implementation risks:

- wrong variable names;
- missing YAML keys;
- path separator problems;
- undefined tensors;
- silent `zip` truncation;
- sequence chunk dropping;
- mismatch between comments and behavior;
- weights embedded in Python rather than YAML;
- external package shadowing of local `basicsr`;
- training and test config divergence.

A suspected issue is not a confirmed bug until reproduced by a test. Label each item:

```text
confirmed
not triggered
paper-code difference
environment compatibility
unknown
```

---

## 10. Stage E - Minimal smoke tests

All of the following must pass before full inference or training.

### 10.1 Import and registry test

Verify imports for:

- local `basicsr`;
- `VideoFusion_Trans`;
- `VideoFusionModel`;
- dataset classes;
- loss classes;
- YAML parser and registries.

Print the actual imported `basicsr.__file__` to prove the local package is used.

### 10.2 Synthetic model forward

Create `tools/repro/probe_model.py`.

Use a small valid tensor, for example:

```text
B=1, T=3 or 7, C=3, H=64, W=64
```

Use spatial dimensions compatible with both downsampling stages.

Check that outputs include:

```text
fusion, ir, vi
```

and have shape:

```text
[B, T, 3, H, W]
```

Check:

- finite values;
- output range after `tanh`;
- parameter count;
- peak GPU memory;
- forward time after warm-up.

### 10.3 Real-data forward

Run one audited sample through the model with random initialization and, when available, the local pretrained checkpoint.

Do not interpret random-weight images as successful fusion. This stage only validates the data and tensor path.

### 10.4 Loss and backward test

Create `tools/repro/probe_losses.py`.

Check:

- fusion loss components;
- scene-fidelity/reconstruction losses;
- temporal consistency losses for fusion, IR, and VI;
- finite total loss;
- successful backward pass;
- finite gradients;
- optimizer step;
- checkpoint save and reload.

### 10.5 Required report

Write `reproduction/04_smoke_test.md` with:

- exact commands;
- pass/fail table;
- tensor shapes;
- parameter count;
- runtime and memory;
- tracebacks and applied fixes;
- proof of checkpoint reload.

Do not proceed while any required smoke test is failing.

---

## 11. Stage F - Reproduction configs

Never edit the original YAML in place.

### 11.1 Code-faithful configs

Copy the local official train and test YAMLs to:

```text
options/repro/train_code_faithful.yml
options/repro/test_code_faithful.yml
```

Change only:

- local dataset paths;
- local checkpoint path;
- output/log directories;
- GPU count and launcher settings required by available hardware;
- platform-neutral path separators;
- settings required to fix a confirmed execution bug.

Document every change.

### 11.2 Paper-faithful configs

Create:

```text
options/repro/train_paper_faithful.yml
options/repro/test_paper_faithful.yml
```

Match the paper where supported:

```text
train T = 7
test T = 25
channels = [32, 64, 128]
blocks = [2, 2, 4]
AdamW, lr = 1e-4
cosine minimum/final lr = 1e-5
epochs = 20
loss weights as reported by the paper
```

When the code cannot express a paper setting through YAML:

- expose it through a minimal, backward-compatible config option;
- default to current official behavior;
- add a unit or smoke test;
- document the patch;
- never hard-code a new behavior without a config switch.

### 11.3 Smoke config

Create `options/repro/train_smoke.yml`.

It must use:

- one GPU;
- one or two short sequences through symlinks or an index;
- a small but valid crop;
- a short temporal window;
- enough iterations to test optimization and checkpointing;
- separate output paths;
- no overwrite of official checkpoints.

The smoke run must finish quickly and is not a numerical experiment.

---

## 12. Stage G - Pretrained inference

When a local checkpoint exists:

1. Inspect its keys.
2. Confirm whether weights are under `params`, `params_ema`, or a raw state dict.
3. Confirm strict-load behavior.
4. Record missing and unexpected keys.
5. Run one short audited clip.
6. Run the intended test split only after the short clip passes.

Save:

```text
reproduction/results/inference/<sequence>/fusion/*.png
reproduction/results/inference/<sequence>/ir_restored/*.png
reproduction/results/inference/<sequence>/vi_restored/*.png
reproduction/results/inference/<sequence>/preview.mp4
```

Verify:

- output frame count;
- temporal order;
- image size;
- value range;
- no NaNs;
- no accidental BGR/RGB swap;
- no dropped final frames without documentation;
- deterministic results when rerun with the same checkpoint and config.

Write `reproduction/05_inference.md`.

If no checkpoint exists, state that pretrained inference is unavailable and continue with smoke training. Do not pretend random initialization reproduces the paper.

---

## 13. Stage H - Training

### 13.1 Smoke training

Run the smoke config first.

Required evidence:

- data batch loads;
- all three outputs are produced;
- losses are finite;
- loss is logged by component;
- backward and optimizer step complete;
- checkpoint and state files are written;
- resume works;
- validation or sample inference runs;
- no original file is overwritten.

### 13.2 Full training decision

After smoke success:

- estimate GPU memory and wall-clock cost from measured throughput;
- select single-GPU or DDP according to available hardware;
- use exact commands supported by the local `train.py`;
- use the paper-faithful config for the primary reproduction;
- optionally run code-faithful training as a controlled comparison;
- enable periodic checkpoints and safe resume;
- preserve random seed, sampler seed, and config snapshot.

Typical official multi-GPU form, subject to local CLI verification:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
conda run -n videofusion \
torchrun --nproc_per_node=4 --master_port=7542 \
train.py -opt options/repro/train_paper_faithful.yml --launcher pytorch
```

For one GPU, inspect the local CLI and use its supported non-DDP form. Do not guess launcher arguments.

Write `reproduction/06_training.md` with:

- config hash;
- environment hash;
- dataset audit hash;
- seed;
- GPU count;
- start/end time;
- best/latest checkpoints;
- learning-rate trace;
- component loss traces;
- validation results;
- interruptions and resume events.

---

## 14. Stage I - Evaluation

### 14.1 Metric provenance

For every metric, record:

```text
metric name
implementation file
source/provenance
input color space
normalization
range
per-frame or per-video reduction
border handling
temporal window
dependency versions
```

Evaluation must include the paper's metrics when exact implementations are locally available:

```text
EN, MI, SD, SSIM, VIF, flowD
```

### 14.2 Output tables

Generate:

```text
reproduction/metrics/per_frame.csv
reproduction/metrics/per_video.csv
reproduction/metrics/summary.csv
reproduction/metrics/paper_comparison.csv
reproduction/08_evaluation.md
```

The comparison table must include:

```text
metric | paper value | local value | absolute delta | relative delta | comparable? | reason
```

Keep degraded and normal scenarios separate.

Do not average incompatible implementations into one table.

### 14.3 Temporal checks

Besides scalar metrics, create:

- selected-column temporal intensity visualization;
- frame-to-frame difference curves;
- a flicker preview video;
- metric-over-time plots;
- examples from the beginning, middle, and end of each video.

The objective is to verify temporal coherence, not merely image quality.

---

## 15. Stage J - Efficiency and ablations

### 15.1 Efficiency

Measure, with explicit input size and temporal length:

- parameter count;
- FLOPs or MACs, naming the convention;
- warm-up iterations;
- synchronized inference time;
- peak GPU memory;
- throughput in frames/s and clips/s.

Do not compare unsynchronized CUDA timings with paper timing.

### 15.2 Ablations

Prepare reversible ablation configs or flags for:

```text
w/o BiCAM
w/o CmDRM
w/o CMGF
w/o Lgrad
w/o Lint
w/o Lvar
w/o Lcolor
```

Each ablation must change only one factor.

Do not implement an ablation by deleting source code. Use identity, bypass, or weight-zero config paths that can be restored.

Run ablations only after the main pipeline is stable and resource cost is recorded.

Compare against the paper's Table 5 as a trend and numerical reference, while documenting any implementation mismatch.

---

## 16. Reproduction status levels

Use these labels precisely:

### R0 - Assets located

Paper, code, data, and optional checkpoint paths are confirmed.

### R1 - Environment reproduced

The `videofusion` environment is created, imports pass, and versions are frozen.

### R2 - Functional pipeline reproduced

Real data loads, model forward/backward works, checkpoint save/reload works, and outputs are generated.

### R3 - Pretrained inference reproduced

The official/local pretrained checkpoint runs on the intended split with documented outputs.

### R4 - Training reproduced

The intended training schedule completes or resumes correctly, with logs and checkpoints.

### R5 - Numerical evaluation reproduced

Paper-comparable metrics are computed with matching data, preprocessing, and metric implementations, and differences are reported.

### R6 - Full experimental suite reproduced

Main results, efficiency, temporal analysis, and requested ablations are completed.

Never report a higher level than the evidence supports.

---

## 17. Final report requirements

Create `reproduction/09_final_report.md`.

It must contain:

1. Executive status and achieved reproduction level.
2. Exact local asset paths.
3. Environment creation and dependency decisions.
4. Dataset statistics and integrity findings.
5. Paper-to-code architecture mapping.
6. Confirmed paper-code-config discrepancies.
7. Smoke-test evidence.
8. Inference evidence.
9. Training configuration and outcome.
10. Metric provenance and comparison table.
11. Efficiency comparison.
12. Remaining blockers.
13. Exact commands needed to continue.
14. Files created or modified.
15. Honest conclusion: reproduced, partially reproduced, or not reproduced.

The final user-facing summary must state:

- what actually ran;
- what did not run;
- where results are stored;
- which settings were code-faithful or paper-faithful;
- whether the numbers are genuinely paper-comparable;
- the most important discrepancy;
- the next concrete action, only when one remains.

---

## 18. Completion checklist

Before declaring completion, verify:

```text
[ ] conda environment is named exactly videofusion
[ ] Python and package versions are frozen
[ ] local basicsr import path is proven
[ ] original files are preserved
[ ] paper, code, data, and checkpoint paths are documented
[ ] all four M3SVD modalities are audited
[ ] frame counts and names are aligned
[ ] one real batch is inspected
[ ] synthetic forward passes
[ ] real-data forward passes
[ ] losses and backward pass
[ ] checkpoint save and reload
[ ] pretrained inference, when weights exist
[ ] smoke training
[ ] paper-faithful config exists
[ ] code-faithful config exists
[ ] metric provenance is documented
[ ] temporal consistency is evaluated
[ ] discrepancies are explicit
[ ] final reproduction level is honest
```

Stop and report a blocker rather than bypassing a failed integrity check.
