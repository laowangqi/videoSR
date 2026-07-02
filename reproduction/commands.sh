#!/usr/bin/env bash
# VideoFusion 复现命令台账。仅记录实际执行的重要命令，不包含密钥。

set -u
cd /home/csusai2/桌面/M3S

# 阶段 0：资源定位
pwd
find . -maxdepth 3 -mindepth 1 -printf '%y %p\n' | sed -n '1,500p'
rg --files -g '*.pdf' -g 'train.py' -g 'test.py' -g 'requirements*.txt' -g '*.yml' -g '*.yaml' -g '*.pth' -g '*.pt' -g '*.ckpt' -g '*.state' | sed -n '1,1000p'
git rev-parse --show-toplevel || true
git rev-parse HEAD || true
git branch --show-current || true
git status --short --branch || true
nvidia-smi || true
lscpu
free -h
df -h /home/csusai2/桌面/M3S
conda info --base
conda env list

find . -type f \( -iname '*.pdf' -o -iname '*.pth' -o -iname '*.pt' -o -iname '*.ckpt' -o -iname '*state*' \) -printf '%s\t%p\n' | sort -n
find . -type d \( -name infrared_Enhance -o -name visible_Enhance -o -name infrared_noise -o -name visible_Blur \) -print | sort
du -sh ./* ./.git ./.codex ./.agents 2>/dev/null
du -sh M3SVD/* VideoFusion-main/dataset/* VideoFusion-main/experiments/* 2>/dev/null
ls -la .git
git -C VideoFusion-main rev-parse --is-inside-work-tree || true
git -C VideoFusion-main status --short --branch || true
command -v nvcc || true
nvcc --version || true
uname -a
cat /etc/os-release

find . -type f -iname '*.pdf' -print
unzip -Z1 VideoFusion-main.zip | rg -i '\.pdf$|(^|/)\.git/HEAD$' || true
unzip -Z1 videofusion_reproduction/videofusion-reproduction-skill.zip
unzip -Z1 M3SVD-Video/M3SVD_Video.zip | sed -n '1,80p'
bsdtar -tf M3SVD/test.7z | sed -n '1,80p'

for d in VideoFusion-main/dataset/M3SVD/val/*; do
  printf '%s\t' "$d"
  find "$d" -mindepth 1 -maxdepth 1 -type d | wc -l
  printf '%s\t' "$d"
  find "$d" -type f | wc -l
done

realpath VideoFusion-main VideoFusion-main/train.py VideoFusion-main/test.py VideoFusion-main/basicsr VideoFusion-main/options
realpath VideoFusion-main/dataset/M3SVD VideoFusion-main/experiments/VideoFusion/net_g_latest.pth M3SVD M3SVD/test.7z M3SVD/train/*.7z
sha256sum VideoFusion-main/experiments/VideoFusion/net_g_latest.pth VideoFusion-main.zip
lspci -nn | rg -i 'vga|3d|nvidia|display' || true
ls -l /dev/nvidia* 2>/dev/null || true
cat /proc/driver/nvidia/version 2>/dev/null || true
python --version
python -c "import sys; print(sys.executable); import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())" || true

find . -type f -size -100M -print0 | xargs -0 file | rg 'PDF document' || true
unzip -Z1 M3SVD-Video/M3SVD_Video.zip | awk -F/ 'NF==3 && $3 ~ /\.mp4$/ {count[$1"/"$2]++} END {for (k in count) print k, count[k]}' | sort
sed -n '1,260p' VideoFusion-main/README.md

bsdtar -tf M3SVD/train/infrared_Enhance.7z | awk -F/ 'NF==3 && $3 != "" {files++; seq[$1"/"$2]=1} END {for (k in seq) seqs++; print "sequences=" seqs, "files=" files}'
bsdtar -tf M3SVD/train/infrared_noise.7z | awk -F/ 'NF==3 && $3 != "" {files++; seq[$1"/"$2]=1} END {for (k in seq) seqs++; print "sequences=" seqs, "files=" files}'
bsdtar -tf M3SVD/train/visible_Blur.7z | awk -F/ 'NF==3 && $3 != "" {files++; seq[$1"/"$2]=1} END {for (k in seq) seqs++; print "sequences=" seqs, "files=" files}'
bsdtar -tf M3SVD/train/visible_Enhance.7z | awk -F/ 'NF==3 && $3 != "" {files++; seq[$1"/"$2]=1} END {for (k in seq) seqs++; print "sequences=" seqs, "files=" files}'
bsdtar -tf M3SVD/test.7z | awk -F/ 'NF>=4 && $4 != "" {files++; seq[$1"/"$2"/"$3]=1} END {for (k in seq) seqs++; print "sequences=" seqs, "files=" files}'

# 阶段 0 复核：补充论文、空间和 GPU 诊断
find . -type f -iname '*.pdf' -printf '%s\t%TY-%Tm-%Td %TH:%TM:%TS\t%p\n' | sort -nr
lspci -nnk -s 51:00.0
lspci -nnk -s c3:00.0
cat /proc/driver/nvidia/version
find /proc/driver/nvidia/gpus -maxdepth 2 -type f -name information -print -exec sed -n '1,80p' {} \;
ls -la /dev/nvidia* || true
ldconfig -p | rg 'libnvidia-ml|libcuda\.so' || true
nvidia-smi

# 阶段 1：创建和验证 videofusion 环境
conda create -n videofusion --dry-run --offline -y python=3.9.25 pytorch=2.5.1 torchvision=0.20.1 pytorch-cuda=11.8 -c pytorch -c nvidia
conda create -n videofusion -y python=3.9.25 pytorch=2.5.1 torchvision=0.20.1 pytorch-cuda=11.8 -c pytorch -c nvidia
conda run -n videofusion python -m pip install -r reproduction/environment/requirements.repro.txt || true
conda run -n videofusion python -m pip install --index-url https://pypi.org/simple -r reproduction/environment/requirements.repro.txt
conda install -n videofusion -y mkl=2023.1.0 intel-openmp=2023.0.0
conda install -n videofusion -y numpy=1.26.4 numpy-base=1.26.4 mkl=2023.1.0 intel-openmp=2023.0.0
PYTHONPATH=/home/csusai2/桌面/M3S/VideoFusion-main conda run -n videofusion python -c "import basicsr; print(basicsr.__file__)"
conda run -n videofusion python -m pip check
conda env export -n videofusion > reproduction/environment/conda-environment.yml
conda run -n videofusion python -m pip freeze > reproduction/environment/pip-freeze.txt
conda run -n videofusion python -m pip check > reproduction/environment/pip-check.txt 2>&1

# 阶段 2：数据审计与真实 dataloader 探针
conda run -n videofusion python tools/repro/audit_m3svd.py --root VideoFusion-main/dataset/M3SVD --json reproduction/metrics/data_audit.json --csv reproduction/metrics/data_audit.csv --markdown reproduction/02_data_audit.md --workers 8 --train-window 7 --test-window 25
PYTHONPATH=VideoFusion-main conda run -n videofusion python tools/repro/probe_dataset.py --code-root VideoFusion-main --split-root VideoFusion-main/dataset/M3SVD/val --num-frame 7 --crop-size 64 --output reproduction/metrics/dataloader_probe.json

# 全量 M3SVD 解压；删除归档命令只有在完整审计通过后才会追加。
mkdir -p reproduction/data/M3SVD/train
bsdtar -xf M3SVD/train/infrared_Enhance.7z -C reproduction/data/M3SVD/train
bsdtar -xf M3SVD/train/infrared_noise.7z -C reproduction/data/M3SVD/train
bsdtar -xf M3SVD/train/visible_Blur.7z -C reproduction/data/M3SVD/train
bsdtar -xf M3SVD/train/visible_Enhance.7z -C reproduction/data/M3SVD/train
bsdtar -xf M3SVD/test.7z -C reproduction/data/M3SVD
/home/csusai2/miniconda3/envs/videofusion/bin/python tools/repro/audit_m3svd.py --root reproduction/data/M3SVD --root VideoFusion-main/dataset/M3SVD --json reproduction/metrics/data_audit.json --csv reproduction/metrics/data_audit.csv --markdown reproduction/02_data_audit.md --workers 32 --train-window 7 --test-window 25
sha256sum M3SVD/test.7z M3SVD/train/infrared_Enhance.7z M3SVD/train/infrared_noise.7z M3SVD/train/visible_Blur.7z M3SVD/train/visible_Enhance.7z > reproduction/metrics/archive_sha256.txt

# 用户已明确授权：仅在完整解压、逐帧审计和 SHA-256 保存后删除对应归档。
rm -- M3SVD/test.7z M3SVD/train/infrared_Enhance.7z M3SVD/train/infrared_noise.7z M3SVD/train/visible_Blur.7z M3SVD/train/visible_Enhance.7z

# 验证跨 split 重复并创建无泄漏训练视图
diff -qr reproduction/data/M3SVD/train/infrared_Enhance/0112_1705 reproduction/data/M3SVD/test/infrared_Enhance/0112_1705
diff -qr reproduction/data/M3SVD/train/visible_Enhance/0112_1705 reproduction/data/M3SVD/test/visible_Enhance/0112_1705
diff -qr reproduction/data/M3SVD/train/infrared_noise/0112_1705 reproduction/data/M3SVD/test/infrared_noise/0112_1705 || true
diff -qr reproduction/data/M3SVD/train/visible_Blur/0112_1705 reproduction/data/M3SVD/test/visible_Blur/0112_1705 || true
mkdir -p reproduction/data/M3SVD/train_no_test_overlap/{infrared_Enhance,visible_Enhance,infrared_noise,visible_Blur}
# 对四个模态逐序列创建相对符号链接，显式排除 0112_1705；详见该目录 README。
/home/csusai2/miniconda3/envs/videofusion/bin/python tools/repro/probe_dataset.py --code-root VideoFusion-main --split-root reproduction/data/M3SVD/train --num-frame 7 --crop-size 64 --output reproduction/metrics/dataloader_probe.json

# M3SVD-Video 解压、审计、哈希与授权删除
unzip -q M3SVD-Video/M3SVD_Video.zip -d reproduction/data/M3SVD-Video
/home/csusai2/miniconda3/envs/videofusion/bin/python tools/repro/audit_m3svd_video.py --root reproduction/data/M3SVD-Video --json reproduction/metrics/video_audit.json --csv reproduction/metrics/video_audit.csv --markdown reproduction/metrics/video_audit.md --workers 8
sha256sum M3SVD-Video/M3SVD_Video.zip > reproduction/metrics/video_archive_sha256.txt
rm -- M3SVD-Video/M3SVD_Video.zip
# 论文文本提取与论文—源码对齐核查
pdftotext -layout "Tang_VideoFusion-A Spatio-Temporal Collaborative Network for Multi-modal Video Fusion-CVPR2026.PDF" reproduction/artifacts/VideoFusion_paper.txt
rg -n "class (Conv3DModule|FusionModule|CoAttentionModule|StackedCoAttention|CrossModalityDiffEnhance|CrossModalAggregation|VideoDecomposition|Decoder3D|VideoFusion_Trans)" VideoFusion-main/basicsr/archs/videofusion_Trans_arch.py
rg -n "class (TemporalConsistency_loss|Fidelity_loss|Fusion_loss)" VideoFusion-main/basicsr/losses/losses.py

# GPU 可见性：受限上下文失败，宿主授权上下文成功
nvidia-smi --query-gpu=index,name,driver_version,memory.total,memory.free,utilization.gpu --format=csv,noheader

# GPU 前向与损失冒烟测试（必须在可见 /dev/nvidia* 的宿主上下文执行）
/home/csusai2/miniconda3/envs/videofusion/bin/python -u tools/repro/probe_model.py --config options/repro/test_code_faithful.yml --device cuda --time 3 --height 64 --width 64 --warmup 1 --runs 2 --output-json reproduction/metrics/probe_model_synthetic_random.json
/home/csusai2/miniconda3/envs/videofusion/bin/python -u tools/repro/probe_losses.py --config options/repro/train_smoke.yml --device cuda --time 3 --size 32 --output-json reproduction/metrics/probe_losses.json --checkpoint-out reproduction/artifacts/smoke_probe_checkpoint.pth

# 本地官方 checkpoint 短序列推理
/home/csusai2/miniconda3/envs/videofusion/bin/python -u tools/repro/run_inference.py --config options/repro/test_code_faithful.yml --sequence 0111_1716 --limit-frames 7 --window 7 --output-json reproduction/metrics/inference_short.json

# 两步冒烟训练与恢复
/home/csusai2/miniconda3/envs/videofusion/bin/python -u tools/repro/run_smoke_training.py --config options/repro/train_smoke.yml --device cuda:0 --output-json reproduction/metrics/smoke_training.json

# 可继续执行的官方训练循环（输出根由 wrapper 限制在 reproduction/）
cd /home/csusai2/桌面/M3S
/home/csusai2/miniconda3/envs/videofusion/bin/torchrun --nproc_per_node=2 tools/repro/train_entry.py -opt options/repro/train_paper_faithful.yml --launcher pytorch
/home/csusai2/miniconda3/envs/videofusion/bin/torchrun --nproc_per_node=2 tools/repro/train_entry.py -opt options/repro/train_code_faithful.yml --launcher pytorch

# 降参官方训练循环验证：paper-faithful 网络与 T=7，smoke_epoch10 小视图，1 epoch/10 iterations
/home/csusai2/miniconda3/envs/videofusion/bin/python -u tools/repro/train_entry.py -opt options/repro/train_paper_faithful_1epoch.yml --launcher none

# 论文忠实 T=25 完整推理：degraded 与 normal 分卡执行
/home/csusai2/miniconda3/envs/videofusion/bin/python -u tools/repro/run_inference.py --config options/repro/test_paper_faithful.yml --data-root reproduction/data/M3SVD/test --output-root reproduction/results/inference --window 25 --device cuda:1 --output-json reproduction/metrics/inference_full.json
/home/csusai2/miniconda3/envs/videofusion/bin/python -u tools/repro/run_inference.py --config options/repro/test_paper_faithful.yml --data-root reproduction/data/M3SVD/test --output-root reproduction/results/inference_normal --window 25 --ir-input-modality infrared_Enhance --vi-input-modality visible_Enhance --device cuda:0 --output-json reproduction/metrics/inference_normal_full.json

# 参考指标（作者实现缺失，flowD 使用明确分离的 Farneback 参考版本）
/home/csusai2/miniconda3/envs/videofusion/bin/python -u tools/repro/evaluate_metrics.py

# 合并两个并行场景的参考指标，并抽查时序首/中/尾帧
/home/csusai2/miniconda3/envs/videofusion/bin/python tools/repro/combine_metric_results.py
/home/csusai2/miniconda3/envs/videofusion/bin/python -u tools/repro/generate_temporal_montages.py --samples-per-scenario 3

# M3SVD RGB 引导红外视频超分辨率数据集第一版：源审计、manifest、smoke、全量生成与审计
/home/csusai2/miniconda3/envs/videofusion/bin/python -u tools/repro/build_m3svd_irvsr.py source-audit --train-root reproduction/data/M3SVD/train_no_test_overlap --test-root reproduction/data/M3SVD/test --workers 8
/home/csusai2/miniconda3/envs/videofusion/bin/python -u tools/repro/build_m3svd_irvsr.py manifest --train-root reproduction/data/M3SVD/train_no_test_overlap --test-root reproduction/data/M3SVD/test --output-root reproduction/data/M3SVD_IRVSR --seed 3047
/home/csusai2/miniconda3/envs/videofusion/bin/python -u tools/repro/build_m3svd_irvsr.py build --source-root reproduction/data/M3SVD/train_no_test_overlap --output-root reproduction/data/M3SVD_IRVSR_smoke --scale 4 --mode BI --split train --manifest reproduction/data/M3SVD_IRVSR/manifests/train.txt --max-sequences 1 --max-frames 10 --link-mode symlink
/home/csusai2/miniconda3/envs/videofusion/bin/python -u tools/repro/audit_m3svd_irvsr.py --root reproduction/data/M3SVD_IRVSR_smoke --manifest-dir reproduction/data/M3SVD_IRVSR/manifests --split train --max-sequences 1 --max-frames 10 --json reproduction/metrics/irvsr_smoke_audit.json --csv reproduction/metrics/irvsr_smoke_audit.csv --markdown reproduction/02_irvsr_smoke_build.md
/home/csusai2/miniconda3/envs/videofusion/bin/python -u tools/repro/build_m3svd_irvsr.py build --source-root reproduction/data/M3SVD/train_no_test_overlap --output-root reproduction/data/M3SVD_IRVSR --scale 4 --mode BI --split train --manifest reproduction/data/M3SVD_IRVSR/manifests/train.txt --workers 8 --link-mode symlink
/home/csusai2/miniconda3/envs/videofusion/bin/python -u tools/repro/audit_m3svd_irvsr.py --root reproduction/data/M3SVD_IRVSR --split train --workers 8 --json reproduction/metrics/irvsr_data_audit_train.json --csv reproduction/metrics/irvsr_data_audit_train.csv --markdown reproduction/03_irvsr_dataset_audit_train.md
/home/csusai2/miniconda3/envs/videofusion/bin/python -u tools/repro/build_m3svd_irvsr.py build --source-root reproduction/data/M3SVD/train_no_test_overlap --output-root reproduction/data/M3SVD_IRVSR --scale 4 --mode BI --split val --manifest reproduction/data/M3SVD_IRVSR/manifests/val.txt --workers 8 --link-mode symlink
/home/csusai2/miniconda3/envs/videofusion/bin/python -u tools/repro/audit_m3svd_irvsr.py --root reproduction/data/M3SVD_IRVSR --split val --workers 8 --json reproduction/metrics/irvsr_data_audit_val.json --csv reproduction/metrics/irvsr_data_audit_val.csv --markdown reproduction/03_irvsr_dataset_audit_val.md
/home/csusai2/miniconda3/envs/videofusion/bin/python -u tools/repro/build_m3svd_irvsr.py build --source-root reproduction/data/M3SVD/test --output-root reproduction/data/M3SVD_IRVSR --scale 4 --mode BI --split test --manifest reproduction/data/M3SVD_IRVSR/manifests/test.txt --workers 8 --link-mode symlink
/home/csusai2/miniconda3/envs/videofusion/bin/python -u tools/repro/audit_m3svd_irvsr.py --root reproduction/data/M3SVD_IRVSR --split test --workers 8 --json reproduction/metrics/irvsr_data_audit_test.json --csv reproduction/metrics/irvsr_data_audit_test.csv --markdown reproduction/03_irvsr_dataset_audit_test.md
