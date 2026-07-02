---
name: m3svd-irvsr-dataset-builder
description: 构建并审计第一版 M3SVD RGB 引导红外视频超分辨率数据集。以 infrared_Enhance 为 HR IR、visible_Enhance 为 HR RGB，通过确定性 Bicubic ×4 生成 LR IR；固定 train/val/test manifest，防止数据泄漏，完成 smoke 构建、完整审计、预览、Bicubic 基线和 dataloader 探针。本 skill 不训练模型，也不加入噪声、条纹或模糊退化。
---

# M3SVD RGB 引导红外视频超分辨率数据集构建 Skill

## 1. 任务范围

本阶段只完成第一版数据集构建、审计和基线验证，不进行模型训练。

任务定义：

```text
多帧 LR IR + HR RGB → HR IR
```

第一版固定为：

```text
HR IR  = infrared_Enhance
HR RGB = visible_Enhance
LR IR  = BicubicDownsample(HR IR, scale=4)
```

图像规格：

```text
HR IR / HR RGB: 640×480
LR IR:           160×120
scale:           ×4
```

暂时禁止使用：

```text
infrared_noise
visible_Blur
```

暂时禁止加入：高斯模糊、条纹噪声、随机噪声、JPEG 压缩、逐帧随机退化、×2/×8 数据、模型训练。

---

## 2. 语言与安全要求

- 全程使用中文汇报。
- 新生成的 Markdown 报告和脚本注释优先使用中文。
- 命令、路径、类名、函数名和配置字段保持英文。
- 保留原始英文 traceback，并补充中文分析。
- 不得覆盖、删除、移动或重命名原始数据。
- 不得修改 VideoFusion 原始模型和原始配置。
- 所有新增内容放在：

```text
reproduction/
tools/repro/
```

- 不得复制完整 HR IR 和 HR RGB 数据；优先使用符号链接或路径映射。
- 审计失败时必须停止，不得继续全量生成。

---

## 3. 已知源数据位置

优先使用：

```text
reproduction/data/M3SVD/train_no_test_overlap/
reproduction/data/M3SVD/test/
```

训练源预计包含 189 个序列；测试源预计包含 30 个序列。

不要将以下目录作为正式数据源：

```text
M3SVD/
M3SVD-Video/
VideoFusion-main/dataset/M3SVD/val/
reproduction/data/smoke*
```

若优先路径不存在，搜索当前工作区内同时包含以下目录的数据根：

```text
infrared_Enhance/
visible_Enhance/
```

必须记录实际解析出的绝对路径。

---

## 4. 目标输出结构

创建：

```text
reproduction/data/M3SVD_IRVSR/
├── manifests/
│   ├── train.txt
│   ├── val.txt
│   ├── test.txt
│   └── split_info.json
├── x4/
│   └── BI/
│       ├── train/
│       │   ├── lr_ir/
│       │   ├── hr_ir/
│       │   └── hr_rgb/
│       ├── val/
│       │   ├── lr_ir/
│       │   ├── hr_ir/
│       │   └── hr_rgb/
│       └── test/
│           ├── lr_ir/
│           ├── hr_ir/
│           └── hr_rgb/
├── metadata/
│   ├── dataset_info.json
│   └── generation_config.json
└── previews/
```

Smoke 输出放到：

```text
reproduction/data/M3SVD_IRVSR_smoke/
```

---

## 5. 阶段 A：资源定位与清单

先确认：

- 训练源根目录；
- 测试源根目录；
- `infrared_Enhance` 和 `visible_Enhance` 是否存在；
- 是否为符号链接；
- 训练/测试序列数；
- 每路总帧数；
- 磁盘占用；
- 当前工作目录。

生成：

```text
reproduction/00_irvsr_dataset_inventory.md
```

将所有重要命令追加到：

```text
reproduction/commands.sh
```

---

## 6. 阶段 B：源数据完整性审计

在生成任何 LR IR 前完成审计。

### 6.1 序列级检查

对 train_no_test_overlap 和 test：

- IR 与 RGB 序列目录集合完全一致；
- 使用自然排序；
- 无空目录；
- 无失效符号链接；
- 不使用 `zip()` 静默截断不等长列表。

### 6.2 帧级检查

每个序列检查：

- IR 与 RGB 帧数一致；
- 文件名集合完全一致；
- 自然排序后逐帧对应；
- PNG 可正常解码；
- 无零字节文件；
- 分辨率为 640×480；
- dtype 为 uint8；
- RGB 为 3 通道；
- IR 本地 PNG 若为 3 通道，三个通道必须完全相同。

红外三通道验证：

```python
np.array_equal(ir[..., 0], ir[..., 1])
np.array_equal(ir[..., 1], ir[..., 2])
```

若发现红外三个通道不相同：

- 记录 split、sequence、frame；
- 不静默转换；
- 暂停该序列生成；
- 在报告中明确说明。

### 6.3 数据泄漏检查

确认训练与测试序列名无重叠，重点确认：

```text
0112_1705
```

已从训练视图排除。

生成：

```text
reproduction/metrics/irvsr_source_audit.json
reproduction/metrics/irvsr_source_audit.csv
reproduction/01_irvsr_source_audit.md
```

严重错误存在时停止。

---

## 7. 阶段 C：固定 train / val / test manifest

默认从 189 个无测试重叠训练序列中按完整视频划分：

```text
train: 170 sequences
val:    19 sequences
test:   30 existing test sequences
```

要求：

- 固定随机种子 `3047`；
- 先自然排序，再确定性划分；
- 同一视频不能拆分到不同 split；
- manifest 已存在时只读取和验证，不重新生成；
- train、val、test 三者无重叠；
- 保存序列列表和哈希。

输出：

```text
reproduction/data/M3SVD_IRVSR/manifests/train.txt
reproduction/data/M3SVD_IRVSR/manifests/val.txt
reproduction/data/M3SVD_IRVSR/manifests/test.txt
reproduction/data/M3SVD_IRVSR/manifests/split_info.json
```

`split_info.json` 至少记录：

```text
seed
source_train_root
source_test_root
train_count
val_count
test_count
train_sequences
val_sequences
test_sequences
overlap_detected
manifest_hash
```

若实际序列数不是 189，不要强行使用 170/19；先报告差异，再建立确定性划分。

---

## 8. 阶段 D：数据构建脚本

创建：

```text
tools/repro/build_m3svd_irvsr.py
```

至少支持参数：

```text
--source-root
--output-root
--scale
--mode
--split
--manifest
--overwrite
--dry-run
--max-sequences
--max-frames
--link-mode
```

本次正式构建固定：

```text
scale = 4
mode = BI
```

### 8.1 LR IR 生成规则

每帧执行：

1. 读取 `infrared_Enhance`；
2. 验证三个通道完全相同；
3. 只取第一个通道；
4. 保持 `uint8`；
5. 使用固定 Bicubic 插值；
6. 从 640×480 降采样到 160×120；
7. 保存为单通道 PNG；
8. 保持原文件名和视频目录结构；
9. 不加入任何随机过程。

优先实现：

```python
PIL.Image.Resampling.BICUBIC
```

在 metadata 中记录：

```text
library
library_version
resize_method
input_size
output_size
scale
channel_conversion
dtype
```

### 8.2 HR IR 和 HR RGB

不要复制完整 HR 数据。

优先创建序列级符号链接：

```text
hr_ir/<split>/<sequence>  -> infrared_Enhance/<sequence>
hr_rgb/<split>/<sequence> -> visible_Enhance/<sequence>
```

若无法创建符号链接：

- 使用 metadata 路径映射；
- 不复制完整数据；
- 报告原因。

### 8.3 可恢复与可重复

- 默认跳过已存在且审计通过的文件；
- 仅在显式 `--overwrite` 时覆盖；
- 支持断点续建；
- 同一源数据、manifest、Pillow 版本和参数应生成一致结果。

---

## 9. 阶段 E：Smoke 构建

不得直接全量生成。

先构建：

```text
1 个训练序列
前 10 帧
```

输出：

```text
reproduction/data/M3SVD_IRVSR_smoke/
```

必须验证：

- 成功生成 10 张 LR IR；
- 尺寸为 160×120；
- 单通道；
- dtype 为 uint8；
- 文件名与 HR IR、HR RGB 一致；
- 可重新解码；
- 无全黑、全白、尺寸颠倒或通道异常；
- Bicubic 上采样后可与 HR IR 比较；
- 符号链接或路径映射有效。

生成：

```text
reproduction/02_irvsr_smoke_build.md
```

Smoke 全部通过后才能进入全量生成。

---

## 10. 阶段 F：全量生成

生成：

```text
x4/BI/train
x4/BI/val
x4/BI/test
```

实际新生成的内容仅为：

```text
lr_ir
```

HR IR 与 HR RGB 使用符号链接或路径映射。

每个 split 完成后立即审计，记录：

```text
success_count
skip_count
failure_count
elapsed_time
disk_usage
```

---

## 11. 阶段 G：目标数据集审计

创建：

```text
tools/repro/audit_m3svd_irvsr.py
```

检查：

- manifest 中每个序列存在；
- `lr_ir`、`hr_ir`、`hr_rgb` 三路齐全；
- 三路帧数一致；
- 三路文件名集合一致；
- 无损坏文件和零字节文件；
- 所有符号链接有效；
- train、val、test 无重叠。

规格：

```text
LR IR: 160×120, 1 channel, uint8
HR IR: 640×480, logical 1 channel, uint8
HR RGB: 640×480, 3 channels, uint8
```

错误必须记录：

```text
split
sequence
frame
modality
expected
actual
error_type
```

输出：

```text
reproduction/metrics/irvsr_data_audit.json
reproduction/metrics/irvsr_data_audit.csv
reproduction/03_irvsr_dataset_audit.md
```

---

## 12. 阶段 H：数据统计与配置快照

生成：

```text
reproduction/data/M3SVD_IRVSR/metadata/dataset_info.json
reproduction/data/M3SVD_IRVSR/metadata/generation_config.json
```

至少记录：

- 实际源路径；
- 各 split 序列数和总帧数；
- LR IR 文件数；
- HR IR / HR RGB 链接或映射数；
- LR / HR 分辨率；
- 通道数和 dtype；
- scale 和插值方法；
- Pillow 版本；
- manifest 哈希；
- 成功、跳过和失败数量；
- 磁盘占用；
- 是否存在重叠；
- 是否通过完整审计。

---

## 13. 阶段 I：可视化预览

创建：

```text
tools/repro/preview_m3svd_irvsr.py
```

固定选择：

- 一个白天序列；
- 一个夜间序列；
- 一个运动目标明显的序列。

每个序列至少展示 3 帧：

```text
HR IR GT
LR IR 原始尺寸
Bicubic-upsampled LR IR
HR RGB
HR IR - Bicubic(LR IR) 高频残差
```

保存到：

```text
reproduction/data/M3SVD_IRVSR/previews/
```

生成至少一个短视频，对比：

```text
Bicubic-upsampled LR IR
HR IR GT
HR RGB
```

检查：

- 帧顺序；
- 是否存在人工闪烁；
- RGB 与 IR 是否大体配准；
- 运动目标附近是否错位；
- 是否存在黑边或视差。

不要擅自重新配准，只记录问题。

---

## 14. 阶段 J：Bicubic ×4 基线

创建：

```text
tools/repro/evaluate_bicubic_x4.py
```

对 val 和 test：

1. 将 LR IR Bicubic 上采样回 640×480；
2. 与 HR IR GT 单通道比较；
3. 计算：

```text
PSNR
SSIM
MAE
```

输出：

```text
reproduction/metrics/bicubic_x4_per_frame.csv
reproduction/metrics/bicubic_x4_per_video.csv
reproduction/metrics/bicubic_x4_summary.json
reproduction/04_bicubic_x4_baseline.md
```

报告必须说明：

- 数值范围；
- PSNR 实现；
- SSIM 实现和窗口；
- MAE 实现；
- 是否裁剪边界；
- 是逐帧平均还是逐视频等权平均；
- 软件版本。

这是数据基线，不是模型结果。

---

## 15. 阶段 K：Dataloader 探针

创建：

```text
tools/repro/probe_irvsr_dataset.py
```

只验证未来 dataloader，不训练模型。

默认：

```text
T = 5
scale = 4
HR patch = 256×256
LR patch = 64×64
```

完整帧输出：

```python
{
    "lr_ir": [T, 1, 120, 160],
    "hr_rgb": [T, 3, 480, 640],
    "hr_ir": [T, 1, 480, 640],
    "sequence": str,
    "frame_indices": list,
    "scale": 4
}
```

训练裁剪探针输出：

```python
{
    "lr_ir": [T, 1, 64, 64],
    "hr_rgb": [T, 3, 256, 256],
    "hr_ir": [T, 1, 256, 256]
}
```

必须验证：

- 同一视频窗口；
- 同一帧索引；
- LR / HR 坐标严格对应；
- HR 左上角坐标可被 4 整除；
- 三路同步裁剪、翻转和旋转；
- 边界帧采用复制 padding；
- 数值范围明确；
- 不包含训练行为。

输出：

```text
reproduction/05_irvsr_dataloader_probe.md
```

---

## 16. 验收条件

只有以下条件全部满足，数据集阶段才算完成：

```text
[ ] 源数据路径已确认
[ ] train_no_test_overlap 已验证
[ ] train / val / test manifest 已固定
[ ] 三个 split 无序列重叠
[ ] Smoke 构建通过
[ ] 全量 LR IR ×4 BI 已生成
[ ] LR IR 为 160×120 单通道 uint8
[ ] HR IR / HR RGB 未整套复制
[ ] 三路文件名和帧数严格一致
[ ] 所有符号链接或映射有效
[ ] 完整数据审计通过
[ ] 预览图和视频已生成
[ ] Bicubic ×4 PSNR / SSIM / MAE 已计算
[ ] Dataloader 探针通过
[ ] 所有报告使用中文
[ ] 未开始模型训练
```

---

## 17. 最终报告

创建：

```text
reproduction/06_irvsr_dataset_final_report.md
```

最终用中文汇报：

1. 实际源数据路径；
2. train、val、test 序列数；
3. manifest 路径；
4. 是否存在数据泄漏；
5. 实际生成 LR IR 数量；
6. LR IR 尺寸、通道和 dtype；
7. HR IR / HR RGB 的链接或映射方式；
8. Smoke 是否通过；
9. 全量审计是否通过；
10. 失败、跳过和异常文件；
11. Bicubic ×4 的 PSNR、SSIM、MAE；
12. 可视化保存位置；
13. Dataloader 探针结果；
14. 新增脚本和文件；
15. 尚未解决的数据问题；
16. 是否可以进入模型 baseline 阶段。

完成后停止，不要自动开始模型训练。
