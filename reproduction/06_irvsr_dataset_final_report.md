# M3SVD IRVSR 数据集第一版构建报告

## 执行结论

已完成第一版 RGB 引导红外视频超分辨率数据集构建。全程只使用 `infrared_Enhance` 和 `visible_Enhance`，LR IR 由 HR IR 经确定性 Bicubic ×4 下采样得到；未使用 `infrared_noise`、`visible_Blur`，未加入模糊、噪声、条纹或其他退化，未修改模型，未开始训练。

## 源数据

- 训练源：`/home/csusai2/桌面/M3S/reproduction/data/M3SVD/train_no_test_overlap`
- 测试源：`/home/csusai2/桌面/M3S/reproduction/data/M3SVD/test`
- 源审计状态：`ok`，错误数 0
- train/test 序列重叠：0；`0112_1705` 已从训练视图排除。

## Manifest

- train：170 个序列
- val：19 个序列
- test：30 个序列
- manifest 路径：`/home/csusai2/桌面/M3S/reproduction/data/M3SVD_IRVSR/manifests`
- manifest hash：`b761ef3b85da32739f37d37829bf86e3f036ad4a95cc003bd833a58110fb6b98`

## Smoke

- smoke 输出：`/home/csusai2/桌面/M3S/reproduction/data/M3SVD_IRVSR_smoke`
- 序列数：1，生成 LR IR：10 张
- smoke 审计状态：`ok`，错误数 0

## 全量数据

- 输出根目录：`/home/csusai2/桌面/M3S/reproduction/data/M3SVD_IRVSR`
- LR IR 总数：152541 张
- LR IR 规格：160×120，单通道，uint8
- HR IR 规格：640×480，逻辑单通道，uint8
- HR RGB 规格：640×480，3 通道，uint8
- HR 链接方式：sequence-level symbolic links; full HR IR/RGB not copied
- 磁盘占用：1.7G

| split | 序列数 | LR IR | 生成 | 跳过 | 失败 | 审计 |
|---|---:|---:|---:|---:|---:|---|
| train | 170 | 116999 | 116999 | 0 | 0 | ok |
| val | 19 | 13271 | 13271 | 0 | 0 | ok |
| test | 30 | 22271 | 22271 | 0 | 0 | ok |

## 新增脚本和产物

- `tools/repro/build_m3svd_irvsr.py`：源审计、manifest 固定、Bicubic ×4 LR IR 构建。
- `tools/repro/audit_m3svd_irvsr.py`：smoke 和目标数据集审计。
- `reproduction/00_irvsr_dataset_inventory.md`
- `reproduction/01_irvsr_source_audit.md`
- `reproduction/02_irvsr_smoke_build.md`
- `reproduction/03_irvsr_dataset_audit.md`
- `reproduction/data/M3SVD_IRVSR/metadata/dataset_info.json`
- `reproduction/data/M3SVD_IRVSR/metadata/generation_config.json`

## 尚未执行

- 未生成预览图/视频。
- 未计算 Bicubic ×4 PSNR/SSIM/MAE 基线。
- 未做未来 dataloader 探针。
- 未开始模型 baseline 或训练。

## 下一步判定

本阶段要求的源审计、固定 manifest、smoke 构建与审计、全量 LR IR 生成与全量审计均已完成，可以进入后续数据预览、Bicubic 基线和 dataloader 探针阶段；仍不应直接开始模型训练。
