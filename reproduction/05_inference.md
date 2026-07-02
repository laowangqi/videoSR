# VideoFusion 预训练权重推理报告

## checkpoint 审计

- 路径：`/home/csusai2/桌面/M3S/VideoFusion-main/experiments/VideoFusion/net_g_latest.pth`
- SHA-256：`56f72001da123f2fcd69295dfcac03086c2fc3593b8a5dc4ddb847928de09db7`
- 顶层键：`params`
- state tensor 数：464
- `strict=True`：成功
- missing keys：0
- unexpected keys：0

## 已完成短序列验证

序列 `0111_1716` 使用退化输入 `infrared_noise + visible_Blur`：

| 配置 | 帧数/窗口 | 分辨率 | 窗口耗时 | 峰值显存 | 结果 |
|---|---:|---:|---:|---:|---|
| 源码忠实 test | 7/7 | 480×640 | 0.835 秒 | 5,029,515,264 bytes | 三路各 7 帧，有限 |
| 论文忠实 test | 25/25 | 480×640 | 2.311 秒 | 17,857,773,056 bytes | 三路各 25 帧，有限 |

7 帧配置重复运行两次，输出 SHA-256 均为 `aaa844445d22054678ef6bbd7c4df1e500258ceb6bc9ecde7b0f1030cf028bf6`，确定性验证通过。

输出目录：

- `reproduction/results/inference_short/0111_1716/`
- `reproduction/results/inference_paper_short/0111_1716/`
- 每个目录包含 `fusion/`、`ir_restored/`、`vi_restored/`、`preview.mp4`。

## 帧窗口与颜色处理

- OpenCV 以 BGR 解码后显式转换到 RGB tensor；网络 RGB 输出在保存前显式转回 BGR。
- 尾段采用最后一个完整窗口，保存时按全局帧索引去重，因此不丢弃尾帧，也不会把重叠帧重复计数。
- 若视频短于窗口，显式复制最后一帧补齐，仅保存原有有效帧。
- 每个输出 tensor 保存前检查有限性并裁剪到 `[0,1]` 转 uint8。

## 完整 split 结果

论文忠实窗口 `T=25` 的 degraded 与 normal 两套预训练推理均已完成：

| 场景 | 输入模态 | 视频数 | 输入/输出帧 | 三路有限 | strict load |
|---|---|---:|---:|---|---|
| degraded | `infrared_noise + visible_Blur` | 30 | 22,271 / 22,271 | 是 | 成功 |
| normal | `infrared_Enhance + visible_Enhance` | 30 | 22,271 / 22,271 | 是 | 成功 |

`tools/repro/audit_inference_outputs.py` 独立核对了 60 个“场景×视频”记录。每个记录的 fusion、IR restored、VI restored 文件名与输入完全一致，全部图片可解码为 480×640×3，preview 帧数与原视频一致；失败数为 0。

完整输出与证据：

- degraded：`reproduction/results/inference/`、`reproduction/metrics/inference_full.json`；
- normal：`reproduction/results/inference_normal/`、`reproduction/metrics/inference_normal_full.json`；
- 独立验收：`reproduction/metrics/inference_output_audit.json`和 `.csv`。

本阶段达到 R3：本地官方 checkpoint 在完整本地 test split 上成功推理。这不等于论文数值严格复现，因为本地是 190/30 split，而论文报告 200/20 split。

推理脚本：`tools/repro/run_inference.py`。
