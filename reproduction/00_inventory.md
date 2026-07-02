# VideoFusion 复现资源盘点

首次盘点时间：`2026-06-21T13:22:34+08:00`  
复核更新时间：`2026-06-21T13:40:19+08:00`  
工作区：`/home/csusai2/桌面/M3S`

## 结论

源码、M3SVD 图像数据归档、M3SVD-Video 视频数据归档、论文 PDF 和一个预训练权重均已定位。源码内还包含一个可直接读取的 9 序列验证子集。论文 PDF 是首次盘点后由用户补充上传的资源。

另有两个明确的环境风险：

- 受限沙箱内未透传 `/dev/nvidia*`，因此沙箱内 `nvidia-smi` 会失败；宿主机驱动实际正常；
- 用户清空回收站后当前文件系统约有 `458 GiB` 可用，已具备顺序解压数据的空间。

## 1. 论文

| 项目 | 结果 |
|---|---|
| VideoFusion 论文 PDF | 已发现 |
| 实际路径 | `/home/csusai2/桌面/M3S/Tang_VideoFusion-A Spatio-Temporal Collaborative Network for Multi-modal Video Fusion-CVPR2026.PDF` |
| 文件大小 | 19,189,504 bytes |
| `VideoFusion-main.zip` | 未包含 PDF |
| README 论文入口 | `VideoFusion-main/README.md` 中只有 CVPR/OpenAccess 与 arXiv 链接，不是本地 PDF |

论文现可用于后续论文—源码对齐阶段；复现过程没有重新下载论文。

## 2. 官方源码

官方源码根目录：

```text
/home/csusai2/桌面/M3S/VideoFusion-main
```

已确认的关键路径：

| 资源 | 实际路径 |
|---|---|
| 训练入口 | `/home/csusai2/桌面/M3S/VideoFusion-main/train.py` |
| 测试入口 | `/home/csusai2/桌面/M3S/VideoFusion-main/test.py` |
| 本地 BasicSR | `/home/csusai2/桌面/M3S/VideoFusion-main/basicsr` |
| 原始配置目录 | `/home/csusai2/桌面/M3S/VideoFusion-main/options` |
| 原始训练配置 | `/home/csusai2/桌面/M3S/VideoFusion-main/options/train/train_VideoFusion.yml` |
| 原始测试配置 | `/home/csusai2/桌面/M3S/VideoFusion-main/options/test/test_VideoFusion.yml` |
| 原始依赖文件 | `/home/csusai2/桌面/M3S/VideoFusion-main/requirements.txt` |
| 源码归档 | `/home/csusai2/桌面/M3S/VideoFusion-main.zip` |

源码目录约 `382 MiB`，共检测到 928 个文件；源码归档大小为 `356,204,065` bytes，SHA-256 为 `8c9834204b0284e8809958cb7398bae7d14f52e61eb341bdd3d829708544c581`。

## 3. M3SVD 图像数据

图像数据根目录：

```text
/home/csusai2/桌面/M3S/M3SVD
```

### 3.1 训练归档

| 模态 | 实际路径 | 大小 | 序列数 | 图像数 |
|---|---|---:|---:|---:|
| 红外增强 | `/home/csusai2/桌面/M3S/M3SVD/train/infrared_Enhance.7z` | 24,194,760,481 bytes | 190 | 131,526 |
| 红外退化/噪声 | `/home/csusai2/桌面/M3S/M3SVD/train/infrared_noise.7z` | 62,824,402,597 bytes | 190 | 131,526 |
| 可见光增强 | `/home/csusai2/桌面/M3S/M3SVD/train/visible_Enhance.7z` | 55,267,504,158 bytes | 190 | 131,526 |
| 可见光退化/模糊 | `/home/csusai2/桌面/M3S/M3SVD/train/visible_Blur.7z` | 42,039,407,868 bytes | 190 | 131,526 |

### 3.2 测试归档

| 项目 | 结果 |
|---|---|
| 实际路径 | `/home/csusai2/桌面/M3S/M3SVD/test.7z` |
| 大小 | 30,324,484,407 bytes |
| 四路序列目录总数 | 120，即每路 30 个序列 |
| 四路图像总数 | 89,084，即每路 22,271 帧 |

`bsdtar` 可读取这些 `.7z` 的目录索引。按单路统计，训练 `131,526` 帧加测试 `22,271` 帧等于 `153,797` 帧，与项目说明中的总帧数一致。此处只核验了归档目录索引，尚未完成逐帧解码和四路严格配对审计。

### 3.3 源码内已解压验证子集

验证子集根目录：

```text
/home/csusai2/桌面/M3S/VideoFusion-main/dataset/M3SVD/val
```

实际包含四路目录：

```text
infrared_Enhance
infrared_noise
visible_Blur
visible_Enhance
```

四路均包含相同的 9 个序列，每序列 20 帧，每路 180 张 PNG，共 720 张：

```text
0111_1716
0111_1753
0111_1803
0114_1551
0114_1609
0114_1611
0115_1831
0115_1834
0115_1847
```

该子集可在不解压全量数据的前提下用于数据审计、真实 dataloader 探针、模型前向和冒烟训练。

## 4. M3SVD-Video 视频数据

视频数据根目录和归档：

```text
/home/csusai2/桌面/M3S/M3SVD-Video
/home/csusai2/桌面/M3S/M3SVD-Video/M3SVD_Video.zip
```

归档大小为 `16,795,226,151` bytes。ZIP 目录索引统计如下：

| split | 每路视频数 | 四路数据 |
|---|---:|---|
| `train` | 190 | `infrared_Enhance`、`infrared_noise`、`visible_Blur`、`visible_Enhance` |
| `test` | 30 | `infrared_Enhance`、`infrared_noise`、`visible_Blur`、`visible_Enhance` |

按 split 和序列名去重后共有 220 个序列。视频归档与 M3SVD 图像归档是两套不同载体，后续审计将分别处理，不混用统计。

## 5. 权重和训练状态

全工作区只发现一个 `.pth/.pt/.ckpt` 文件：

```text
/home/csusai2/桌面/M3S/VideoFusion-main/experiments/VideoFusion/net_g_latest.pth
```

| 属性 | 值 |
|---|---|
| 大小 | 27,195,574 bytes |
| 修改时间 | `2026-06-10 22:43:38 +0800` |
| SHA-256 | `56f72001da123f2fcd69295dfcac03086c2fc3593b8a5dc4ddb847928de09db7` |

尚未检查 checkpoint 字典结构、`params`/`params_ema`、strict load、missing keys 或 unexpected keys；这些属于预训练推理阶段。

## 6. Git 状态

工作区根目录存在 `/home/csusai2/桌面/M3S/.git`，但该目录为空，大小为 0。`VideoFusion-main/` 内没有独立 `.git` 元数据。

原始错误：

```text
fatal: 不是 git 仓库（或者任何父目录）：.git
```

因此无法取得 Git commit、分支或未提交修改状态。当前源码只能按本地文件快照和 `VideoFusion-main.zip` 的哈希标识，不能声称对应某个 commit。

## 7. 计算资源

### GPU 与 CUDA

PCI 枚举发现两个 NVIDIA 设备：

```text
51:00.0 NVIDIA Corporation Device [10de:2684]
c3:00.0 NVIDIA Corporation Device [10de:2684]
```

内核模块版本为 `595.71.05`。在受限沙箱中没有可见的 `/dev/nvidia*` 设备节点，因此沙箱内 `nvidia-smi` 失败：

```text
NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver. Make sure that the latest NVIDIA driver is installed and running.
```

沙箱外只读复核已成功：两张卡均为 `NVIDIA GeForce RTX 4090`，每张显存 `24564 MiB`；Driver 为 `595.71.05`，`nvidia-smi` 报告最高支持 CUDA `13.2`。GPU 0 当前约占用 34 MiB，GPU 1 约占用 1257 MiB。

中文分析：宿主机驱动、GPU、内核模块、NVML 和 CUDA 用户态库版本一致，驱动没有损坏。原始错误由受限执行环境未透传 `/dev/nvidia0`、`/dev/nvidia1`、`/dev/nvidiactl` 和 `/dev/nvidia-uvm` 导致。后续 GPU 命令必须在获准访问宿主机设备的上下文中运行。系统中未找到独立 `nvcc`，但这不妨碍使用带 CUDA runtime 的 PyTorch wheel/Conda 包；当前 base Python 未安装 PyTorch。

### CPU、内存与磁盘

| 项目 | 结果 |
|---|---|
| OS | Ubuntu 22.04.5 LTS |
| Kernel | `5.15.0-179-generic` |
| CPU | Intel Xeon Gold 6314U @ 2.30GHz |
| CPU 拓扑 | 1 socket，32 cores，64 logical CPUs |
| 内存 | 125 GiB 总量，约 114 GiB available |
| Swap | 8.0 GiB 总量，已用约 7.5 GiB |
| 工作区文件系统（复核后） | 1.8 TiB 总量，1.3 TiB 已用，458 GiB 可用，使用率 74% |

M3SVD 图像数据预计展开约 `253.5 GiB`，M3SVD-Video 预计展开约 `15.7 GiB`。全部归档同时保留并完成解压时预计最低仍余约 `188 GiB`；用户已授权在对应归档成功解压并通过完整性校验后删除归档，空间足以继续。

## 8. Conda 环境

Conda base：`/home/csusai2/miniconda3`

已存在环境：

```text
base
ISPDiff
MSTpp
RL_train
SPA
mamba
mst
s2former
tiffull_process
```

要求的 `videofusion` 环境当前不存在。base 使用 Python `3.13.5` 且没有 PyTorch；按规范不会向 base 安装依赖。

## 9. 第一阶段完整性判定

| 检查项 | 状态 |
|---|---|
| VideoFusion 论文 PDF | 通过，用户补充上传后已定位 |
| 官方源码根目录 | 通过 |
| `train.py`、`test.py`、`basicsr/`、`options/` | 通过 |
| M3SVD 图像数据根目录 | 通过，主体为 `.7z` |
| M3SVD-Video 视频数据根目录 | 通过，主体为 `.zip` |
| 四路增强/退化数据 | 通过，归档索引和验证子集均已确认 |
| 本地预训练权重 | 通过，发现 1 个 |
| Git commit/branch/dirty state | 失败：Git 元数据为空 |
| GPU/CUDA 可用性 | 通过：宿主机 2×RTX 4090；受限沙箱需显式设备访问 |
| CPU、内存、磁盘 | 已记录 |
| Conda 环境 | 已记录，`videofusion` 尚不存在 |

当前阶段结论：论文、源码、图像/视频数据和本地权重路径均已确认，达到 **R0（资源已定位）**。Git 元数据缺失已如实记录，不影响使用本地文件快照继续复现。

## 10. 数据解压后的路径更新

`2026-06-21` 完成逐帧审计后，M3SVD 图像归档已按用户授权删除，实际可执行数据路径更新为：

```text
/home/csusai2/桌面/M3S/reproduction/data/M3SVD/train
/home/csusai2/桌面/M3S/reproduction/data/M3SVD/test
/home/csusai2/桌面/M3S/reproduction/data/M3SVD/train_no_test_overlap
```

五个被删除归档的 SHA-256 保存在 `/home/csusai2/桌面/M3S/reproduction/metrics/archive_sha256.txt`。M3SVD-Video 也已解压并通过 880 个 MP4 的首尾帧审计，实际路径为 `/home/csusai2/桌面/M3S/reproduction/data/M3SVD-Video`；原 ZIP 哈希保存于 `reproduction/metrics/video_archive_sha256.txt`，随后按用户授权删除。
