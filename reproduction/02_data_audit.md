# M3SVD 数据集审计

生成时间：`2026-06-21T15:37:17.707137+08:00`

## 审计范围

- `/home/csusai2/桌面/M3S/reproduction/data/M3SVD/train`
- `/home/csusai2/桌面/M3S/reproduction/data/M3SVD/test`
- `/home/csusai2/桌面/M3S/VideoFusion-main/dataset/M3SVD/val`

脚本不预设 split 名称，按四类模态目录自动发现。四路列表独立计数和比较，不使用 `zip(...)` 配对。

## 总体结论

- 发现 split：3 个
- 序列记录：229 个
- 完整性失败：0 个
- 训练窗口：T=7；测试窗口：T=25

| 模态 | 文件数 | 成功解码数 | 通道统计 | 三通道复制/非复制 | dtype 统计 | 尺寸统计 |
|---|---:|---:|---|---|---|---|
| infrared_Enhance | 153977 | 153977 | `{"3": 153977}` | 153977/0 | `{"uint8": 153977}` | `{"480x640x3": 153977}` |
| visible_Enhance | 153977 | 153977 | `{"3": 153977}` | 0/153977 | `{"uint8": 153977}` | `{"480x640x3": 153977}` |
| infrared_noise | 153977 | 153977 | `{"3": 153977}` | 153977/0 | `{"uint8": 153977}` | `{"480x640x3": 153977}` |
| visible_Blur | 153977 | 153977 | `{"3": 153977}` | 0/153977 | `{"uint8": 153977}` | `{"480x640x3": 153977}` |

## Split 统计

### `val`

实际路径：`/home/csusai2/桌面/M3S/VideoFusion-main/dataset/M3SVD/val`

| 模态 | 序列数 |
|---|---:|
| infrared_Enhance | 9 |
| visible_Enhance | 9 |
| infrared_noise | 9 |
| visible_Blur | 9 |

序列完整性通过：9/9。

### `test`

实际路径：`/home/csusai2/桌面/M3S/reproduction/data/M3SVD/test`

| 模态 | 序列数 |
|---|---:|
| infrared_Enhance | 30 |
| visible_Enhance | 30 |
| infrared_noise | 30 |
| visible_Blur | 30 |

序列完整性通过：30/30。

### `train`

实际路径：`/home/csusai2/桌面/M3S/reproduction/data/M3SVD/train`

| 模态 | 序列数 |
|---|---:|
| infrared_Enhance | 190 |
| visible_Enhance | 190 |
| infrared_noise | 190 |
| visible_Blur | 190 |

序列完整性通过：190/190。

## Split 重复序列

| 左侧 | 右侧 | 重复数 | 重复序列 |
|---|---|---:|---|
| `/home/csusai2/桌面/M3S/VideoFusion-main/dataset/M3SVD/val::val` | `/home/csusai2/桌面/M3S/reproduction/data/M3SVD/test::test` | 9 | 0111_1716, 0111_1753, 0111_1803, 0114_1551, 0114_1609, 0114_1611, 0115_1831, 0115_1834, 0115_1847 |
| `/home/csusai2/桌面/M3S/VideoFusion-main/dataset/M3SVD/val::val` | `/home/csusai2/桌面/M3S/reproduction/data/M3SVD/train::train` | 0 | 无 |
| `/home/csusai2/桌面/M3S/reproduction/data/M3SVD/test::test` | `/home/csusai2/桌面/M3S/reproduction/data/M3SVD/train::train` | 1 | 0112_1705 |

## 完整性错误

未发现缺失模态、帧数不等、文件名不等、空文件或解码失败。

## 红外通道说明

本表记录磁盘图像的原始通道数。官方 dataloader 使用 OpenCV color 模式读取，实际张量通道数另由真实 dataloader 探针记录。若论文单通道红外与代码三通道输入不一致，不在审计阶段静默复制或转换通道。

审计结果表明，`infrared_Enhance` 与 `infrared_noise` 的磁盘文件均为三通道 PNG，且三个通道逐像素完全相同。也就是说，本地数据把单通道红外显式存储为三通道复制形式；可见光三通道均不是复制通道。当前官方模型 `in_channels: 3` 可直接读取本地红外数据，因此本次不执行隐式通道复制或颜色转换。

## 原始数据与验证子集计数

原始解压 M3SVD 的 `train + test` 每路共 `131,526 + 22,271 = 153,797` 帧，与论文/README 总帧数一致。上表的 153,977 还包含源码内独立存放的 180 张 `val` PNG；这 180 张是 `test` 中 9 个序列的前 20 帧，不应再次计入数据集总帧数或论文指标汇总。

| split | 序列数 | 最短序列 | 最长序列 | 满足 T=7 | 满足 T=25 |
|---|---:|---:|---:|---:|---:|
| train | 190 | 38 | 1,585 | 190 | 190 |
| test | 30 | 151 | 1,350 | 30 | 30 |
| val | 9 | 20 | 20 | 9 | 0 |

源码内 `val` 只有 20 帧，不能用于论文设置的测试窗口 T=25；论文忠实测试必须使用完整 `test`。

## Split 隔离问题与兼容视图

发现 `train` 和 `test` 均包含 `0112_1705`，两侧均为 1,256 帧。进一步执行逐文件 `diff`：

| 模态 | 结果 |
|---|---|
| infrared_Enhance | train/test 字节级相同 |
| visible_Enhance | train/test 字节级相同 |
| infrared_noise | 文件名和帧数相同，但 1,256 帧内容均不同 |
| visible_Blur | 文件名和帧数相同，但 1,256 帧内容均不同 |

因此这是同一 clean 场景跨训练/测试 split 的泄漏风险，而非单纯重名。保留两个显式模式：

- 源码忠实：使用 `/home/csusai2/桌面/M3S/reproduction/data/M3SVD/train`，190 个序列；
- 论文忠实兼容视图：使用 `/home/csusai2/桌面/M3S/reproduction/data/M3SVD/train_no_test_overlap`，189 个符号链接序列，显式排除 `0112_1705`。

本地 190/30 split 仍无法严格匹配论文描述的 200/20 split；后续指标可比性必须据此降级说明。

## 官方 dataloader 真实样本

通过官方 `build_dataset` 和 `build_dataloader` 从完整训练集读取一个 batch，结果保存于 `reproduction/metrics/dataloader_probe.json`：

```text
key: 0115_1830/266/310
sequence: 0115_1830
frame_index: 266
lq_ir: shape=[1, 7, 3, 64, 64], dtype=torch.float32, range=[0.0, 0.4745098054]
lq_vi: shape=[1, 7, 3, 64, 64], dtype=torch.float32, range=[0.0, 0.3294117749]
gt_ir: shape=[1, 7, 3, 64, 64], dtype=torch.float32, range=[0.0431372561, 0.1803921610]
gt_vi: shape=[1, 7, 3, 64, 64], dtype=torch.float32, range=[0.0, 0.3411764801]
```

四个张量均为有限值。实际导入的 BasicSR 为 `/home/csusai2/桌面/M3S/VideoFusion-main/basicsr/__init__.py`。

## 解压与归档处理

完整数据位于：

```text
/home/csusai2/桌面/M3S/reproduction/data/M3SVD/train
/home/csusai2/桌面/M3S/reproduction/data/M3SVD/test
```

五个 `.7z` 在解压退出码为 0、帧数匹配、逐帧审计通过并保存 SHA-256 后，已按用户授权删除，释放约 200 GiB。原归档哈希保存在 `reproduction/metrics/archive_sha256.txt`。M3SVD-Video 后续也已完成解压、880 个 MP4 审计与哈希保存，原 ZIP 按用户授权删除。

## 阶段判定

帧级完整性、四路严格配对、窗口长度和真实 dataloader 均通过。原始 split 存在一个同场景 train/test 重叠，已用不复制数据的显式符号链接视图规避，但无法恢复论文声称的 200/20 split；这是后续严格论文数值比较的已知限制，而不是可以静默修补的缺失数据。

## M3SVD-Video 审计

视频版已解压到 `/home/csusai2/桌面/M3S/reproduction/data/M3SVD-Video`，详细机器可读结果见 `reproduction/metrics/video_audit.json` 和 `video_audit.csv`。

- train：190 个序列/路；test：30 个序列/路；四路共 880 个 MP4；
- 四路序列集合一致；
- 每个视频可由 OpenCV 打开；
- 每个视频首帧和按元数据定位的末帧均可解码；
- 四路视频帧数逐序列一致；
- 审计失败：0。

原 ZIP 哈希保存在 `reproduction/metrics/video_archive_sha256.txt`；完整审计通过后按用户授权删除 ZIP。
