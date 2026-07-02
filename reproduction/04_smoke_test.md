# VideoFusion 冒烟测试报告

## 结论

必要冒烟测试已通过，可以进入预训练权重推理和冒烟训练。随机初始化结果仅用于验证数据流，未作为论文复现结果解释。

## 导入与注册

在 `videofusion` 环境、`PYTHONPATH=/home/csusai2/桌面/M3S/VideoFusion-main` 下验证以下对象均可导入：

- `VideoFusion_Trans`
- `VideoFusionModel`
- `VideoFusionDataset`
- `VideoFusionTestDataset`
- `Fusion_loss`
- `Fidelity_loss`
- `TemporalConsistency_loss`

本地 `basicsr` 实际路径为 `/home/csusai2/桌面/M3S/VideoFusion-main/basicsr/__init__.py`。

## 合成输入前向

- 输入：`B=1,T=3,C=3,H=W=64`，随机初始化完整网络。
- 输出：`fusion`、`ir`、`vi` 均为 `[1,3,3,64,64]`，全部有限，无 NaN/Inf。
- 参数量：6,750,742（全部可训练）。
- 预热后平均前向时间：0.04745 秒（RTX 4090）。
- 峰值分配显存：660,567,552 bytes（约 0.615 GiB）。
- 证据：`reproduction/metrics/probe_model_synthetic_random.json`。

## 真实数据前向

样本来自 `0105_1613`，使用官方 `VideoFusionDataset` 读取并随机裁剪到 64×64：

| 模式 | checkpoint | 结果 |
|---|---|---|
| 随机初始化 | 无 | 三路形状正确、值有限；平均 0.04911 秒 |
| 本地预训练 | `net_g_latest.pth` 的 `params` | strict load 成功；三路形状正确、值有限；平均 0.04842 秒 |

证据分别为 `reproduction/metrics/probe_model_real_random.json` 和 `reproduction/metrics/probe_model_real_pretrained.json`。

## 损失、反向与 checkpoint

- `Fusion_loss`、IR/VI `Fidelity_loss`、四项 `TemporalConsistency_loss` 均为有限值。
- 总损失：76.86137。
- `backward()` 成功；450 个有梯度的参数张量全部有限。
- clip 前梯度范数：87.64508；`optimizer.step()` 后参数确实改变。
- checkpoint 保存至 `reproduction/artifacts/smoke_probe_checkpoint.pth`，`strict=True` 重新加载成功。
- 证据：`reproduction/metrics/probe_losses.json`。

## 已定位并修复的执行问题

原始英文报错：

```text
RuntimeError: Invalid device argument
```

该错误发生在训练资源探针尚未建立 CUDA 上下文时调用 `torch.cuda.reset_peak_memory_stats(torch.device("cuda:0"))`。修复为模型迁移到设备后设置 CUDA device，并向显存统计接口传入整数设备索引。修复只位于 `tools/repro/probe_losses.py`，未改官方源码；随后论文规格训练步完整通过。

## 脚本

- `tools/repro/probe_model.py`
- `tools/repro/probe_losses.py`
