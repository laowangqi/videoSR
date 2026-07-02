# VideoFusion 论文—源码—配置差异

## 配置差异总表

| 项目 | 论文 | 官方源码/YAML | 本次处理 | 影响 |
|---|---|---|---|---|
| 训练时间窗口 | `T=7` | train YAML 为 `num_frame: 6` | code-faithful 保留 6；paper-faithful 设 7 | 时序上下文和显存不同 |
| 验证/测试窗口 | `T=25` | train YAML 的 val 为 10；test YAML 为 7 | 两套配置分别保留源码值或设 25 | 数值和速度不可直接混比 |
| 训练 epoch | 20 | 10 | paper-faithful 设 20 | 优化步数不同 |
| scheduler 最低学习率 | `1e-5` | `eta_min: 1e-6` | 两套配置分别维护 | 收敛轨迹不同 |
| 模块/通道 | `[2,2,4]` / `[32,64,128]` | `num_blocks=[2,2,4]`，`num_features=32` | 保持 | 基本一致 |
| 优化器 | AdamW，betas `[0.9,0.999]`，lr `1e-4` | 一致，另有 weight decay `1e-5` | 保持并披露额外 weight decay | 论文未明确 weight decay |
| `lambda_int/grad/color` | 15/1/100 | `Fusion_loss.forward` 默认参数硬编码 | 保持 | 与论文数值一致，但不由 YAML 控制 |
| `lambda_sf` | 10 | `Fidelity_loss` 内部强度和梯度各硬编码 10 | 保持 | 大体对应，但实现拆项不同 |
| `lambda_var` | 100 | YAML 无 weight，模型默认 `weight_consist=10` | paper-faithful 显式设 100；code-faithful 保留缺省 10 | 官方配置与论文相差 10 倍 |
| `consistency_opt.weight` 构建 | 论文只规定权重 | `VideoFusionModel` 想读取 weight，但 `build_loss()` 会把 weight 传给不接收参数的 `TemporalConsistency_loss.__init__()` | `tools/repro/train_entry.py` wrapper 在构建该 loss 时移除 constructor 入参，同时保留外层乘法权重 | 不改原源码；直接运行原官方入口加 weight 会失败 |
| TensorBoard 开关 | 未涉及 | 训练循环即使 `use_tb_logger=false` 也会调用 `tb_logger.add_image()` | 降参官方训练配置启用 TensorBoard | 否则官方训练循环第 1 个 print_freq iteration 报 `NoneType.add_image` |
| 额外损失 | Eq. (13) 无 SSIM、intensity-consistency | `Fusion_loss` 总是加入两项 | 不隐瞒；原类无法通过 YAML 关闭 | paper-faithful YAML 仍是“可由官方 runner 执行的最接近配置”，不是严格公式等价 |
| loss 外层 weight | 论文按 lambda 加权 | 模型读取 `weight_fus/weight_fid`，但求和时未乘；仅 consistency weight 生效 | 报告该代码缺陷 | YAML 中添加 fusion/fidelity weight 不会生效 |
| 数据增强 | YAML `use_flip/use_rot=true` | dataset 中 `augment(...)` 两行被注释 | code-faithful 保留字段；实际不会增强 | 有效训练分布与 YAML 表面配置不同 |
| IR 通道 | 单通道 | 网络固定 3 通道 | 使用本地 replicated-RGB IR，明确标记兼容模式 | 与论文张量定义不同，但三个 IR 通道完全相同 |
| 数据规模/划分 | 训练 200 视频；测试 20 视频 | 本地解压包 train 190、test 30 | code-faithful 使用原 val；paper-faithful 使用 189 个无泄漏 train 和 30 test | 无法严格重建论文 200/20 split |
| train/test 重复 | 论文未说明 | 本地 train 与 test 重复 `0112_1705` | paper-faithful 排除该训练序列；code-faithful 不改变原行为 | 否则会产生场景泄漏 |
| 测试尾段 | 应完整评估视频 | `VideoFusionTestDataset` 对尾段使用最后 `T` 帧，导致与前一 clip 重叠，不丢帧 | 推理脚本去重保存，逐帧核对 | 若直接逐 clip 保存，同名帧可能被覆盖 |
| checkpoint 路径 | 未涉及 | test YAML 使用 Windows 反斜杠 | 两套 repro test YAML 改为绝对 Linux 路径 | 原路径在 Linux 不可靠 |
| 输出范围 | 未明确限定层 | 三路输出均 `(tanh+1)/2` | 保持 | 输出理论范围 `[0,1]` |
| 深层 BiCAM group | 应按第三尺度配置 | `co_attention_3` 使用 `groups[1]`，不是 `groups[2]` | 不改原源码 | YAML `[4,8,16]` 未完全落实 |

## 两套配置的含义

- `options/repro/*_code_faithful.yml`：尽量保留官方 YAML 的窗口、epoch、scheduler、损失调用和验证数据行为，只替换本地路径、checkpoint 路径、GPU 数和输出位置。
- `options/repro/*_paper_faithful.yml`：按论文设置窗口、epoch、学习率下限与损失目标权重；训练数据采用排除已知 test 重复序列的符号链接视图。

官方 `options.py` 会无条件把训练输出根改写为 `<root_path>/experiments/<name>`。为避免在官方源码树产生任何新文件，本次不直接执行 `VideoFusion-main/train.py`，而由 `tools/repro/train_entry.py` 调用同一 `train_pipeline()`，仅把 `root_path` 设为 `reproduction/results/training`。模型、dataset、loss 和训练循环仍来自官方源码；experiment、TensorBoard、日志、checkpoint 和 state 均落在允许目录。测试使用 `tools/repro/run_inference.py` 直接写入 `reproduction/results/`。

`tools/repro/train_entry.py` 另包含一个限定在 wrapper 内的兼容补丁：只对 `TemporalConsistency_loss` 构建过程移除 `weight` constructor 参数，避免官方配置中显式设置 `weight=100` 时崩溃；`VideoFusionModel` 后续仍按配置读取 `weight_consist` 并乘到 temporal consistency loss 上。

## 严格论文复现限制

仅依靠官方训练入口和 YAML，不能删除源码额外的 `loss_ssim` 与 `loss_intensity_consist`，也不能修复被忽略的 `weight_fus/weight_fid`。因此报告中的“paper-faithful”指论文超参数忠实、官方网络实现兼容的主实验配置；若后续启用严格 Eq. (13) 损失，将由 `tools/repro/` 中独立实现并与官方源码实验分开命名，绝不混合结果。

paper-faithful scheduler 的 `periods` 设为按 130,270 个无泄漏样本、2 GPU、每卡 batch 3、20 epochs 计算出的 434,240 iteration，使学习率在目标训练末端到达 `eta_min=1e-5`；源码忠实配置保留原始 `periods=[500000]`。
