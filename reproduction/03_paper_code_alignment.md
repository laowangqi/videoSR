# VideoFusion 论文与源码对齐分析

## 核查范围

- 论文：`/home/csusai2/桌面/M3S/Tang_VideoFusion-A Spatio-Temporal Collaborative Network for Multi-modal Video Fusion-CVPR2026.PDF`
- 主网络：`/home/csusai2/桌面/M3S/VideoFusion-main/basicsr/archs/videofusion_Trans_arch.py`
- Transformer 单元：`/home/csusai2/桌面/M3S/VideoFusion-main/basicsr/archs/Transformer_util.py`
- 损失：`/home/csusai2/桌面/M3S/VideoFusion-main/basicsr/losses/losses.py`
- 训练封装：`/home/csusai2/桌面/M3S/VideoFusion-main/basicsr/models/video_fusion_model.py`

以下映射依据实际 `forward()` 数据流核对，不仅依据类名推断。记输入为 `[B,T,3,H,W]`，展平时间后为 `[BT,C,H,W]`。

| 论文模块 | 论文所在章节或公式 | 源码类或函数 | 源码文件 | 输入输出形状 | 当前状态 | 差异与风险 |
|---|---|---|---|---|---|---|
| Conv3D 时序浅层特征提取 | 4.1、Fig. 4(a) | `Conv3DModule`；`VideoFusion_Trans.forward` | `videofusion_Trans_arch.py:39,452` | `[B,3,T,H,W] -> [B,C,T,H,W]`；三尺度通道为 32/64/128 | 已实现 | 每个尺度均有两层 `Conv3d`；第一尺度之后先展平时间再下采样，符合源码行为。 |
| CmDRM 差异特征注意力 | 4.2.1，Eq. (1) | `CrossModalityDiffEnhance` + `Cross_TransformerBlock` | `videofusion_Trans_arch.py:183`；`Transformer_util.py:262` | 两路 `[BT,C,h,w] -> [BT,C,h,w]` | 已实现于第 2、3 尺度 | 源码计算 `diff=suppl-x`，再以 `x` 为 query、`diff` 为 key/value；第 1 尺度没有 CmDRM。 |
| 自适应贡献权重 | 4.2.1，Eq. (2) | `CrossModalAggregation` | `videofusion_Trans_arch.py:253` | 两路 `[BT,C,h,w] -> [BT,C,h,w]` | 已实现 | 拼接后 `1x1 Conv -> 2` 个空间权重，再 sigmoid 和全局池化；权重没有 softmax 归一化，因此两者之和不受约束。 |
| Channel Attention | 4.2.1，Eq. (2) | `ChannelAttention` | `videofusion_Trans_arch.py:216` | `[BT,C,h,w] -> [BT,C,1,1]` | 已实现 | 同时使用 average/max pooling，结构类似 CBAM。 |
| Spatial Attention | 4.2.1，Eq. (2) | `SpatialAttention` | `videofusion_Trans_arch.py:237` | `[BT,C,h,w] -> [BT,1,h,w]` | 已实现 | 使用通道均值/最大值拼接与 `3x3 Conv`。 |
| CMGF | 4.2.2，Eq. (3) | `FusionModule` + `Cross_TransformerBlock` | `videofusion_Trans_arch.py:64` | IR/VI `[BT,C,h,w] -> fusion [BT,C,h,w]` | 三尺度均实现 | 源码令 `Q=ir+vi`，分别对 IR、VI 做 cross-attention 后相加，与论文公共 query 思路一致。 |
| BiCAM 邻帧交互 | 4.2.3，Eq. (4)-(6) | `CoAttentionModule` + `Co_Attention` | `videofusion_Trans_arch.py:101`；`Transformer_util.py:197` | `[B,T,C,h,w] -> [B,T,C,h,w]` | 已实现 | `attn_co=softmax(attn_prev*attn_next)`，再共同作用于前后帧 value；按通道而非空间 token 构造注意力。 |
| 首尾帧边界处理 | 4.2.3 | `CoAttentionModule.forward` | `videofusion_Trans_arch.py:121` | 首帧 prev=curr；末帧 next=curr | 已实现 | 与论文“复制当前帧作为缺失邻帧”一致；`T=1` 会在首帧访问 `i+1` 越界，合法窗口至少需 2 帧。 |
| 多层堆叠 BiCAM | 4.2.3 | `StackedCoAttention` | `videofusion_Trans_arch.py:157,418-424` | 各尺度保持 `[B,T,C,h,w]` | 已实现 | 层数为 `[4,2,2]`（深到浅对应 YAML `[2,2,4]`）；深层实例误用 `group=groups[1]`，而非 `groups[2]`。 |
| Transformer enhancement | 4.2.4 | `FusionEnhance` + `TransformerBlock` | `videofusion_Trans_arch.py:310`；`Transformer_util.py:249` | `[BT,C,h,w] -> [BT,C,h,w]` | 第 1、2 尺度实现 | 第 3 尺度融合后直接进入 BiCAM，没有独立 `FusionEnhance`。 |
| Modality unmixing | 4.2.4 | `VideoDecomposition` | `videofusion_Trans_arch.py:290` | fusion `[BT,32,H,W] ->` IR/VI 各 `[BT,32,H,W]` | 已实现 | 两个分支仅通过独立的 channel/spatial attention 分解，没有显式互斥或正交约束。 |
| fusion / infrared / visible decoder | 4.1、4.2.4 | `decoder_fusion`、`decoder_ir`、`decoder_vi` (`Decoder3D`) | `videofusion_Trans_arch.py:328,428-430` | `[BT,32,H,W] -> [B,T,3,H,W]` | 已实现 | 类名为 `Decoder3D`，但内部实际是逐帧 2D Transformer 与 `Conv2d`；最终以 `(tanh+1)/2` 限制至 `[0,1]`。 |
| intensity loss | 4.3，Eq. (7) | `Fusion_loss.loss_func_max` (`L_Intensity_Max`) | `losses.py:118,184` | 展平后的 RGB，内部取 Y | 已实现 | 默认权重 15 与论文一致。 |
| gradient loss | 4.3，Eq. (8) | `L_Gradient_Max` | `losses.py:207` | Y 通道 `[BT,1,H,W]` | 已实现 | 默认权重 1；实现分别比较 Sobel x/y 的绝对值最大目标。 |
| color loss | 4.3，Eq. (9) | `L_Color` | `losses.py:192` | fusion/VI 的 Cb、Cr | 已实现 | 默认权重 100；实现为 Cb 与 Cr 两个 L1 之和。 |
| scene fidelity loss | 4.3，Eq. (10) | `Fidelity_loss` | `losses.py:95` | 恢复 IR/VI 与 GT `[BT,3,H,W]` | 部分对应 | 强度和两个方向梯度分别硬编码乘 10；与论文 `lambda_sf=10` 大体对应，但梯度拆成两项，Y 梯度与 RGB 强度混用。 |
| variational consistency loss | 4.3，Eq. (11)-(12) | `TemporalConsistency_loss`；`VideoFusionModel.optimize_parameters` | `losses.py:65`；`video_fusion_model.py:184` | `[B,T,3,H,W] -> scalar` | 部分对应 | 恢复 IR/VI 分支分别对各自 GT；fusion 同时对 IR、VI。原 YAML 未设 weight 时模型默认 10，而论文为 100。 |
| 总损失 | 4.3，Eq. (13) | `VideoFusionModel.optimize_parameters` | `video_fusion_model.py:135` | 各标量求和 | 有额外项 | 源码额外加入 `loss_ssim` 和 `loss_intensity_consist`，论文 Eq. (13) 未列出；`weight_fus`、`weight_fid` 虽读取但实际求和时未使用。 |

## 主网络实际数据流

1. IR/VI 分别经三尺度 `Conv3DModule`；第 2、3 尺度加入 2D ResBlock、CmDRM 和自适应聚合。
2. 每一尺度通过 `FusionModule` 形成融合特征；第 1、2 尺度再经 Restormer 风格增强。
3. 最深尺度开始执行 `4 -> 2 -> 2` 层 BiCAM，并逐级上采样、加入浅层融合特征。
4. 最浅层融合特征一支直接解码 fusion，另经 `VideoDecomposition` 分为 IR/VI 后分别解码。

## 关键实现风险

- 论文输入 IR 为单通道，网络构造固定 `in_channels=3`；本地 M3SVD 红外文件是三个数值完全相同的通道。当前复现显式采用“磁盘上的 replicated-RGB 红外兼容模式”，不静默改变图像。
- `CrossModalityDiffEnhance` 的部分构造调用使用位置参数，把 `groups[i]` 传入了 `embed_dim` 位置，而 `group` 保持默认值；这与 YAML 声明并不完全一致。
- `Decoder3D` 名称会让人误以为解码阶段仍有时域卷积，实际内部只有逐帧 2D 运算。
- 源码额外损失及权重硬编码使“源码忠实”和“论文公式忠实”无法仅靠原 YAML 同时满足，详见 `reproduction/07_discrepancies.md`。
