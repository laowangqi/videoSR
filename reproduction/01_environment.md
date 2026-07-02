# VideoFusion 复现环境报告

## 结论

已创建名称严格为 `videofusion` 的 Conda 环境，Python 为 `3.9.25`。本地 BasicSR、项目注册模块、PyTorch CUDA、两张 RTX 4090 和依赖一致性检查均通过，达到 **R1（环境已复现）**。

环境路径：

```text
/home/csusai2/miniconda3/envs/videofusion
```

## 依赖审计

没有执行原始 `requirements.txt`。实际执行路径的依赖整理在：

```text
/home/csusai2/桌面/M3S/reproduction/environment/requirements.repro.txt
```

| 原始依赖或依赖组 | 处理 | 原因 |
|---|---|---|
| SSH `basicsr` | 不安装 | 项目已内置 `VideoFusion-main/basicsr`；外部包会遮蔽本地修改 |
| `cupy-cuda113` | 不安装 | 当前模型路径未导入 CuPy，且该包绑定 CUDA 11.3 |
| `mmcv`、`mmcls`、`mmengine` | 不安装 | 当前注册与执行路径未导入，版本组合敏感 |
| `timm==0.3.2` | 不安装 | 当前路径未导入，旧 timm 与新 torchvision 组合存在风险 |
| `triton==3.0.0` | 不单独安装 | 使用 PyTorch 2.5.1 自身解析的 `torchtriton 3.1.0` |
| `wandb` | 不安装 | 原始配置 `project: null`，复现使用本地日志和 TensorBoard |
| 本地 BasicSR | 使用 | 通过 `PYTHONPATH=/home/csusai2/桌面/M3S/VideoFusion-main` 显式优先 |

当前模型实现为纯 PyTorch 路径，没有发现必须编译的自定义 CUDA 扩展。

## 核心版本

| 项目 | 版本或结果 |
|---|---|
| Python | 3.9.25 |
| PyTorch | 2.5.1 |
| torchvision | 0.20.1 |
| PyTorch CUDA build | 11.8 |
| NVIDIA Driver | 595.71.05 |
| `torch.cuda.is_available()` | `True`（宿主机设备可见上下文） |
| GPU | 2 × NVIDIA GeForce RTX 4090，单卡 24564 MiB |
| NumPy | 1.26.4 |
| OpenCV | 4.10.0 |
| MKL | 2023.1.0 |
| `pip check` | `No broken requirements found.` |

Driver 595.71.05 报告支持 CUDA 13.2，并向后兼容 PyTorch 使用的 CUDA 11.8 runtime。系统没有独立 `nvcc`，当前代码路径也不需要编译 CUDA 扩展。

## 本地 BasicSR 证明

实际导入路径：

```text
/home/csusai2/桌面/M3S/VideoFusion-main/basicsr/__init__.py
```

以下注册目录均已成功导入：

```text
basicsr.archs
basicsr.data
basicsr.losses
basicsr.models
```

因此没有导入 PyPI 或 SSH 来源的外部 `basicsr`。

## 安装期间发现并修复的问题

### 1. Conda 下载中断

首次创建环境时原始错误：

```text
('Connection broken: IncompleteRead(57614912 bytes read, 61274958 more expected)', ...)
```

中文分析：下载 MKL 时网络中断。保留已下载缓存并重试后创建成功。

### 2. pip 镜像 TLS 中断

原始错误：

```text
SSLError(SSLZeroReturnError(6, 'TLS/SSL connection has been closed (EOF)'))
ERROR: No matching distribution found for einops==0.6.1
```

中文分析：清华 PyPI 镜像 TLS 连接提前关闭，后一个提示是索引不可达导致的假象。改用 `https://pypi.org/simple` 后依赖安装成功。

### 3. MKL 2025 与 PyTorch 不兼容

原始错误：

```text
ImportError: .../torch/lib/libtorch_cpu.so: undefined symbol: iJIT_NotifyEvent
```

中文分析：Conda 默认选择的 `mkl 2025.0.0` 与 PyTorch 2.5.1 的 iJIT 符号依赖不兼容。将 `mkl` 固定为 2023.1.0、`intel-openmp` 固定为 2023.0.0 后，PyTorch 导入成功。

### 4. NumPy 二进制混装

原始错误：

```text
TypeError: expected np.ndarray (got numpy.ndarray)
```

中文分析：Conda 的 `numpy-base 2.0.2` 与 pip 的 NumPy 1.26.4 一度混装，导致 `torch.from_numpy` 的 C-API 类型检查失败。将 `numpy` 和 `numpy-base` 同时固定为 Conda 1.26.4 后，最小 `torch.from_numpy` 探针和 BasicSR 导入均通过。

## GPU 访问边界

受限沙箱默认没有 `/dev/nvidia*`，因此其中的 `nvidia-smi` 和 `torch.cuda.is_available()` 会失败。这不是驱动故障。沙箱外复核结果为：

```text
cuda_available True
count 2
['NVIDIA GeForce RTX 4090', 'NVIDIA GeForce RTX 4090']
```

后续 GPU 冒烟测试、推理和训练均需使用获准访问宿主机设备的执行上下文。

## 冻结文件

```text
reproduction/environment/requirements.repro.txt
reproduction/environment/conda-environment.yml
reproduction/environment/pip-freeze.txt
reproduction/environment/pip-check.txt
reproduction/environment/system-info.txt
```

这些文件记录了完整 Conda 包、pip 包、依赖检查和系统/GPU 信息。
