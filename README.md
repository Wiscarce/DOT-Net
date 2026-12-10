# DOF-Net V2.0

代码仓库：[Wiscarce/DOT-Net](https://github.com/Wiscarce/DOT-Net)。仓库名为 `DOT-Net`，研究模型名为 **DOF-Net V2.0**。

已实现固定一级 Haar、低频 Pixel Mapping、高频 WDRM、两路从头初始化的 Modified ResNet-18，以及融合分类头。现已增加 GenImage 数据加载、分组 LOGO 清单、训练集统计量和可恢复的训练入口，模型源码保持不变。

本地 CPU 验证日期：2026-12-10（Asia/Shanghai）。**52 项单元测试通过，完整 DOF-Net 合成数据训练及 checkpoint 恢复 smoke test 通过。** 数据与训练用法见 [训练流程说明](docs/training_pipeline.md)，结果快照见 [合成 smoke 摘要](docs/validation/synthetic_smoke_cpu.json)。模型数值实现与复查见 [模型实现说明](docs/implementation.md)。未开展真实数据正式训练。

## 目录与文件功能

```text
DOT-Net/                           GitHub 克隆目录；本地已有目录可保持 DOF-Net
├── DOF-Net_V2.0_Experiment_Plan.md   原实验规划，保留
├── Server Environment.md           原服务器记录，保留
├── README.md
├── requirements.txt                依赖范围说明，不自动安装
├── .gitignore
├── configs/
│   └── default.yaml                固定架构、训练参数、数据/输出路径
├── datasets/
│   ├── __init__.py
│   ├── manifest.py                 八生成器索引、MD5/感知哈希、分组 LOGO 划分
│   └── genimage.py                 RGB 缩放裁剪、训练翻转、数据集与均衡权重
├── engine/
│   ├── __init__.py
│   ├── statistics.py               训练集低频 3/高频 9 通道流式统计量
│   ├── metrics.py                  ACC、AP、AUC、分类别准确率
│   └── trainer.py                  AdamW、调度、累积、AMP、验证选模和恢复
├── models/
│   ├── __init__.py                  导出主要模型类
│   ├── config.py                    YAML 加载与固定架构校验
│   ├── wavelet.py                   固定 Haar，输出 LL/LH/HL/HH
│   ├── pixel_mapping.py             float64 运算的两位小数最近偶数舍入映射
│   ├── wdrm.py                      MaskedDWConv、INCR、共享映射、IDCR、融合
│   ├── backbone.py                  无 MaxPool、3×3 stride-1 stem 的 ResNet-18
│   └── dofnet.py                    完整模型、训练统计量缓冲区、特征输出接口
├── tests/
│   ├── __init__.py
│   ├── helpers.py                   可控随机种子、有限值和梯度检查
│   ├── test_wavelet.py              方向符号、重建、能量、RGB、边界
│   ├── test_pixel_mapping.py        NumPy 参考、四分之一像素、半值及精度
│   ├── test_wdrm.py                 共享实例、反射边界、mask、相关性、梯度
│   ├── test_dofnet.py               结构、特征、前后向、标准化、权重恢复
│   ├── data_fixture.py             合成数据测试夹具
│   ├── test_genimage.py             目录、标签、去重、防泄漏、变换和采样
│   ├── test_statistics.py           统计量参考计算、训练划分与来源绑定
│   └── test_training.py             调度、累积、选模、恢复和 worker 复现
├── scripts/
│   ├── __init__.py
│   ├── inspect_model.py            参数、尺寸、算量、耗时、CUDA 显存、可选反向
│   ├── prepare_genimage.py         只读索引并生成分组 LOGO 清单
│   ├── compute_statistics.py       从最终训练清单计算标准化统计量
│   ├── train.py                    训练入口及独立的 --synthetic-smoke 模式
│   └── synthetic_data.py           八生成器合成图片夹具
└── docs/
    ├── implementation.md           WDRM 实现说明和完整验证记录
    ├── model_inspection_cpu.json    模型核心阶段实际 CPU 测量结果
    ├── training_pipeline.md        数据、统计、训练用法及本轮验证边界
    └── validation/
        └── synthetic_smoke_cpu.json 可上传的合成 smoke 结果快照
```

## 本地运行

在已有且满足 [requirements.txt](requirements.txt) 的 Python 环境中执行。已在本地 Python 3.11.15、PyTorch 2.2.2 CPU 上验证；CUDA 尚未验证。脚本不会创建 Conda 环境、安装依赖或下载数据/权重。

```bash
git clone git@github.com:Wiscarce/DOT-Net.git
cd DOT-Net
python -m unittest discover -s tests -v
python -m scripts.inspect_model --device cpu --backward
python -m scripts.train --synthetic-smoke
```

已有本地 checkout 时，直接进入其根目录后运行 Python 命令。也可以直接执行 `python scripts/inspect_model.py --device cpu --backward`。先确认 `python` 指向正确解释器。

```python
import torch
from models import DOFNet

torch.manual_seed(42)
model = DOFNet().eval()
x = torch.randint(0, 256, (2, 3, 256, 256)).float()
with torch.no_grad():
    logits = model(x)  # [2, 2]; 类别 0=nature/real，1=AI-generated
    result = model(x, return_features=True)
    # result: logits [2,2], low_features [2,512],
    #         high_features [2,512], fused_features [2,1024]
    debug = model(x, return_intermediates=True)
    ll, lh, hl, hh = model.dwt(x)
    low = model.encode_low(ll)         # 仅运行低频分支
    high = model.encode_high(lh, hl, hh)  # 仅运行高频分支
```

输入应为 **0–255 尺度的 float32 RGB**，不可提前除以 255 或做 ImageNet Normalize。LL/2 保留分数，不转 uint8。默认配置关闭数据标准化，仅用于无真实统计量的随机输入 smoke test；正式实验前必须在训练划分上计算并填写低频 3 通道、高频 9 通道的统计量，然后设置 `normalization.enabled: true`。启用但缺统计量会报错。

分类头严格保留 `BatchNorm1d(512)`：训练 batch size 必须至少为 2；推理支持 batch size 1。训练 DataLoader 已使用 `drop_last=True`，实际处理和丢弃的抽样数会记录到日志中。

## AutoDL 环境检查

以下是供服务器端执行的只读命令，本轮未远程执行。环境文档沿用旧项目 `Beyound-Semantics` 的记录，其项目目录不能直接当作 DOF-Net 服务器目录。先进入实际同步的 DOF-Net 根目录。

```bash
cat /etc/os-release
uname -a
conda info --envs
command -v python
python --version
nvidia-smi
nvcc --version
df -h /root/autodl-tmp
```

先从 `conda info --envs` 中选择并核实已有解释器；不假设某个项目环境存在，不执行 `conda create`、`pip install` 或修改 base。选定环境后：

```bash
python - <<'PY'
import importlib
import os
import sys
from pathlib import Path

print('Python executable:', sys.executable)
print('Python:', sys.version)
print('Conda env:', os.environ.get('CONDA_DEFAULT_ENV'))
for name in ('torch', 'torchvision', 'numpy', 'yaml'):
    try:
        module = importlib.import_module(name)
        print(name, getattr(module, '__version__', 'unknown'))
    except Exception as error:
        print(name, type(error).__name__, str(error))

import torch
print('CUDA runtime:', torch.version.cuda)
print('CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
    print('VRAM bytes:', torch.cuda.get_device_properties(0).total_memory)
    print('BF16 supported:', torch.cuda.is_bf16_supported())

from models.config import load_config
root = Path(load_config()['data']['genimage_root'])
print('Configured GenImage:', root, 'exists:', root.is_dir())
if root.is_dir():
    print('Top-level directories:', sorted(p.name for p in root.iterdir() if p.is_dir()))
PY
```

无 GPU 开机模式下 CUDA 不可用不等于 PyTorch 安装有误；本模型核心不依赖 torchvision。上述数据检查只列目录，不扫描或修改图像。

## AutoDL 模型测试

在正确解释器、实际 DOF-Net 根目录中执行：

```bash
python -m unittest discover -s tests -v
python -m scripts.inspect_model --config configs/default.yaml --device cpu --backward
```

GPU 分配后再执行：

```bash
python -m scripts.inspect_model --config configs/default.yaml --device cuda --batch-size 2 --backward --output outputs/model_inspection_cuda.json
```

CUDA 命令测量的是 FP32 模型检查；本轮没有执行 CUDA、AMP 或目标 batch size 32 的显存验证。脚本输出总参数、各顶层模块参数、全部中间尺寸、Conv2d/Linear MACs 与 FLOPs 估计、预热后前向耗时和 CUDA 峰值已分配显存。它不访问真实数据，也不执行训练循环。

数据准备、统计和正式训练入口现已实现，后续服务器运行命令见 [训练流程说明](docs/training_pipeline.md)。本轮只执行合成 smoke，不执行这些真实数据命令。初始训练设置集中保存：AdamW、batch 32、30 epochs、LR/WD 均为 1e-4、cosine、2 epochs warmup，三个计划 seed 分别运行。

## 自动验证与提交范围

GitHub Actions 配置在 push/PR 时执行 CPU 单元测试和完整模型的合成 smoke；工作流使用 Python 3.11、PyTorch 2.5.1 CPU。该 CI 环境与本地实测环境分别记录，首次远程运行结果以 Actions 页面为准。

`outputs/`、数据、模型权重、日志及本机配置均不进入 Git。`docs/validation/` 仅保存小型合成诊断摘要，不包含图片、checkpoint 或可用于真实训练的统计量。仓库目前是实现与合成验证阶段，尚无正式检测性能结果。
