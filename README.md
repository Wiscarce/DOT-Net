# DOF-Net V2.0

代码仓库：[Wiscarce/DOT-Net](https://github.com/Wiscarce/DOT-Net)。仓库名为 `DOT-Net`，研究模型名为 **DOF-Net V2.0**。

已实现固定一级 Haar、低频 Pixel Mapping、高频 WDRM、两路从头初始化的 Modified ResNet-18，以及融合分类头。现已增加 GenImage 数据加载、SD1.4 单源主实验与补充分组 LOGO 清单、训练集统计量和可恢复的训练入口，模型源码保持不变。

本地 CPU 验证日期：2026-12-10（Asia/Shanghai）。**52 项单元测试通过，完整 DOF-Net 合成数据训练及 checkpoint 恢复 smoke test 通过。** 数据与训练用法见 [训练流程说明](docs/training_pipeline.md)，结果快照见 [合成 smoke 摘要](docs/validation/synthetic_smoke_cpu.json)。模型数值实现与复查见 [模型实现说明](docs/implementation.md)。以上为当时的历史验证结果；当前服务器训练状态见下文。

2026-12-13 增加已核验空图片的显式排除支持后，本地 Python 3.11.15 / PyTorch 2.2.2 CPU 的 **58 项单元测试通过**，完整模型合成训练和 checkpoint 恢复检查再次通过；服务器在 e0743ee 上已完成全量索引。

默认主实验为 **SD1.4 单源训练、八生成器测试**。训练和验证只用 SD1.4 官方 train，按内容分组约 90%/10%；八个官方 val 分别作为测试子集。训练候选先对八个测试池的并集做防泄漏过滤。`configs/logo.yaml` 保留七训一测补充实验。两套配置复用现有索引，使用独立的输出目录，详细命令见 [当前训练与测试流程](docs/training_pipeline.md)。

2026-12-15 新增多进程预取、可选锁页内存和非阻塞传输，合并梯度检查的 CPU/CUDA 同步，并增加批次进度、分阶段吞吐记录和有界真实数据吞吐检查。模型和实验配置不变，运行选项可在恢复时独立设置；当前运行中的进程不会自动应用修改。用法与验证边界见 [训练性能说明](docs/performance.md)，实际加速幅度待服务器测量。

2026-12-14 本地 **65 项单元测试通过**，主实验与补充实验的完整模型合成训练、checkpoint 恢复和独立测试通过。[验证快照](docs/validation/sd14_protocol_cpu.json) 仅记录合成执行结果。

2026-12-16 19:39（Asia/Shanghai）服务器接管快照：SD1.4 单源主实验 seed 42 正在运行，已完成 14 轮（日志 epoch 0–13），latest.pt 的 next_epoch=14；当前轮内进度无法由旧版日志精确确认。best.pt 来自 epoch 12（第 13 轮），源域验证 AP/AUC=1.0、ACC=0.9999691101；尚未发现正式八生成器测试、其他种子或 LOGO 结果。训练清单、统计量和 checkpoint 指纹匹配，真实训练已启用标准化。详情见 [训练流程](docs/training_pipeline.md) 和 [服务器记录](<Server Environment.md>)。当前进程继续使用启动时的旧代码，未应用后续吞吐优化。

## 目录与文件功能

```text
DOT-Net/                           GitHub 克隆目录；本地已有目录可保持 DOF-Net
├── DOF-Net_V2.0_Experiment_Plan.md   原实验规划，保留
├── Server Environment.md           当前 RTX 5090/dot 环境、验证结果及旧实例历史
├── README.md
├── requirements.txt                依赖范围说明，不自动安装
├── .gitignore
├── configs/
│   ├── default.yaml                SD1.4 单源主实验、固定架构与路径
│   ├── logo.yaml                   七训一测补充实验，默认 ADM 留出
│   └── genimage_zero_byte_exclusions.json  17 张已核验空图片的显式排除清单
├── datasets/
│   ├── __init__.py
│   ├── manifest.py                 八生成器索引、主实验/补充实验清单及防泄漏检查
│   └── genimage.py                 RGB 缩放裁剪、训练翻转、数据集与均衡权重
├── engine/
│   ├── __init__.py
│   ├── statistics.py               训练集低频 3/高频 9 通道流式统计量
│   ├── metrics.py                  ACC、AP、AUC、分类别准确率
│   ├── trainer.py                  AdamW、调度、累积、AMP、验证选模和恢复
│   └── evaluation.py               checkpoint 身份检查、逐生成器测试与宏平均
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
│   ├── test_single_source.py        单源划分、缓存、训练恢复与八生成器测试
│   ├── test_zero_byte_exclusions.py  空图片排除、审计、恢复保护与缓存策略
│   ├── test_statistics.py           统计量参考计算、训练划分与来源绑定
│   └── test_training.py             调度、累积、选模、恢复和 worker 复现
├── scripts/
│   ├── __init__.py
│   ├── inspect_model.py            参数、尺寸、算量、耗时、CUDA 显存、可选反向
│   ├── prepare_genimage.py         复用索引并生成 SD1.4 单源主实验与补充分组 LOGO 清单
│   ├── compute_statistics.py       从最终训练清单计算标准化统计量
│   ├── train.py                    训练入口及独立的 --synthetic-smoke 模式
│   ├── evaluate.py                 独立测试入口，不参与训练选模
│   └── synthetic_data.py           八生成器合成图片夹具
└── docs/
    ├── implementation.md           WDRM 实现说明和完整验证记录
    ├── model_inspection_cpu.json    模型核心阶段实际 CPU 测量结果
    ├── training_pipeline.md        数据、统计、训练用法及本轮验证边界
    └── validation/
        └── synthetic_smoke_cpu.json 可上传的合成 smoke 结果快照
```

## 本地运行

在已有且满足 [requirements.txt](requirements.txt) 的 Python 环境中执行。已在本地 Python 3.11.15、PyTorch 2.2.2 CPU 上验证；服务器 RTX 5090 的 CUDA/BF16 验证见 [服务器环境记录](<Server Environment.md>)。脚本不会创建 Conda 环境、安装依赖或下载数据/权重。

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

输入应为 **0–255 尺度的 float32 RGB**，不可提前除以 255 或做 ImageNet Normalize。LL/2 保留分数，不转 uint8。默认配置关闭数据标准化，仅用于无真实统计量的随机输入 smoke test；正式训练入口从最终训练划分的统计量文件读取低频 3 通道、高频 9 通道参数，校验清单和预处理后自动启用标准化，无需手工修改默认 YAML。独立构造启用标准化的模型时仍须提供统计量。

分类头严格保留 `BatchNorm1d(512)`：训练 batch size 必须至少为 2；推理支持 batch size 1。训练 DataLoader 已使用 `drop_last=True`，实际处理和丢弃的抽样数会记录到日志中。

## AutoDL 环境检查

2026-12-12，用户在新 AutoDL 实例完成环境与模型检查：RTX 5090、Python 3.11.18、PyTorch 2.7.1+cu128，Conda 环境统一命名为 `dot`，项目路径为 `/root/autodl-tmp/DOT-Net`。安装命令、实测结果及数据迁移边界见 [服务器环境记录](<Server Environment.md>)。以下命令可用于后续复查。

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

激活已验证的 `dot` 环境后检查。若换到其他实例，先核验环境是否存在；不向 base 安装项目依赖。`requirements.txt` 的 PyTorch 范围已更新为 `>=2.2,<2.8`，容纳服务器已实测的 2.7.1；它不是环境锁文件，也不指定 CUDA wheel。RTX 5090 的实测组合为 2.7.1+cu128，现有 `dot` 环境直接复用，无需安装或升级。CPU CI 仍固定 2.5.1。

```bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate dot
cd /root/autodl-tmp/DOT-Net
python -m pip check
```

选定环境后：

```bash
python - <<'PY'
import importlib
import os
import sys
from pathlib import Path

print('Python executable:', sys.executable)
print('Python:', sys.version)
print('Conda env:', os.environ.get('CONDA_DEFAULT_ENV'))
for name in ('torch', 'numpy', 'yaml', 'PIL'):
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

该 CUDA 命令测量的是 FP32 模型检查。2026-12-12 用户实测：52 项单元测试通过，batch 2 完整模型 FP32 CUDA 前后向通过；另调用现有训练器完成 BF16、batch 32 的两个随机数据 AdamW 更新，峰值已分配显存约 3.20 GiB。BF16 结果来自独立检查，不是该命令的 AMP 测量；该次检查当时未覆盖真实训练和 GPU checkpoint 恢复。当前已存在真实数据训练日志与 GPU 训练 checkpoint；实际恢复执行仍未验证。脚本输出总参数、各顶层模块参数、全部中间尺寸、Conv2d/Linear MACs 与 FLOPs 估计、预热后前向耗时和 CUDA 峰值已分配显存。它不访问真实数据，也不执行训练循环。

数据准备、统计和正式训练入口现已实现，后续服务器运行命令见 [训练流程说明](docs/training_pipeline.md)。2026-12-13 用户确认数据集迁移完成，GenImage 路径为 `/root/autodl-tmp/datasets/GenImage`；2026-12-14 已索引 2,681,150 条记录，ADM 划分因 103 个组跨训练候选和测试集而停止。该 121 条冲突属于旧 ADM 留出实验；主实验现已复用索引完成八测试池冲突过滤：排除 156 条候选（109 条像素相同、47 条仅同组），随后去除 102 条候选内部重复，得到 train 291,366、validation 32,373。训练统计量 sample_count=291,366，真实训练已进行；接管时重新计算清单及统计量指纹，并核对训练、验证与测试并集无组、像素哈希或路径交叉。该检查未重新扫描全量图片内容。初始训练设置集中保存：AdamW、batch 32、30 epochs、LR/WD 均为 1e-4、cosine、2 epochs warmup，三个计划 seed 分别运行。

首次全量索引发现 17 张 0 字节图片，用户已确认对应保留压缩包条目也全部为 0 字节。默认配置现引用显式排除清单，只排除这 17 个仍为空的文件，并将路径、原因及大小记录到索引和划分的 `excluded_images`；其他坏图继续报错。清单修改后拒绝复用旧策略索引，文件恢复为非空时要求复核清单。原始图片不删除，详细处理规则见训练流程。

## 自动验证与提交范围

GitHub Actions 配置在 push/PR 时执行 CPU 单元测试和完整模型的合成 smoke；工作流使用 Python 3.11、PyTorch 2.5.1 CPU。该 CI 环境与本地实测环境分别记录，首次远程运行结果以 Actions 页面为准。

`outputs/`、数据、模型权重、日志及本机配置均不进入 Git。`docs/validation/` 仅保存小型合成诊断摘要，不包含图片、checkpoint 或可用于真实训练的统计量。仓库已进入真实数据主实验训练阶段；当前只有源域验证结果，尚未发现正式跨生成器检测性能报告。
