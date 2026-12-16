# DOF-Net 服务器环境与验证记录

更新日期：2026-12-16（Asia/Shanghai）。本次助手已直接在服务器完成接管核验：当前 checkout 为 main / `5734ff4`，SD1.4 主实验 seed 42 正在运行，已完成 14 轮；详细数据、checkpoint 与未验证边界见 [训练流程](docs/training_pipeline.md)。12 月 12–14 日的用户贴回结果保留为历史记录，本次未重跑历史测试、安装依赖或操作训练进程。全量索引最初对应服务器提交 `e0743ee`。

## 1. 项目与环境命名

| 项目 | 当前约定或实测值 |
|---|---|
| 代码仓库 | [Wiscarce/DOT-Net](https://github.com/Wiscarce/DOT-Net) |
| 研究模型 | DOF-Net V2.0 |
| 本地目录 | `D:\AIGID Research\DOF-Net` |
| 服务器项目根目录 | `/root/autodl-tmp/DOT-Net`，已在该目录完成检查 |
| Conda 环境名 | **dot**，后续统一保持此名称 |
| Conda 环境路径 | `/root/miniconda3/envs/dot` |
| Python 解释器 | `/root/miniconda3/envs/dot/bin/python` |
| GenImage 配置路径 | `/root/autodl-tmp/datasets/GenImage`；2026-12-13 用户确认迁移完成，八生成器目录与加载器一致，32 个类别目录及每目录一张图片抽查通过；全量内容仍待核验 |

仓库根目录实际文件名为 `Server Environment.md`，继续使用该文件，不另建大小写或下划线变体。旧项目 `Beyound-Semantics` 的环境和命令仅在文末保留为历史资料。

## 2. 当前实例硬件与系统

| 项目 | 用户提供的实测值 |
|---|---|
| 操作系统 | Ubuntu 22.04.4 LTS，x86_64 |
| 内核 / glibc | Linux 6.8.0-106-generic / glibc 2.35 |
| GPU | NVIDIA GeForce RTX 5090 |
| GPU 显存 | `nvidia-smi` 显示 32607 MiB（32 GB 级别） |
| NVIDIA Driver | 590.48.01 |
| `nvidia-smi` CUDA Version | 13.1，表示驱动支持的 CUDA 版本上限 |
| GPU compute capability | `(12, 0)` |
| `nproc` | 16；CPU 型号及容器 CPU 配额未单独核验 |
| `free -h` | 总内存 251 GiB、当时 available 205 GiB；容器内存限制未单独核验 |
| `/dev/shm` | 16 GiB |
| Conda | 24.4.0，安装于 `/root/miniconda3` |

磁盘是检查时的文件系统视图：`/` 为 overlay，显示总量 15T、可用 3.0T；`/root/autodl-tmp` 为网络挂载，显示总量 100T、可用 80T。**这些不是个人存储配额**；实际配额仍需查看 AutoDL 控制台。

2026-12-16 直接检查：系统 CUDA Toolkit / `nvcc` 为 12.4（V12.4.131），与 PyTorch wheel 自带 runtime 12.8 不同。不能由驱动显示的 13.1 推断已安装 Toolkit 13.1。当前使用官方 PyTorch wheel 及其 CUDA 运行时依赖，不需要为现有纯 PyTorch 模型额外安装系统 Toolkit。

## 3. 已验证的 dot 软件环境

| 软件或能力 | 实测结果 |
|---|---|
| Python | 3.11.18 |
| PyTorch | 2.7.1+cu128 |
| PyTorch CUDA runtime | 12.8 |
| NumPy | 1.26.4 |
| PyYAML | 6.0.2 |
| Pillow | 11.1.0 |
| `python -m pip check` | `No broken requirements found.` |
| `torch.cuda.is_available()` | True |
| `torch.cuda.is_bf16_supported()` | True |
| 构建架构列表 | `sm_75`, `sm_80`, `sm_86`, `sm_90`, `sm_100`, `sm_120`, `compute_120` |

选择依据：[PyTorch 2.7 官方说明](https://pytorch.org/blog/pytorch-2-7/)包含 Blackwell 与 CUDA 12.8 支持，[官方历史版本安装表](https://pytorch.org/get-started/previous-versions/)提供 2.7.1/cu128 wheel。当前代码不要求 torchvision、torchaudio 或预训练权重。

### 激活与安装

已有 `dot` 时只需激活，不要重复创建，也不要向 base 安装项目依赖：

```bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate dot
python --version
command -v python
python -m pip check
cd /root/autodl-tmp/DOT-Net
```

本次曾遇到 `CondaError: Run 'conda init' before 'conda activate'`：执行 `conda init` 修改 `.bashrc` 后，当前 shell 尚未加载初始化。上面的 `source .../conda.sh` 已用于解决该问题；不需要重建环境。

仅在其他实例尚无 `dot` 环境时，按本次安装组合创建：

```bash
source /root/miniconda3/etc/profile.d/conda.sh
conda create -n dot python=3.11 pip -y
conda activate dot
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install numpy==1.26.4 PyYAML==6.0.2 Pillow==11.1.0
python -m pip check
```

`python=3.11` 指定 minor 版本；本次实际解析为 3.11.18，不保证以后创建时解析到相同 patch。完整传递依赖以实际环境快照为准。

**依赖声明与实际环境：** 2026-12-16 将 `requirements.txt` 的 torch 上限从 `<2.6` 调整为 `<2.8`，容纳已实测的 2.7.1；未安装或升级任何依赖，CPU CI 仍固定 2.5.1。此文件是兼容范围，不是锁文件，未声明所有中间版本均已验证，也不选择 CUDA wheel。RTX 5090 复现以本节实测组合 2.7.1+cu128 为准，已有 dot 环境直接复用。默认终端指向 base Python 3.12.3，后续执行须明确使用 dot；2026-12-16 直接读取的 Python、torch、NumPy、PyYAML、Pillow 版本及 CUDA/BF16 能力与表格一致。pip check 和构建架构列表仍为 12 月 12 日记录，本次未重跑。

以下为可选环境导出步骤；截至本次检查，outputs 下未发现环境导出文件，本次未执行：

```bash
mkdir -p outputs/environment
python -m pip freeze > outputs/environment/pip-freeze.txt
conda env export -n dot --no-builds > outputs/environment/conda-dot.yaml
```

## 4. 2026-12-12 验证结果

### 4.1 基础 GPU 与单元测试

- 基础矩阵运算：FP32、BF16 前向与反向均 PASS。
- `python -m unittest discover -s tests -v`：**52 项全部通过，用时 43.773 秒**。
- 测试日志出现旧 `torch.cuda.amp.GradScaler` 的 FutureWarning，没有导致测试失败；后续 `5734ff4` 已迁移该 API，但当前运行的旧训练进程仍会显示旧警告。
- 单元测试中的训练指标来自测试夹具，不能当作真实检测性能。

### 4.2 完整模型 FP32 CUDA 检查

在项目根目录执行：

```bash
python -m scripts.inspect_model \
  --config configs/default.yaml \
  --device cuda \
  --batch-size 2 \
  --backward \
  --output outputs/model_inspection_cuda.json
```

| 检查项 | 用户贴回结果 |
|---|---|
| 输入 / logits | `[2,3,256,256]` / `[2,2]` |
| 总参数 / 可训练参数 | 22,883,139 / 22,883,139 |
| 低频 / 高频特征 | 均为 `[2,512]` |
| 融合特征 | `[2,1024]` |
| 标准化 | `normalization_enabled=false`，仅用于无真实统计量的随机输入检查 |
| 平均 eval 前向耗时 | 5.375779544313748 ms / batch，1 次预热、3 次测量 |
| eval 峰值已分配显存 | 162,322,944 bytes |
| 前后向峰值已分配显存 | 501,397,504 bytes，约 478 MiB |
| loss | 0.5793502330780029，随机输入诊断值 |
| 参数梯度 | 所有可训练参数张量均有有限、非零梯度 |

该脚本未执行 optimizer step，耗时不是完整训练吞吐。Conv2d+Linear 的估算为每图 18,080,351,232 MACs、36,160,702,464 FLOPs（乘加算 2 FLOPs），不包括其他操作，不能标为完整模型总 FLOPs。

### 4.3 BF16、batch size 32、AdamW 更新检查

用户执行了本聊天提供的临时 Python 命令，直接调用现有 `engine.trainer.train_epoch`。该检查未新增仓库脚本；不要将不支持 AMP 参数的 `inspect_model` 命令当作 BF16 检查入口。

运行条件：默认配置、seed 42、确定性模式、`CUBLAS_WORKSPACE_CONFIG=:4096:8`、4 个 CPU 线程；完整 DOF-Net、0–255 float32 随机 RGB、随机输入的交替二分类标签、BF16 autocast；AdamW 的 LR/WD 均为 1e-4，batch size 32、累积步数 1、DataLoader workers 0、无真实数据标准化。GradScaler 关闭，执行两个优化器更新，不保存训练 checkpoint。

| 检查项 | 用户贴回结果 |
|---|---|
| 处理样本 / batch / optimizer steps | 64 / 2 / 2 |
| 平均 loss | 0.7349695861339569，随机输入诊断值 |
| 分类头权重确实更新 | True |
| 更新后所有模型参数有限 | True |
| 峰值已分配显存 | 3.1991987228393555 GiB |
| 峰值预留显存 | 3.271484375 GiB |
| 状态 | PASS |

命令写出的诊断摘要路径为服务器 `outputs/bf16_batch32_smoke.json`；助手依据贴回 JSON 记录数值，未下载或独立读取服务器文件。该结果只支持上述条件下两个 BF16 训练更新可运行，不能推断真实训练吞吐、收敛、检测性能或最大可用 batch。后续保持规划中的 BF16、batch size 32，待真实数据检查后再决定是否调整。

## 5. 数据迁移与训练边界

- 用户于 2026-12-13 确认数据集迁移完成。GenImage 位于 `/root/autodl-tmp/datasets/GenImage`，本地默认配置已同步修正；用户贴回的服务器配置检查显示同一路径且目录存在。八个生成器的内部目录与加载器一致，32 个 train/val × nature/ai 目录及每目录一张图片的校验、RGB 解码均通过。尚无迁移前后完整校验和对照结果。
- 当前实例使用小写 `datasets`，旧实例使用大写 `Datasets`；Linux 路径区分大小写，应修改配置以匹配实际位置，不应为沿用旧路径移动或改名数据目录。
- 2026-12-13 全量索引首次尝试因 ADM 的 `115_adm_135.PNG` 无法解码而停止。用户随后扫描发现 17 个 0 字节图片（ADM 6、BigGAN 4、Midjourney 3、SD1.4 3、GLIDE 1，均在 train/ai），并用 `/usr/bin/7zz` 21.07 查询保留的分卷 ZIP：全部 17 个归档条目的 Size 同样为 0；不能由重新解压这些条目恢复图片内容。
- 审计输出位于服务器 `outputs/logs/genimage_zero_byte_images.txt` 与 `outputs/logs/zero_byte_archive_audit.json`。本地代码新增 [显式排除清单](configs/genimage_zero_byte_exclusions.json)，仅匹配这 17 个现存空文件；其他坏图仍报错，索引和划分记录排除原因与数量。服务器已同步该版本。
- 2026-12-14 用户贴回的日志显示已索引 2,681,150 条记录。服务器 `outputs/manifests/genimage_index.json` 的指纹为 `5da43b6d4a88225dead57e94663fff74d9505abc2c44dc9d27b9cde59c1864ae`。ADM 清单因跨划分冲突停止生成。用户提供的 `outputs/logs/ADM_conflict_audit.json` 显示，103 个重叠组涉及 121 条候选记录，其中 95 条像素完全相同，26 条只确认同组。
- 用户提供的目录树还显示 `/root/autodl-tmp/datasets/` 下的 Chameleon、DDA-COCO、ForenSynths、SynthBuster、aigc_detect_benchmark、coco2017 和 places365。这里只记录迁移完成的用户说明与目录可见性，其他数据集的样本数、内容完整性、标签和评测加载器兼容性均未核验。
- 旧实例的图像计数、压缩包和解压状态只保留为历史资料；不能当作新实例的全量核验结果。
- 默认配置关闭标准化供随机输入检查。真实训练入口会验证最终训练划分的统计量并生成启用标准化的解析配置。不能用随机输入或测试夹具统计量替代真实训练统计量。
- **2026-12-16 已核验**：主实验清单、真实训练集统计量、真实 CUDA/BF16 训练记录及 GPU 训练 checkpoint 的 CPU 读取与身份一致性。统计量 sample_count=291,366；训练已持续约两天。**仍未验证**：迁移前后全量文件一致性、冲突处理后的 LOGO 划分、实际 CUDA checkpoint 恢复、正式八生成器检测性能及多种子结果。
- 旧本地 CPU 合成 smoke 和 checkpoint 恢复记录仍见 [训练流程](docs/training_pipeline.md)；本次随机 GPU 检查不代表已在新实例重复完整恢复流程。

下一步保持当前主实验运行；结束后核验最终 checkpoint，再按 [训练流程](docs/training_pipeline.md) 独立测试 best.pt。已有主实验清单和统计量无需重新生成，LOGO 继续作为补充实验。

### 2026-12-14 实验协议更新

用户选定 SD1.4 单源训练、八生成器测试为主实验，默认配置 `configs/default.yaml`。补充 LOGO 使用 `configs/logo.yaml`。两套协议共用现有索引，主实验清单位于 `outputs/manifests/main/sd14.json`，统计量位于 `outputs/statistics/main/sd14.json`，checkpoint 和日志分别位于 `outputs/checkpoints/main/` 和 `outputs/logs/main/`。

此前 121 条冲突是旧 ADM 留出实验的审计结果。新主实验对全部八个官方 val 测试池的并集重新过滤 SD1.4 train 候选，不预设排除数量。截至 2026-12-16，服务器已完成主实验清单、统计量并运行真实训练；主实验排除 156 条冲突候选后再去除 102 条内部重复。既有索引指纹和原始文件保留。步骤见 [当前训练与测试流程](docs/training_pipeline.md)。

## 6. 维护约定

当前环境固定使用 `dot`。后续常规开发和验证由助手直接在服务器执行并报告结果，无需用户手工运行命令；未经实际证据确认的信息注明待核验。当前训练保持运行，文档维护不操作训练进程，不改变模型结构或实验协议。`outputs/` 中数据、权重、日志和环境快照不进入 Git。更新该文档并不表示已向 GitHub push 或已同步服务器代码。

## 7. 历史记录：旧 Beyound-Semantics 实例

以下内容原样保留供追溯。**整个折叠区均为旧实例历史记录，其中的项目命名、环境创建指令、数据就绪状态和待办事项不适用于当前 DOF-Net 实例；当前状态以本文件第 1–6 节为准。**

<details>
<summary>展开旧实例原始环境文档（历史内容，不作为当前操作指令）</summary>

# Server Environment & Development Configuration

> DOF-Net repository note (2026-12-10): This file is a retained historical environment record from `Beyound-Semantics`. The current repository is `git@github.com:Wiscarce/DOT-Net.git`, and the model is DOF-Net V2.0. Old project naming, clone commands and environment-creation instructions below are historical context, not commands to apply to this project. No dedicated DOF-Net server directory or Conda environment has been verified. Follow the current README and configuration; do not create/modify server environments without authorization.

> Project: **Beyound-Semantics**  
> Purpose: Document the remote server environment, software dependencies, dataset configuration, and local-to-remote development workflow.  
> Usage: This document serves as persistent context for Codex agents and future development sessions with ChatGPT.

---

## 1. Project Overview

This project aims to reproduce the paper:

**Beyond Semantic Features: Pixel-level Mapping for Generalized AI-Generated Image Detection**

The development workflow separates local code development from remote model training.

| Component | Environment | Main responsibility |
|---|---|---|
| Local development | Windows 11 | Code development, debugging, Git management |
| AI coding assistant | Codex | Code implementation and maintenance |
| Code repository | GitHub (Public) | Version control and code synchronization |
| Remote server | AutoDL | Model training, testing and evaluation |
| GPU | NVIDIA RTX 4090 D 24GB (historical configuration) | Deep learning computation |
| Dataset | GenImage | Training and cross-generator evaluation |

### Project naming conventions

- Project folder: `Beyound-Semantics`
- GitHub repository: `Beyound-Semantics`
- Remote project path (intended): `/root/autodl-tmp/Beyound-Semantics`
- Dataset root: `/root/autodl-tmp/Datasets/GenImage`

Use `Beyound-Semantics` consistently. Do not rename it to `Beyond-Semantics` or `Beyond-Semantic-Features-Reproduction`.

---

## 2. Remote Server Hardware

### 2.1 Hardware specifications

Server platform: AutoDL

| Component | Specification | Status |
|---|---|---|
| CPU | Intel Xeon Gold 6342 @ 2.80GHz | Confirmed |
| CPU sockets | 2 | Confirmed |
| Physical cores | 48 | Confirmed |
| Logical processors | 96 | Confirmed |
| Threads per core | 2 | Confirmed |
| System memory | 503 GiB | Confirmed |
| GPU | NVIDIA RTX 4090 D | Historical configuration |
| GPU memory | 24 GB | Historical configuration |
| NVIDIA Driver | 550.120 | Historical configuration |
| CUDA Toolkit | 12.4.131 | Confirmed |

Important:

The server was inspected in no-GPU boot mode. The RTX 4090 D and driver information come from previous server configuration records and must be rechecked when a GPU instance is allocated.

### 2.2 Storage

Project and dataset storage:

`/root/autodl-tmp/`

Filesystem information from the last inspection:

| Item | Value |
|---|---|
| Filesystem type | Network-mounted storage |
| Total capacity | 100 TB |
| Used space | 88 TB |
| Available space | 13 TB |
| Mount point | `/root/autodl-tmp` |

Note:

The displayed free space is filesystem-level availability, not necessarily the user's individual storage quota.

Keep source code and datasets separate.

---

## 3. Operating System and Software Environment

### 3.1 Operating system

Ubuntu 22.04 was previously assumed as the server OS, but the current `/etc/os-release` output has not yet been recorded.

The exact operating system version remains to be verified.

### 3.2 Conda environments

The following environments were found:

| Environment | Path | Purpose |
|---|---|---|
| base | `/root/miniconda3` | Default environment |
| align-dont-blend | `/root/miniconda3/envs/align-dont-blend` | Previous AIGID research |
| pgc | `/root/miniconda3/envs/pgc` | Previous PGC reproduction |
| plain | `/root/miniconda3/envs/plain` | General utilities |

The `plain` environment contains the `7z` executable.

Do not install new project dependencies into `base`.

Create a dedicated Conda environment for Beyound-Semantics after confirming the paper's implementation requirements and dependency compatibility.

### 3.3 Current base environment

The following versions were obtained from the server:

| Package | Version |
|---|---|
| Python | 3.12.3 |
| pip | 24.0 |
| PyTorch | 2.5.1+cu124 |
| Torchvision | 0.20.1+cu124 |
| NumPy | 2.1.3 |
| OpenCV | 4.13.0.92 |
| Pillow | 11.0.0 |
| SciPy | 1.17.1 |
| PyYAML | 6.0.2 |
| Matplotlib | 3.9.2 |
| TensorBoard | 2.18.0 |
| tqdm | 4.66.2 |
| Git | 2.34.1 |

These are base-environment versions, not mandatory project dependencies.

The final project environment must be independently configured and documented.

### 3.4 CUDA configuration

Current system information:

- CUDA Toolkit: 12.4.131
- PyTorch CUDA build: 12.4
- NVIDIA Driver: historically recorded as 550.120

The last inspection returned:

```text
PyTorch: 2.5.1+cu124
CUDA available: False
PyTorch CUDA: 12.4
```

This result was obtained in no-GPU boot mode.

**Important:** `torch.cuda.is_available() == False` does not necessarily indicate an incorrect PyTorch installation. The server had not allocated a GPU at the time of inspection.

Do not reinstall PyTorch merely because CUDA is unavailable in no-GPU mode.

When a GPU is allocated, verify:

```bash
nvidia-smi

python - <<'PY'
import torch

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("PyTorch CUDA:", torch.version.cuda)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print(
        "GPU memory:",
        round(
            torch.cuda.get_device_properties(0).total_memory / 1024**3,
            2
        ),
        "GB"
    )
PY
```

---

## 4. Dataset Configuration

### 4.1 Dataset root

The GenImage dataset is already downloaded and extracted.

Root directory:

```text
/root/autodl-tmp/Datasets/GenImage/
```

Do not download the dataset again unless an integrity check identifies missing files.

Do not copy the entire dataset into the Git repository.

### 4.2 Generator subsets

Eight generator subsets are available:

| Generator | Directory | Internal dataset folder |
|---|---|---|
| ADM | `ADM` | `imagenet_ai_0508_adm` |
| BigGAN | `BigGAN` | `imagenet_ai_0419_biggan` |
| Midjourney | `Midjourney` | `imagenet_midjourney` |
| VQDM | `VQDM` | `imagenet_ai_0419_vqdm` |
| GLIDE | `glide` | `imagenet_glide` |
| Stable Diffusion 1.4 | `stable_diffusion_v_1_4` | `imagenet_ai_0419_sdv4` |
| Stable Diffusion 1.5 | `stable_diffusion_v_1_5` | `imagenet_ai_0424_sdv5` |
| Wukong | `wukong` | `imagenet_ai_0424_wukong` |

### 4.3 Directory structure

Each generator follows the same logical structure:

```text
GENERATOR/
└── INTERNAL_DATASET_FOLDER/
    ├── train/
    │   ├── ai/
    │   └── nature/
    │
    └── val/
        ├── ai/
        └── nature/
```

Class labels:

```python
CLASS_TO_IDX = {
    "nature": 0,
    "ai": 1,
}
```

Use this mapping consistently throughout training and evaluation.

### 4.4 Dataset statistics

The following counts were obtained by scanning the extracted image files.

| Generator | Train AI | Train Nature | Val AI | Val Nature | Total |
|---|---:|---:|---:|---:|---:|
| ADM | 162,000 | 157,453 | 6,000 | 6,000 | 331,453 |
| BigGAN | 162,000 | 162,000 | 6,000 | 6,000 | 336,000 |
| Midjourney | 162,000 | 161,701 | 6,000 | 6,000 | 335,701 |
| VQDM | 162,000 | 162,000 | 6,000 | 6,000 | 336,000 |
| GLIDE | 162,000 | 162,000 | 6,000 | 6,000 | 336,000 |
| SD1.4 | 162,000 | 162,000 | 6,000 | 6,000 | 336,000 |
| SD1.5 | 166,000 | 153,274 | 8,000 | 8,000 | 335,274 |
| Wukong | 162,000 | 160,739 | 6,000 | 6,000 | 334,739 |
| **Total** | **1,300,000** | **1,281,167** | **50,000** | **50,000** | **2,681,167** |

Important observations:

1. Training class counts are not perfectly balanced in all generator subsets.
2. ADM, Midjourney, SD1.5 and Wukong have different AI/Nature training counts.
3. Validation data are balanced within each generator subset.
4. SD1.5 has 8,000 images per validation class; other subsets have 6,000.
5. Do not silently balance the dataset by deleting or duplicating images.
6. Any sampling or balancing strategy must be explicitly documented in the experiment configuration.

These counts should be treated as the current observed dataset inventory, not as an assertion that every image is valid or unique.

### 4.5 Archive status

The original download directories contain multi-volume ZIP archives:

```text
*.z01
*.z02
...
*.zNN
*.zip
```

The archive inventory was inspected. Sequential volume names were observed for all eight subsets.

The user has confirmed that the dataset extraction is complete and usable.

The user was advised that the original archives could be removed after verification. However, actual deletion has not yet been confirmed.

Do not assume archive deletion has occurred.

If archives are retained, do not include them in the project repository.

### 4.6 Dataset management rules

- Keep the original GenImage directory structure unchanged.
- Do not move or duplicate millions of images merely to standardize directory names.
- Access datasets through configurable root paths.
- Implement a unified dataset loader that supports all eight generator subsets.
- Keep dataset paths outside Git-tracked project files whenever possible.
- Validate file existence, image readability and class labels before training.

---

## 5. Project Directory and Storage Organization

Intended server project path:

```text
/root/autodl-tmp/Beyound-Semantics/
```

Dataset path:

```text
/root/autodl-tmp/Datasets/GenImage/
```

Recommended organization:

```text
/root/autodl-tmp/
│
├── Beyound-Semantics/
│   ├── configs/
│   ├── datasets/
│   ├── models/
│   ├── preprocessing/
│   ├── engine/
│   ├── scripts/
│   ├── tools/
│   ├── outputs/
│   ├── docs/
│   ├── AGENTS.md
│   ├── SERVER_ENVIRONMENT.md
│   ├── README.md
│   ├── requirements.txt
│   └── environment.yml
│
└── Datasets/
    └── GenImage/
        ├── ADM/
        ├── BigGAN/
        ├── Midjourney/
        ├── VQDM/
        ├── glide/
        ├── stable_diffusion_v_1_4/
        ├── stable_diffusion_v_1_5/
        └── wukong/
```

The project folder is intended to be a Git repository. The dataset directory is independent of Git.

The actual project directory rename/initialization should be verified before use.

---

## 6. Local Development and GitHub Workflow

### 6.1 Local environment

| Component | Configuration |
|---|---|
| Operating system | Windows 11 |
| Coding assistant | Codex |
| Git | 2.50.1.windows.1 |
| Code hosting | GitHub |
| Repository visibility | Public |

The local computer is used for code development and version control, not remote GPU training.

### 6.2 Development workflow

```text
Windows 11
    |
    | Codex develops and modifies code
    v
Local Git repository
    |
    | git push
    v
GitHub Public repository
    |
    | git pull
    v
AutoDL server
    |
    | Run training and evaluation
    v
Experiment logs and results
```

### 6.3 Git commands

Local initialization:

```bash
git init
git add .
git commit -m "Initial project structure"
git branch -M main
git remote add origin <GITHUB_REPOSITORY_URL>
git push -u origin main
```

Server synchronization:

```bash
cd /root/autodl-tmp/Beyound-Semantics

git clone <GITHUB_REPOSITORY_URL>
```

For an existing repository:

```bash
git pull
```

### 6.4 Git exclusion rules

The following must not be committed:

- GenImage and other large datasets
- Model checkpoints (`*.pth`, `*.pt`, `*.ckpt`)
- Training logs
- Large experiment outputs
- Temporary files
- Python cache files
- Secrets, tokens and credentials
- Server-specific private configuration

Use `.gitignore` to enforce these rules.

Public repository documentation should provide dataset download instructions and configuration examples, not redistribute large dataset files without authorization.

---

## 7. Environment Verification Commands

Use these commands when the server environment changes or when starting a new reproduction session.

### 7.1 System

```bash
cat /etc/os-release
uname -a

lscpu
free -h
df -h /root/autodl-tmp
```

### 7.2 Conda and Python

```bash
conda info --envs

which python
python --version

pip --version
pip list
```

### 7.3 PyTorch

```bash
python - <<'PY'
import sys
import torch
import torchvision

print("Python:", sys.version)
print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("CUDA runtime:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("Memory:", torch.cuda.get_device_properties(0).total_memory)
PY
```

### 7.4 NVIDIA and CUDA

```bash
nvidia-smi
nvcc --version
```

### 7.5 Dataset

```bash
ls -lah /root/autodl-tmp/Datasets/GenImage

find /root/autodl-tmp/Datasets/GenImage \
-maxdepth 3 -type d
```

---

## 8. Instructions for Codex Agents

When working on this project, follow these rules:

1. Read this document before making environment-related decisions.
2. Use the exact project name `Beyound-Semantics`.
3. Do not assume the local Windows environment has CUDA or a GPU.
4. Do not assume the remote server currently has a GPU allocated.
5. Do not interpret `torch.cuda.is_available() == False` as proof that PyTorch is incorrectly installed.
6. Do not modify the existing GenImage directory structure without explicit justification.
7. Use configurable dataset paths rather than hard-coded paths scattered throughout the source code.
8. Do not download or duplicate GenImage unnecessarily.
9. Do not install packages into the server's `base` Conda environment.
10. Do not commit datasets, checkpoints, logs or credentials to GitHub.
11. Before changing PyTorch, Torchvision or CUDA versions, inspect the existing environment and verify compatibility.
12. Clearly distinguish confirmed experimental settings from assumptions.
13. Preserve reproducibility through configuration files, random seeds, checkpoints and experiment logs.
14. If the observed server environment differs from this document, report the discrepancy and update the documentation only after confirmation.

---

## 9. Outstanding Verification Items

The following information is not fully confirmed and should be rechecked when necessary.

| Item | Current status |
|---|---|
| Ubuntu exact version | Not verified in current session |
| GPU model and availability | RTX 4090 D 24GB from historical records; current allocation must be checked |
| NVIDIA Driver 550.120 | Historical record; recheck |
| Current project directory initialization | Intended path; verify existence |
| GenImage archive deletion | Not confirmed |
| Individual image integrity | Dataset extraction confirmed usable; exhaustive image validation not documented |
| Conda environment for this project | Not yet created |

---

## 10. Maintenance

Update this document when any of the following changes:

- GPU model or memory allocation
- NVIDIA Driver or CUDA version
- Python or PyTorch environment
- Dataset root or dataset inventory
- Project directory structure
- GitHub repository configuration

Keep this document focused on server and development environment information.

Paper methodology, experimental hypotheses, model architecture and reproduction results should be maintained separately in project documentation.

**End of document.**

</details>
