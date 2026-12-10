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
