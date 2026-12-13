# GenImage 数据与训练流程

实现日期：2026-12-10（Asia/Shanghai）。本轮仅运行本地合成数据 smoke。`models/` 下七个 Python 源文件的 SHA-256 与开发前逐一相同，DOF-Net 结构、参数和数值约定均未修改。

## GenImage 数据加载与划分

入口 `python -m scripts.prepare_genimage --config configs/default.yaml`，读取环境文档列出的八个目录，识别 `train/{nature,ai}` 和 `val/{nature,ai}`，固定 nature=0、ai=1。路径只来自配置，数据清单使用相对路径，不移动、删除或重新复制原数据。空类别目录、不可读图片和冲突标签直接报错；不静默丢弃。

2026-12-13 用户在服务器发现 17 个 0 字节图片，并使用 7zz 核对全部对应保留归档条目也为 0 字节（ADM 6、BigGAN 4、Midjourney 3、SD1.4 3、GLIDE 1，均为官方 train/ai）。当前默认 `data.zero_byte_exclusions_file` 指向 [显式排除清单](../configs/genimage_zero_byte_exclusions.json)，路径相对于 GenImage 根目录，每项含核验原因。该清单来自用户贴回的审计结果；程序运行时确认磁盘文件仍为 0 字节，不自行重新审计压缩包。

只排除清单命中的现存空文件，保留原文件；未列出的空文件或其他坏图仍报错。清单路径缺失、越界、属于未选择的生成器，或文件已恢复为非空时均停止，要求复核清单；排除后某个类别目录没有可用图片也会停止。索引与 LOGO manifest 均保存 `excluded_images`（路径、生成器、标签、官方 split、大小及原因），索引 grouping 还保存清单指纹。缓存策略不匹配时明确要求使用新索引路径或 `--reindex`，不会悄悄复用旧排除规则。命令摘要增加 `excluded_zero_byte_images`，本实例预期为 17。

17 是全量索引排除数，不等于当前 fold 的训练样本减少数：默认 ADM 留出时，6 张 ADM 官方 train 图片本来就不进入训练/验证候选，其余 11 张影响已见生成器候选；最终划分数量还取决于去重和按组划分。合成 smoke 不使用真实数据排除清单。配置文件和清单均以项目根目录为工作目录解析。

本次排除支持已在本地 Python 3.11.15 / PyTorch 2.2.2 CPU 验证：58 项单元测试通过（含 6 项排除与缓存回归测试），完整 DOF-Net 的合成训练与 checkpoint 恢复检查通过，摘要位于本地 `outputs/validation/zero_byte_exclusions_smoke/summary.json`。模型源码未修改；用户需同步服务器后重跑真实全量索引，不能将本地夹具验证视为真实数据扫描已通过。

索引保存文件 MD5、解码后 RGB 像素 SHA-256 和真实图像的 64-bit 感知哈希。感知哈希采用 32×32 灰度 DCT 的左上 8×8，按排除 DC 后的中位数二值化；BK-tree 按 Hamming 距离查询，连通分量统一分组。可选 `data.source_groups_file` 是 JSON 映射 `{数据根目录相对图片路径: 来源组ID}`，可将同原图/提示词等记录合入同组。仅凭哈希无法证明来源完全独立；没有来源元数据时不声称已完成语义级来源排查。

每个 LOGO fold：

1. 训练候选只取七种已见生成器的官方 `train`，完全不取留出生成器的训练图片。
2. 从候选中按内容/来源组划出验证集。各生成器/类别先按固定 seed 的哈希顺序选择验证组，再取选中组的并集，确保跨生成器的共享组也不跨训练与验证。分组后任一生成器/类别为空则拒绝继续。
3. 留出生成器的官方 `val` 在本项目中作为独立测试集；已见生成器的官方 `val` 不用于训练或选模。这是对本地 GenImage 目录与规划的明确对应，不假设另有 `test` 文件夹。
4. 候选训练数据和测试数据存在 exact、近重复或来源组交叉时报告冲突并停止，不把官方数据重新随机打散。索引保留具体路径和组号用于后续核查。

同一解码图像在一个划分内仅保留一个样本记录，记录全部原始路径与生成器归属。均衡采样先将每个“生成器×类别”池赋予相同概率，再在池内均匀选择唯一图片；具有多重归属的真实图片合计其池权重。实现为带放回的加权采样，类别和生成器在期望上均衡，不保证每个 minibatch 恰好各半，不复制或删除原图来平衡类别。

`validation_fraction=0.1`、Hamming 阈值 4、bicubic 插值、水平翻转概率 0.5 是规划未具体规定的工程默认值，已集中写入 YAML。小型夹具每池只有四组，因此验证至少取一组，得到的实际比例高于 10%；真实数据也以保存清单的实际计数为准。

索引只需构建一次，可以复用于八个 fold；已有索引会核对生成器、感知哈希阈值和来源映射指纹。需要重新扫描时显式加 `--reindex`。全量索引与去重没有在真实百万级数据上执行，本轮不声称其耗时或吞吐已经验证。

## 预处理与训练集标准化统计量

`datasets/genimage.py` 使用 Pillow 解码并转 RGB，保持宽高比将短边缩放至 256，按 floor 偏移中心裁剪为 256×256，转 CHW float32，数值保持 0–255。不除以 255，不做 ImageNet Normalize，不自动旋转 EXIF 或调整 ICC。训练仅加入水平翻转，验证与统计量计算不增强。

翻转由 seed、epoch、样本路径确定；在同一 epoch 内重复抽到同一图片使用相同翻转。没有持久 worker，epoch 变化在新 loader 创建前传入 dataset，支持 worker 数量改变和 epoch 边界恢复。

`python -m scripts.compute_statistics --config configs/default.yaml`：

- 只遍历最终训练清单中的每张唯一图像一次，不使用均衡采样、不翻转、不读取验证或测试图像。
- 严格调用现有 Haar 和 Pixel Mapping：低频在 `PM(LL/2)` 后统计三通道；高频在标准化/WDRM 前按 LH RGB、HL RGB、HH RGB 顺序统计九通道。
- 特征运算沿用模型精度，通道均值、M2 和合并使用 float64 Welford 算法，标准差为总体标准差（除以像素总数），不使用 Bessel 校正。
- JSON 保存 fold、训练记录指纹、变换配置、样本数、每通道像素数、通道顺序及统计量指纹。训练入口拒绝来源划分、预处理、通道顺序或计数不匹配的统计量，并自动启用模型原有标准化 buffer。

默认配置中 `normalization.enabled=false` 仍用于独立随机模型检查。真实训练不直接沿用该开关，而是要求统计量文件存在并验证来源后生成 `enabled=true` 的解析配置。训练过程中不重新拟合均值/标准差；完整统计量和解析配置随 checkpoint 保存。

## 训练脚本

`engine/trainer.py` 每次运行一个 fold、一个 `training.random_seed`。正式参数保持规划：AdamW，LR/WD=1e-4，30 epochs，CrossEntropy，batch 32，2 epochs 线性 warmup 后 cosine，验证集 pooled AP 选模，patience=5。阈值固定为 AI 概率 >=0.5，不用测试集调参。规划的 42、123、2026 三个 seed 需分别运行，不会因配置中列出 seed 清单就自动启动三场训练。

两次 warmup epoch 的 LR 分别为 base×1/2、base，之后从 base 开始余弦衰减；调度器在每个 epoch 结束后步进。每个 minibatch 至少两张，DataLoader `drop_last=True` 满足原分类头的 BatchNorm1d；日志记录抽样次数、丢弃抽样数和实际处理样本数。若使用 batch 16、`accumulation_steps=2`，标称有效 batch 为 32。累积末组不足设定次数时按实际组内样本总数归一化，不缩小其梯度；梯度累积不能使 BatchNorm 等价于一次大 batch。

CUDA 支持 fp16 GradScaler 或 bf16 autocast，设备不可用或不支持 BF16 时明确报错。CPU smoke 显式使用 fp32，不静默把 CUDA AMP 改成 CPU 运行。确定性模式的 CUBLAS workspace 设置仅作用于当前 Python 进程，不改变 Conda、驱动或服务器持久配置。截至 2026-12-12，用户在 RTX 5090 / dot / PyTorch 2.7.1+cu128 上通过 52 项单元测试、完整模型 FP32 CUDA 前后向，以及调用 train_epoch 的 BF16 batch 32 两次随机数据 AdamW 更新检查（未启用真实数据标准化，峰值已分配显存约 3.20 GiB）。真实数据训练、完整 train_run 的 GPU checkpoint 保存与恢复尚未验证；详细记录见 [服务器环境文档](<../Server Environment.md>)。

输出按 `<held_out>_seed<seed>` 分目录：

```text
outputs/checkpoints/ADM_seed42/
├── latest.pt                  每个 epoch 的完整恢复状态
└── best.pt                    验证 AP 严格提升时保存
outputs/logs/ADM_seed42/
├── resolved_config.yaml       实际启用统计量的配置
├── run_metadata.json          数据/统计量指纹、运行类型与版本
└── history.jsonl              LR、loss、AP、AUC、ACC、实际样本/步数
```

恢复状态含模型（包括 BN 和标准化 buffer）、AdamW、LR scheduler、GradScaler、Python/NumPy/Torch/CUDA RNG、下一个 epoch、最佳 AP、early stopping 计数及历史。恢复时检查配置、fold、统计量、运行种类与设备类型，拒绝混用数据或训练设置。恢复精度承诺是 **epoch 边界**；不实现 minibatch 中断恢复。推理应从自己生成的 checkpoint 的 `resolved_config` 建模、加载 `model` 并调用 `.eval()`。

## 本地合成 smoke 命令

在项目根目录使用已存在的本地解释器，无需安装依赖：

```bash
python -m unittest discover -s tests -v
python -m scripts.train --synthetic-smoke
```

smoke 生成八个生成器共 96 张随机 PNG，索引后划为训练 42、验证 14、测试 4（其余为不参与该 fold 的图像）。使用全部 42 张训练图计算统计量，随后用完整 DOF-Net 执行两段合成诊断，每段两次 microbatch 前后向、一次 AdamW 更新，并在第一段后保存和恢复。

诊断覆盖两个 epoch 编号，总计两次优化器更新；显式将 epochs=2、batch=2、accumulation=2、warmup=0、precision=fp32、每段最多两个训练 batch，均来自 `smoke` 配置。它是有界诊断，不是缩小后冒称完整训练，也不提供真实检测结论。

生成图像和临时 checkpoint 随 smoke 工作目录自动清理；仅保留 `outputs/synthetic_smoke/summary.json` 和 `statistics.synthetic.json`，不能将这些合成统计量用于真实训练。

## 本轮验证结果

- 全量 52 项单元测试通过，其中原有模型测试 32 项，新增数据/统计/训练测试 20 项。
- 训练统计量与独立 NumPy Haar/映射参考、总体均值与标准差计算一致；拒绝在验证、测试或增强 dataset 上拟合。
- 实际文件重复、标签冲突、近重复分组和来源组冲突检查通过。移除测试图不影响训练与验证。
- worker=0 与 worker=1 的采样顺序和翻转张量一致。
- 训练器的连续运行与中途保存后恢复得到逐值相同的权重、LR 状态及完整日志；该严格对照使用轻量分类器验证训练状态管理，完整 DOF-Net 另由 CLI smoke 验证前后向及恢复。
- 梯度累积（含不足设定次数的末组）与直接 SGD 参考一致；warmup、cosine、AP 选模、early stopping、配置不匹配拒绝均通过。
- 实际 CLI 的索引构建、缓存读取和统计量计算，在合成目录上执行成功。
- 模型参数量保持 **22,883,139**；所有模型源码的 SHA-256 保持不变。

合成 smoke 的 loss、AP/AUC 只说明流水线可执行，不能评价检测质量。服务器真实目录、真实数据重复/坏图、CUDA AMP、24 GB 上目标 batch 的显存和正式训练结果尚未验证。未安装依赖、未连接或修改服务器、未执行 Git push。

## 后续 AutoDL 命令（本轮未执行）

先按 README 核对现有解释器和分配的 GPU。进入实际 DOF-Net 根目录，检查 YAML 的数据路径、fold、来源元数据和输出目录后：

```bash
# 第一次扫描或明确重建索引；只读原始图片，写入配置中的输出目录。
python -m scripts.prepare_genimage --config configs/default.yaml

# 检查生成的 manifest 和来源冲突后，拟合该 fold 的训练统计量。
python -m scripts.compute_statistics --config configs/default.yaml

# 以下为后续获准正式训练时的启动方式，本轮没有运行。
python -m scripts.train --config configs/default.yaml --device cuda

# 同一配置的 epoch 边界恢复。
python -m scripts.train --config configs/default.yaml --device cuda --resume outputs/checkpoints/ADM_seed42/latest.pt
```

切换 fold 时同时修改 held-out 名称、manifest_path 和 statistics_path；切换随机种子时修改 training.random_seed。各 seed 共享同一冻结数据划分和统计量，输出自动分目录。需要保留已有实验时使用新的 checkpoint/log 输出根目录，训练脚本会拒绝无 resume 覆盖已有运行。
