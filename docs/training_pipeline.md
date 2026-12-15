# GenImage 主实验、补充实验与服务器操作

更新于 2026-12-14。主实验为 SD1.4 单源训练、八生成器测试，补充实验为七训一测 LOGO。本文覆盖 GenImage 数据准备、训练与独立测试。外部数据集加载器、JPEG/尺寸偏差控制实验留待后续实现。

2026-12-15 补充：[训练性能说明](performance.md) 提供运行时 worker/预取/锁页内存选项、批次进度与吞吐测量。运行选项不改变实验配置指纹，可用于已有 checkpoint 的后续恢复；当前运行的进程不自动应用修改。

## 配置与输出隔离

| 项目 | 主实验 | 补充实验 |
|---|---|---|
| 配置 | `configs/default.yaml` | `configs/logo.yaml` |
| 协议 | `single_source` | `logo` |
| 训练来源 | SD1.4 | 除留出者外七种 |
| 测试来源 | 八种官方 val，逐生成器报告 | 留出者官方 val |
| 清单 | `outputs/manifests/main/sd14.json` | `outputs/manifests/logo/ADM.json` |
| 训练集统计量 | `outputs/statistics/main/sd14.json` | `outputs/statistics/logo/ADM.json` |
| checkpoint 根目录 | `outputs/checkpoints/main` | `outputs/checkpoints/logo` |
| 日志根目录 | `outputs/logs/main` | `outputs/logs/logo` |
| 默认 seed 42 运行名 | `sd14_single_source_seed42` | `ADM_seed42` |

两套协议共用 `outputs/manifests/genimage_index.json`。配置中的 `generators` 表示索引包含的八种生成器，主实验中 `training_generator` 单独指定 SD1.4，`evaluation_generators` 列出八种测试来源。不能把 `generators` 改成仅 SD1.4。

## 主实验的清单规则

1. 候选只选 SD1.4 官方 train 的真实和生成图片。其他七种生成器的 train 不参与拟合。
2. 固定八个官方 val 为测试池，各测试子集内部按解码像素去重，保留 `aliases` 和生成器归属。测试子集之间允许共享图片，不强制拆分官方测试池。
3. 从候选中排除与八个测试池任一同组或像素相同的记录，保留原文件，并在 `test_overlap_audit.excluded` 中记录路径、标签、组号、像素哈希和 `exact_pixels` / `group_only` 原因。
4. 对剩余候选按像素去重，再以固定 split seed 按内容组划分约 90% 训练、10% 验证。同组不得跨训练与验证。实际图片比例由组大小决定。
5. 统计量只在最终未增强训练划分计算。checkpoint 根据源域验证 AP 选取，训练入口不读取任何测试图片，分类阈值固定为 0.5。
6. 独立测试命令读取选定 checkpoint，分别计算八个生成器的 ACC、AP、AUC、balanced accuracy、real/fake accuracy。指标尺度为 0–1。

清单使用 version 2，`splits` 只含 train 和 validation，`tests` 按生成器存放八份测试记录。Dataset 的 `test/ADM`、`test/SD1.4` 等 split 名只用于独立测试。验证器检查训练、验证与整个测试并集之间的组、像素和路径冲突。

测试报告的 `macro_all` 是八种生成器指标的等权平均，`macro_seen` 是 SD1.4，`macro_unseen` 是其他七种的等权平均。不同测试子集的共享样本可能被多次评估，这不代表独立统计样本；不把它们合并后用图片数量加权代替宏平均。

划分策略参考 [GenImage §3.2](https://arxiv.org/html/2306.08571v1) 的单源训练与跨生成器评价。分组比例、清理规则和验证 AP 选模是本项目的工程选择。清理后的清单应由所有比较方法共用，不能直接将不同清理与预处理条件的论文数值当成同协议结果。

## 复用索引与排除审计

服务器 e0743ee 已完成 2,681,150 条有效图片记录的索引，指纹为 `5da43b6d4a88225dead57e94663fff74d9505abc2c44dc9d27b9cde59c1864ae`。另有 17 张图片在文件系统和保留归档中均为 0 字节，显式清单为 `configs/genimage_zero_byte_exclusions.json`。程序只排除这 17 个现存空文件，其他坏图仍报错，恢复为非空的文件要求核对排除清单。

已有索引会核对完整指纹、八生成器、pHash 阈值、来源映射和空文件排除清单。默认 `require_existing_index: true`，找不到索引会停止，不会意外重扫。只有显式 `--reindex` 才会重新扫描并写索引。协议切换不会改写已有索引，但加载和计算 JSON 指纹仍会消耗内存和时间。

旧 ADM LOGO 审计为 103 个冲突组、121 条候选，其中 95 条像素相同、26 条仅同组。该数字不适用于新主实验。pHash 以距离 4 建边后按连通分量归组，代表图片之间距离可以大于 4，不能据同组断言真实同源。

主实验自动过滤对八个测试池的冲突。补充配置 `exclude_test_overlap: true` 对单个留出测试池过滤候选。两者都在内部去重前记录排除数，`removed_exact_training_duplicates` 另计后续去重数。

## 预处理、统计量与训练

输入为 RGB、0–255 float32，短边 bicubic resize 到 256 后中心裁剪 256×256。训练加入固定 seed/epoch/path 驱动的水平翻转，验证和统计量不增强。不除以 255，不做 ImageNet Normalize。其他方法的推荐预处理需单独说明，不能将统一缩放解释为已消除原始压缩和尺寸偏差。

低频统计是 Pixel Mapping(LL/2) 后的 3 通道，高频统计是标准化和 WDRM 前的 LH RGB、HL RGB、HH RGB 共 9 通道。采用 float64 流式总体方差，保存训练记录、manifest、预处理、样本数和像素数指纹。

默认 `normalization.enabled=false` 供独立随机模型检查。训练入口必须提供与清单相符的统计量，并自动构造启用标准化的解析配置。无需手动把 YAML 开关改为 true。旧 ADM 统计量不能用于 SD1.4 主实验。

训练设置保持 AdamW、LR/WD=1e-4、30 epochs、2 epochs warmup 后 cosine、验证 AP 选模、patience=5、BF16、batch 32。训练 batch 至少 2，使用 drop_last，均衡采样带放回。seed 42、123、2026 分别运行，不自动连跑三个种子。

checkpoint 保存模型、统计量、解析配置、优化器、调度器、GradScaler、随机数状态及 epoch。只支持 epoch 边界恢复。恢复时核对配置、manifest、统计量、设备类型和运行类型，主实验与补充实验不混用 checkpoint。已有运行拒绝直接覆盖。

## 服务器当前阶段

先通过 Git 同步本地更改，保留项目、数据、压缩包、outputs 和 dot 环境。如果 `git status --short` 显示已跟踪配置或代码改动，先备份或比较该改动，再拉取，避免覆盖。代码尚未推送时仅运行 git pull 不会得到本次变更。

更新完成后在服务器项目根目录执行。

```bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate dot
cd /root/autodl-tmp/DOT-Net
python -m unittest discover -s tests -v
python -u -m scripts.prepare_genimage --config configs/default.yaml
```

当前阶段只生成清单。检查摘要中的 `protocol=single_source`、`training_generator=SD1.4`、train/validation 数量、八项 test_sizes、17 张空图及新的冲突审计。保留原索引，不传 `--reindex`，不再套用旧 `--exclude-overlap-from-seen` 命令。

核对清单后计算训练集统计量。

```bash
python -u -m scripts.compute_statistics --config configs/default.yaml
```

统计量计算会读取最终训练清单的全部图片，应等待完整完成。确认其 sample_count 与清单 train 大小一致。

后续训练启动命令如下，服务器真实数据训练尚未执行。

```bash
python -u -m scripts.train --config configs/default.yaml --device cuda
```

同配置恢复命令如下。

```bash
python -u -m scripts.train --config configs/default.yaml --device cuda \
  --resume outputs/checkpoints/main/sd14_single_source_seed42/latest.pt
```

训练完成后用验证 AP 选出的 best.pt 独立测试。

```bash
python -u -m scripts.evaluate --config configs/default.yaml --device cuda \
  --checkpoint outputs/checkpoints/main/sd14_single_source_seed42/best.pt \
  --output outputs/evaluation/main/sd14_seed42.json
```

测试入口核对 checkpoint 和 manifest 指纹，使用 checkpoint 内训练统计量及预处理，无测试增强，不调整阈值，不回写模型或选取最优测试 epoch。输入 checkpoint 必须来自可信训练运行。

## 补充 LOGO 实验

```bash
python -u -m scripts.prepare_genimage --config configs/logo.yaml
python -u -m scripts.compute_statistics --config configs/logo.yaml
python -u -m scripts.train --config configs/logo.yaml --device cuda
python -u -m scripts.evaluate --config configs/logo.yaml --device cuda \
  --checkpoint outputs/checkpoints/logo/ADM_seed42/best.pt \
  --output outputs/evaluation/logo/ADM_seed42.json
```

下一 fold 同时修改 `held_out_generator`、manifest_path、statistics_path，运行名自动按留出者变化。将自定义配置另存，避免覆盖默认 ADM 配置。每轮都重新统计本 fold 的冲突和训练统计量，底层索引继续共用。

## 本地验证与边界

```bash
python -m unittest discover -s tests -v
python -m scripts.train --synthetic-smoke
python -m scripts.train --config configs/logo.yaml --synthetic-smoke
```

默认合成模式走完整主实验流程，生成 96 张随机图片，源域拟合清单为 train 6、validation 2，每个测试子集 4 张。它完成两个 epoch 编号的有界训练和 checkpoint 恢复，并用 best.pt 对八个测试子集评估。补充模式仍为 train 42、validation 14、test 4。随机输入的指标不能评价真实检测性能。

临时图片和 checkpoint 随合成工作目录清理，仅保留 summary.json、statistics.synthetic.json。真实数据加载、归一化与训练吞吐需要在服务器验证，已完成的随机 GPU/BF16 检查见 [环境记录](<../Server Environment.md>)。

2026-12-14 本地 Python 3.11.15 / PyTorch 2.2.2 CPU 完成 65 项单元测试，两套完整 DOF-Net 合成训练、恢复和独立测试均通过。摘要见 [验证快照](validation/sd14_protocol_cpu.json)。服务器尚未执行新协议的真实数据清单与训练。
