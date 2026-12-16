# GenImage 主实验、补充实验与服务器操作

更新于 2026-12-16；实验协议沿用 2026-12-14 修订版。主实验为 SD1.4 单源训练、八生成器测试，补充实验为七训一测 LOGO。本文覆盖 GenImage 数据准备、训练与独立测试。外部数据集加载器、JPEG/尺寸偏差控制实验留待后续实现。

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

## 服务器当前阶段（2026-12-16 接管快照）

截至 2026-12-16 19:39（Asia/Shanghai），当前目录为 `/root/autodl-tmp/DOT-Net`，main 提交 `5734ff4`。主实验 seed 42 的进程 PID 87089 于 2026-12-14 16:47 启动，使用 `dot` 的 Python 3.11.18、PyTorch 2.7.1+cu128、RTX 5090、CUDA/BF16。默认终端 Python 指向 base 3.12.3，后续开发和验证须明确使用 `/root/miniconda3/envs/dot/bin/python` 或激活 dot。保持当前训练运行，不启动第二个进程写入同一目录。

已存在并核验的产物：

- 共用索引 `outputs/manifests/genimage_index.json`，准备日志记录 2,681,150 条有效记录；本次未重扫索引或全量图片。
- 主实验清单 `outputs/manifests/main/sd14.json`：train 291,366、validation 32,373；八个测试子集按配置顺序为 ADM 12,000、BigGAN 12,000、Midjourney 11,998、VQDM 12,000、GLIDE 12,000、SD1.4 12,000、SD1.5 15,990、Wukong 11,999。
- 冲突审计：过滤 156 条候选（109 条 exact_pixels、47 条 group_only，涉及 132 个组），再去除 102 条候选内部重复；17 张显式排除文件仍为 0 字节。
- 训练统计量 `outputs/statistics/main/sd14.json`：sample_count=291,366、fit_split=train、augmentation=false。重新计算的清单、统计量及训练记录指纹均匹配；训练/验证/测试并集之间的组、像素哈希和路径交叉均为零。
- `outputs/validation/real_data_bf16_smoke.json` 记录真实训练数据两个 AdamW 更新通过；此项是有界诊断，不是正式测试结果。
- `outputs/logs/main/sd14_single_source_seed42/history.jsonl` 记录完成 14 轮（epoch 0–13）；`latest.pt` 于 12 月 16 日 16:22 保存，next_epoch=14、bad_epochs=1，checkpoint 身份与配置/清单/统计量一致。推断正在第 15 轮，但旧版日志没有批次进度，不能确认当前批次或训练/验证阶段。
- `best.pt` 于 12 月 16 日 12:45 保存，来自 epoch 12（第 13 轮），源域验证 AP/AUC=1.0、ACC=0.9999691101。验证指标不能代表八生成器泛化性能。

主实验配置、解析配置与文档协议一致：SD1.4 单源训练、八生成器测试、验证 AP 选模，标准化已自动启用。未发现正式八生成器测试报告、seed 123/2026 或补充 LOGO 训练产物。真实 CUDA checkpoint 已可在 CPU 上读取并核对；实际恢复训练尚未验证。

当前进程启动时 checkout 为 `4b4c06a`，12 月 16 日更新到 `5734ff4` 的吞吐优化不会自动应用于它；未生成新版 runtime.jsonl/performance.jsonl。短时采样出现 I/O 等待和较低 GPU 利用率，同时读取量仍增长，只能提示潜在输入瓶颈，不能据此认定卡死或量化加速空间。

后续先等待当前训练按既定 epoch/早停规则结束，再核验最终 checkpoint，并独立测试验证 AP 选出的 best.pt。下列为后续测试入口，本次接管未执行：

```bash
/root/miniconda3/envs/dot/bin/python -u -m scripts.evaluate --config configs/default.yaml --device cuda \
  --checkpoint outputs/checkpoints/main/sd14_single_source_seed42/best.pt \
  --output outputs/evaluation/main/sd14_seed42.json
```

测试入口核对 checkpoint 和 manifest 指纹，使用 checkpoint 内训练统计量及预处理，无测试增强，不调整阈值，不回写模型或选取最优测试 epoch。输入 checkpoint 必须来自可信训练运行。数据清单与训练统计量已经生成，无需再次准备；未来只有在确有数据或协议变更需求时才重新准备，不能覆盖当前运行使用的产物。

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

临时图片和 checkpoint 随合成工作目录清理，仅保留 summary.json、statistics.synthetic.json。真实数据加载、归一化和 BF16 训练已有服务器产物；优化后吞吐与实际 CUDA 恢复仍待验证。历史随机 GPU/BF16 检查见 [环境记录](<../Server Environment.md>)。

2026-12-14 本地 Python 3.11.15 / PyTorch 2.2.2 CPU 完成 65 项单元测试，两套完整 DOF-Net 合成训练、恢复和独立测试均通过。摘要见 [验证快照](validation/sd14_protocol_cpu.json)。该记录为当时状态；服务器现已完成主实验清单、统计量并运行真实训练，见上方接管快照。
