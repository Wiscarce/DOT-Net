# 训练吞吐优化与验证

本次优化针对输入管线与 CPU/CUDA 同步，不改变模型结构、输入数值、训练划分、均衡有放回采样、batch 32、BF16、优化器、学习率、验证 AP 选模或早停规则。`models/` 和默认实验 YAML 保持原样。

2026-12-16 服务器接管：seed 42 主实验仍在运行，已完成 14 轮（epoch 0–13）。该进程于 12 月 14 日启动，未应用之后更新到服务器的 `5734ff4`，没有新版 runtime.jsonl/performance.jsonl。保持其运行；当前旧版日志不能提供轮内批次进度。短时观察到 I/O 等待及偏低 GPU 利用率，但读取量仍增长，尚未测得优化加速比。完成训练后再在空闲 GPU 上验证吞吐，详见 [训练状态](training_pipeline.md)。

## 已定位的开销与修改

1. 默认 `num_workers=0`：读取、解码、内容哈希、缩放裁剪都由主进程串行完成。新增命令行运行选项，支持多 worker 和每 worker 的有界预取；每个 worker 限制 Torch CPU 线程为 1。保留解码像素哈希校验，不以关闭完整性检查换速度。
2. 默认未锁页，且 `.to(device)` 为阻塞调用。可启用 `--pin-memory`，CUDA 路径相应使用 `non_blocking=True`。这减少主线程等待传输的机会，但未引入独立 CUDA copy stream，不宣称已完全重叠传输和计算。
3. 原来每个优化器更新都对每个参数梯度做 Python 布尔判断。CUDA 下每个判断会取回标量，造成逐参数同步。现在先在设备上汇总，再进行一次主机判断；仍逐步检查全部梯度，发现异常时定位参数并在更新前报错。
4. loss 在设备上用 float64 标量累积，训练阶段不再每批 `.item()`；验证分数在设备上暂存，结束时合并传回 CPU。只暂存 O(N) 标签与分数，不缓存图片或计算图，评价指标定义不变。
5. 新增批次进度和独立 `performance.jsonl`，包含训练/验证 wall time、images/s、等待 DataLoader 时间及 checkpoint 保存时间。`history.jsonl` 的指标格式不变。
6. 新版 PyTorch 使用 `torch.amp.GradScaler`；旧版 2.2 自动回退到原 API，不改变 BF16 下 scaler 关闭的行为。

API 依据为 [PyTorch 2.7 DataLoader 文档](https://docs.pytorch.org/docs/2.7/data.html)及 [CUDA 同步和锁页内存说明](https://docs.pytorch.org/docs/2.7/notes/cuda.html)。这里是代码层面的优化，不代表已取得 RTX 5090 上的加速测量。

## 为什么暂不使用 persistent_workers

训练每轮重建 loader，确保 worker 拿到正确 epoch，从而保持 `seed/epoch/path` 决定的翻转和 epoch 边界恢复。直接打开 persistent_workers 可能让 worker 持有上一轮 epoch。现阶段保留 `persistent_workers=False`；预取仍会在一轮内并行执行。默认按顺序返回 batch，未启用乱序加载。

## 运行选项与 checkpoint 兼容

```bash
python -u -m scripts.train --config configs/default.yaml --device cuda \
  --num-workers 4 --pin-memory --prefetch-factor 2 --progress-every 200
```

这些参数作为独立 `RuntimeOptions` 传入，不改写 YAML、`resolved_config` 或 checkpoint 的配置指纹。实际选项按启动追加记录到运行目录 `runtime.jsonl`。已有配置、数据、统计量和运行身份仍严格校验，不允许借此改变学习率、batch、数据来源或预处理。

默认不传参数时，worker 数和 pin_memory 继续使用 YAML 中的值；新增进度默认每 200 批及阶段末输出一次。`--progress-every 0` 关闭批次进度，epoch 日志和性能摘要仍保留。

从现有 checkpoint 恢复时，在原命令后追加运行选项即可：

```bash
python -u -m scripts.train --config configs/default.yaml --device cuda \
  --resume outputs/checkpoints/main/sd14_single_source_seed42/latest.pt \
  --num-workers 4 --pin-memory --prefetch-factor 2 --progress-every 200
```

同步新代码不会改变已经运行的 Python 进程。上述恢复命令只应在旧进程退出后使用，不能让两个进程写同一个运行目录。只支持已完成 epoch 的恢复；中断本轮会丢失本轮未保存的进度。若 checkpoint 已达到最大轮数或早停条件，恢复会按原规则直接结束。

独立测试也支持相同运行选项，例如：

```bash
python -u -m scripts.evaluate --config configs/default.yaml --device cuda \
  --checkpoint outputs/checkpoints/main/sd14_single_source_seed42/best.pt \
  --output outputs/evaluation/main/sd14_seed42.json \
  --num-workers 4 --pin-memory --prefetch-factor 2
```

## 在空闲服务器上测量

当前训练进行时先保持其运行；不要同时在同一 GPU 启动吞吐测试，否则既影响当前任务，也无法公平比较。代码已更新；以下测试作为后续验证步骤，本次文档维护未执行。当前训练结束后，在 dot 环境执行：

```bash
python -m unittest discover -s tests -v
```

GPU 空闲时执行下面的有界真实数据检查：

```bash
python -u -m scripts.benchmark_training --config configs/default.yaml --device cuda \
  --workers 0 2 4 8 --prefetch-factor 2 --warmup-batches 5 --batches 100 \
  --output outputs/benchmarks/sd14_input_probe_01.json
```

首组沿用 YAML 加载选项，后续各组启用 pin_memory 并分别使用指定 worker 数。每组重新初始化相同权重、优化器与随机种子，先进行 5 批真实数据热身，再测 100 批；正式数据清单、统计量只读，不加载/保存训练 checkpoint，不读测试图片，不写正式训练目录，也不安装依赖。结果中的 loss 仅用于诊断，不是正式训练或检测性能结果。

测量在阶段前后同步 CUDA，包含 worker 启动/退出、数据加载、传输、计算和参数更新。DataLoader 预取可能额外读取少量未计入训练的 batch，这是有界检查，不是完整 epoch。脚本输出只能写到 `outputs/benchmarks/` 中的新 JSON 文件。

文件系统缓存和测量顺序会影响结果。可用新输出文件名反向 worker 顺序重复比较，优先选稳定且吞吐更高的设置，而非默认选最多 worker。短窗口的 worker 启动成本较大；有需要再增大 `--batches`，同时观察 CPU/RAM、`/dev/shm` 和存储吞吐。多进程会增加内存，尤其 Windows spawn 可能复制大型 manifest，建议在目标 Linux 服务器测试实际规模。

## 如何读进度

```json
{"event":"train_progress","batches":200,"total_batches":9105,"samples":6400,"wall_seconds":120.0,"data_wait_seconds":80.0,"data_wait_fraction":0.667,"samples_per_second":53.33}
```

以上数字仅为格式示例。`data_wait_seconds` 是主线程等待 iterator 创建和 `next()` 的时间；不是纯磁盘时间，也不是 GPU 利用率。进度每次同步 CUDA 以得到可靠累计 wall time；它不会每批同步计时。验证完成摘要还包括 CPU 指标计算，训练摘要包括 worker 退出。每轮 `performance.jsonl` 中保存训练、验证和 checkpoint 时间，便于区分输入瓶颈、训练瓶颈和保存瓶颈。

如果 worker 增多后 GPU 仍长期空闲且主线程加载等待较高，再针对存储做剖析。当前没有引入重新编码、离线裁剪、关闭内容检查或数据迁移；这些需要单独验证，避免改变低层取证输入或数据来源。

## 验证边界

新增回归覆盖 worker 数和预取变化后的逐张输入/标签一致性、跨 epoch 翻转、切换 worker 后恢复的训练更新一致性、非有限梯度在参数更新前阻止执行、验证指标与直接参考一致，以及吞吐检查不写训练 checkpoint。CPU 验证不能证明 CUDA 非阻塞传输正确性、目标机器吞吐提升或网络存储可扩展性；服务器仍需执行上面的实测。

2026-12-15，本地 Python 3.11.15 / PyTorch 2.2.2 CPU：70 项单元测试通过。另将修改前 `4b4c06a` 的训练器作为独立参考，使用相同初始化、随机 0–255 RGB 和 Dropout seed，对完整 DOF-Net 各执行两次 AdamW 更新（batch 2、FP32）：损失、全部模型参数/缓冲区、优化器状态逐值完全一致。CPU profiler 显示仅梯度检查这一区域的主机标量读取从每步 135 次降至 1 次；这不是 CUDA 耗时或加速比测量。结果快照见 [performance_cpu.json](validation/performance_cpu.json)。

两套完整模型合成训练、epoch 边界 checkpoint 恢复和独立测试再次通过：主实验完成八生成器测试，补充 LOGO 完成 ADM 测试。全部使用合成 CPU 数据，未接入或干预当前服务器训练。
