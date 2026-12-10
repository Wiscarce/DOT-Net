# DOF-Net V2.0 实现与验证

日期：2026-12-10（Asia/Shanghai）。本文记录模型核心阶段的实现及 32 项模型测试。后续数据加载、统计量和训练入口已实现，当前共 52 项测试，见 [数据与训练流程](training_pipeline.md)。未进行真实 GenImage 训练，也未取得检测性能指标。

## 项目检查与环境记录

开始时根目录只有 `DOF-Net_V2.0_Experiment_Plan.md` 与 `Server Environment.md`；没有代码、配置、测试，也没有 `.git`。未初始化 Git、未提交、未 push。两个原始文档保持原样。

任务所写的 `SERVER_ENVIRONMENT.md` 和 `SERVER ENVIRONMENT.md` 都不是实际文件名；已读取实际存在的 `Server Environment.md`。该文档仍以旧项目 `Beyound-Semantics` 为背景。当前项目按用户指定命名为 DOF-Net，不套用旧项目路径或预训练设置。

| 项目 | 本地实际检查 | 服务器文档记录，未实时核验 |
|---|---|---|
| 系统 | Windows，Python platform 报告 build 26200 | OS 精确版本待核验 |
| 默认 Python | 3.13.3；缺少 torch/numpy/yaml | 不适用 |
| 本轮使用 Python | 已有 Conda `pytorch`，3.11.15 | base 3.12.3；不是 DOF-Net 专用环境 |
| PyTorch | 2.2.2 CPU build | 2.5.1+cu124 |
| NumPy / PyYAML | 1.26.4 / 6.0.3 | 2.1.3 / 6.0.2 |
| GPU/CUDA | 本轮解释器 CUDA build=None；CUDA 不可用 | 4090 D 24 GB、驱动 550.120 属历史记录；Toolkit 12.4.131；上次无 GPU 开机 |
| 数据 | 未访问或复制服务器数据 | GenImage `/root/autodl-tmp/Datasets/GenImage` |
| 其他数据 | 本轮未用真实数据 | ForenSynths、DDA-COCO 根路径未给出，配置保留 null |

本轮没有安装依赖、创建环境、SSH 连接、修改服务器数据或权重。`requirements.txt` 是兼容范围说明，不是已经在服务器验证的锁文件。

## Haar 与 Pixel Mapping 数值约定

固定一级正交 Haar，对每个 RGB 通道独立计算，块左上对齐。对像素块 $\begin{pmatrix}a&b\\c&d\end{pmatrix}$：

$$LL=(a+b+c+d)/2,\quad LH=(a-b+c-d)/2,\quad HL=(a+b-c-d)/2,\quad HH=(a-b-c+d)/2.$$

LH 为左右差，HL 为上下差，HH 为对角差。所有符号保持不变。DWT 只接受偶数宽高，不补边、不裁剪；指定 256×256 输入不需要边界扩展。INCR 的反射补边另行实现，不能与 DWT 边界策略混淆。测试覆盖四种基本模式、数值块、RGB 独立性、逆变换、能量守恒和梯度。

低频执行 $LL/2$，即 2×2 块均值。保留原始 0–255 尺度和四分之一像素精度，再执行：

$$\phi(v)=v-256\operatorname{round}(v/256,2).$$

[论文固定映射小节](https://arxiv.org/html/2512.17350) 明确将 round 对应 NumPy 两位小数舍入。实现采用 float64，按先除 256、乘 100、最近偶数取整、除 100、乘 256、相减的顺序计算，再回到 float32（输入 float64 时保留 float64）。这避免半值附近因 float32 中间运算而翻转。低精度输入提升至 float32；不截断、不转整数、不使用只覆盖 256 个整数的查找表，不裁剪负数。

本轮查询论文正文、arXiv 摘要、Hugging Face 论文页及题名/作者检索，未找到并核实作者官方实现。相邻旧项目也将官方实现列为未找到。因此 **已完成论文数值规则核对和 NumPy 参考测试，尚未完成官方代码逐行比对**。论文未固定 dtype；float64 是本项目明确记录的工程数值约定。LL/2 的分数输入按本项目要求直接代入公式，不将其说成作者原始 uint8 数据流程。

## WDRM 完整实现

1. **独立 INCR**：`ModuleDict` 中的 LH、HL、HH 各有独立 `MaskedDepthwiseConv2d`。每个卷积 3→3、groups=3、kernel=3、无 bias；输入先反射补 1 像素。中心 mask=0，其余八项初始化为 1/8 且可学习。实际卷积核始终为 `weight * mask`；mask 作为不可训练 buffer 写入 state_dict。原始中心权重初始化为 0，反向梯度为 0，优化器更新后仍为 0；即便人为修改原始中心参数，有效核中心仍为 0。加载 checkpoint 时验证固定 mask，拒绝中心非零或邻居非一的状态，防止权重恢复改变结构约束。
2. **残差与拼接**：计算 $R_b=S_b-\hat S_b$，按 `[S_b RGB, R_b RGB]` 拼接成 6 通道，保留原始正负系数。
3. **Shared Band Embedding**：仅创建一个 `Conv2d(6,16,1)`，对三路分别调用该实例三次；不是复制三个同初值的卷积。不添加激活。Conv bias 使用 PyTorch 默认 true，和需求中未设置 bias=false 的 1×1 Conv 一致。
4. **IDCR**：每个 embedding 只计算一次通道 L2 范数，按规划公式 $E/(\|E\|_2+10^{-6})$ 归一化。逐位置点积，按 LH–HL、LH–HH、HL–HH 顺序拼为三张相关图。保留负相关，不取绝对值。零向量得到零相关，低精度输入用 float32 计算范数与点积。分母使用加 epsilon，不能替换为 `max(norm, eps)`。最后 clamp 到数学范围 [-1,1]，修正浮点累加越界：本轮同向/反向大幅值向量诊断曾观察到 ±1.0000004768，修正后相应回归测试通过。
5. **融合**：按 `[E_LH,E_HL,E_HH,C]` 拼接为 51 通道，执行 `Conv2d(51,32,1) → GroupNorm(8,32) → GELU`。该 1×1 Conv bias=true。保持空间分辨率。

两个 backbone 的残差阶段是标准 `[2,2,2,2]` BasicBlock、通道 `[64,128,256,512]`，后面三段首块 stride=2。stem 为 3×3/stride=1，完全没有初始 MaxPool，末尾 AdaptiveAvgPool2d→flatten，分别输出 512 维。两路参数独立，无预训练下载。

两路特征拼接后进入 `Linear(1024,512) → BatchNorm1d(512) → ReLU → Dropout(0.3) → Linear(512,2)`，输出 logits，不在模型内部加 softmax。

## 标准化和接口

按实验规划第八节预留标准化：低频在映射后使用 3 组统计量；高频按 LH RGB、HL RGB、HH RGB 顺序使用 9 组统计量，在 WDRM 前应用。公式为 $(x-\mu)/(\sigma+\epsilon)$。统计量、开关和 epsilon 均保存在模型 buffer 中，随 checkpoint 恢复。forward 不估计统计量、不读取数据集。

默认 `normalization.enabled=false` 明确服务于随机输入检查。没有真实训练划分统计量，不能编造 mean/std。正式训练前启用并填写数据统计量；启用且统计量缺失时立即报错。测试中的统计值仅为验证公式/位置用的合成夹具，不能用于真实训练。开关必须是 boolean；标准化及 IDCR 的 epsilon 必须在 float32 下有限且大于零，拒绝 NaN、Inf 和下溢为零的数值。

默认 `model(x)` 仅返回 logits。`return_features=True` 返回 logits、low_features、high_features、fused_features；`return_intermediates=True` 进一步返回所有子带、映射值、标准化输入、INCR 拼接/残差、三路 embedding、相关图和 WDRM 输出。`encode_low(ll)` 与 `encode_high(lh,hl,hh)` 可独立提取分支特征。

## 尺寸检查

实际测试使用 RGB float32、0–255 范围，完整分辨率。以下 B 在模型推理中检查了 1、2、3；训练反向检查了 2、3。

| 张量 | 结果 |
|---|---|
| 输入 | `[B,3,256,256]` |
| LL/LH/HL/HH | 各 `[B,3,128,128]` |
| LL/2 映射、低频编码器输入 | `[B,3,128,128]` |
| 高频标准化输入 | `[B,9,128,128]` |
| INCR 拼接 | 各 `[B,6,128,128]` |
| Shared Embedding | 各 `[B,16,128,128]` |
| 三张相关图拼接 | `[B,3,128,128]` |
| 融合 Conv 输入 | `[B,51,128,128]` |
| WDRM | `[B,32,128,128]` |
| 低频/高频特征 | 各 `[B,512]` |
| 融合特征 | `[B,1024]` |
| logits | `[B,2]` |

## 单元测试

实际命令（项目根目录、现有本地 Conda 解释器）：

```bash
python -m unittest discover -s tests -v
```

二次复查后的最终实际输出：`Ran 32 tests in 8.959s`，`OK`，退出码 0。使用标准库 unittest，不依赖 pytest。

| 测试文件 | 测试数 | 检查内容 |
|---|---:|---|
| test_wavelet.py | 4 | 子带尺寸/顺序/符号、重建、能量、LL/2 均值、RGB、边界与梯度 |
| test_pixel_mapping.py | 6 | 全 256 整数及 1021 个四分之一像素、float32/64 NumPy 逐值完全一致、连续随机值、全部舍入边界及其相邻浮点数、模式/CPU BF16 autocast 不变性、负值与梯度 |
| test_wdrm.py | 11 | 128×128 输出、共享实例及三路梯度累加、独立预测器、反射边界、mask 优化器更新与 checkpoint 校验、signed/zero/tiny 相关性、严格范围、梯度、模式/小尺寸 CPU BF16 检查 |
| test_dofnet.py | 11 | 完整尺寸、单路接口、结构、batch 1/2/3、训练反向及更新、标准化位置、checkpoint 恢复、非法配置、可复现初始化、模式一致性、推理批次独立性及返回选项梯度等价 |

完整模型以 batch 2、3 计算交叉熵并反传，随后执行一次 SGD 更新；WDRM 单测还执行两次 AdamW 更新。所有可训练参数张量的梯度存在、有限、至少有一个非零元素。**不要求每个参数元素非零**：掩码中心必须为零，ReLU/BN 等也可能产生合理零梯度。所有输出的中间张量检查无 NaN/Inf。相关图范围与负号、近零 epsilon 公式均通过测试。

BatchNorm1d 的训练 batch size 1 会明确报错；没有为了满足批大小测试改变既定模型或使用特殊 BN 替代。batch 1 的推理已验证。

## 参数量与性能

实际命令：

```bash
python -m scripts.inspect_model --device cpu --backward --output docs/model_inspection_cpu.json
```

| 模块 | 参数量 | 可训练参数量 |
|---|---:|---:|
| Haar、Pixel Mapping、标准化 | 0 | 0 |
| WDRM | 1,921 | 1,921 |
| 低频 ResNet-18 | 11,168,832 | 11,168,832 |
| 高频 ResNet-18 | 11,185,536 | 11,185,536 |
| 融合分类头 | 526,850 | 526,850 |
| 总计 | **22,883,139** | **22,883,139** |

WDRM 参数明细：三个 DWConv 各 27，共 81；共享 embedding 为 96+16=112；融合卷积为 1632+32=1664；GroupNorm 为 32+32=64。合计 1921。参数总数按 PyTorch Parameter 存储元素计算，包含 9 个被 mask 屏蔽的中心元素。实际参与学习的自由元素总数为 22,883,130，WDRM 为 1912；不将 mask buffer 算为参数。

本机 4 个 Torch CPU 线程、seed 42、batch 2、FP32 模型、eval+inference_mode、预热 1 次后测 3 次：192.520、195.486、202.662 ms，均值 **196.889 ms/批**。这是二次复查后最终版本的本地一次测量，不是服务器吞吐基准。

算量采用实际前向 Conv2d/Linear hook 计数：单张 **18,080,351,232 MACs**，按一乘一加 2 FLOPs 折算 **36,160,702,464 FLOPs**。此值只覆盖卷积/全连接，包含实际执行的完整带 mask 3×3 核和共享 embedding 的三次调用，未包括 DWT、float64 映射、归一化、相关性、激活及池化等，**不是全模型完整 FLOPs**，不需要安装 fvcore/thop。

独立检查脚本的 backward 交叉熵为 0.8004459143，全部可训练参数张量有有限非零梯度。CUDA 峰值显存为 null（本地解释器无 CUDA），不是 0，也没有声称完成 GPU 验证。CUDA 可用时，脚本会同步计时、重置峰值计数，分别报告 eval 前向和可选 train 前后向的峰值已分配显存（包含当时仍存活的模型和输入；不是 nvidia-smi 进程总显存）。

## 二次全面复查（2026-12-10）

### Pixel Mapping 数值处理

对照规划第 3、4、8 节确认：DWT 符号和 /2 系数正确，低频先 LL/2、再映射、再训练统计量标准化；高频先按九通道标准化再进入 WDRM。映射公式及计算顺序无需修改。

新增测试对 float32 和 float64 各取 100,000 个 [0,255) 连续随机值，并检查全部 100 个两位小数舍入边界及其相邻浮点数。NumPy 参考先转换为 float64、按论文函数计算、再转换为对应输出 dtype；逐值差异为零。1021 个四分之一像素值在 train/eval 和 CPU BF16 autocast 下的映射结果也完全一致。

Haar、Pixel Mapping（避开跳变点）和 IDCR 分别通过 float64 有限差分 `torch.autograd.gradcheck`。Pixel Mapping 在舍入边界不连续；边界检查验证的是函数值，不将 PyTorch 在边界的自动微分结果当作数学上存在的导数。

### WDRM 参数共享和中心掩码

共享卷积只有一个实例；新增测试将该实例接收三路加权损失时的 weight/bias 梯度，与三个独立参考卷积梯度之和比较，通过。三路输入均收到梯度，三个 INCR 预测器仍保持参数独立。

发现并修复：原版本把 mask 存入 checkpoint，但加载时没有校验，替换其中的 mask 能使有效中心权重变成 1。现在加载时拒绝偏离固定结构的 mask。有效 checkpoint、任意原始中心参数、优化器更新后的有效中心值与梯度均保持零；参数量及原有有效 state_dict 键不变。

### 训练与推理一致性

在启用合成训练统计量的完整模型上比较 train/eval：LL/LH/HL/HH、映射值、两路标准化输入和 WDRM 所有导出的中间量逐值相同；训练统计量 buffer 不随 forward 重新估计或改变。推理重复调用完全相同；逐张推理和批量推理在浮点容差内一致，eval 不更新模型 buffer。

相同初始权重和 Dropout 随机种子下，普通返回与 `return_features=True, return_intermediates=True` 的训练 logits 及所有参数梯度完全相同。两路编码器和分类头保留标准 BatchNorm 行为，分类头保留 Dropout(0.3)，因此不要求 train/eval 的最终 logits 完全相同。推理需要显式 `model.eval()`，`no_grad()` 本身不切换模式。

另以本地 CPU BF16 autocast 完成一次完整 256×256 模型的交叉熵前后向检查，loss=0.7566001415，未观察到非有限参数梯度，低频映射与 FP32 一致。单元测试保留 Pixel Mapping 与小尺寸 WDRM 的 CPU BF16 检查。这些结果不能替代 AutoDL CUDA/FP16/BF16 验证。

发现并修复：标准化及独立 IDCR 原先接受 NaN/Inf epsilon；标准化 NaN epsilon 实测产生 NaN，Inf epsilon 使输出退化为零。极小正数也可能在 float32 下变成零。现已拒绝这些数值，并明确校验标准化开关的 boolean 类型。

### 其余固定架构

本地额外用已安装 torchvision 0.17.2 的 `resnet18(weights=None)` 作独立参考，只按规划修改 stem、删除 MaxPool、移除分类层。加载对应分支的 state_dict 后，3 通道和 32 通道编码器在 `[2,C,128,128]` 输入上的 eval 输出都逐值相同。未新增模型对 torchvision 的依赖，也未使用预训练权重。

融合头、Dropout、类别顺序、signed 相关图、epsilon 加法约定以及所有模块尺寸均符合本轮固定设计。默认 smoke 配置关闭标准化的限制仍有效；正式数据训练前必须补齐统计量。官方 Pixel Mapping 实现比对和 CUDA 验证仍待实际证据，不据本次 CPU 检查宣称已完成。

## 待完成项与后续开发

- 在实际分配 GPU 的 AutoDL 上执行 README 的环境检查与模型测试；确认现有解释器/环境、GPU、CUDA、依赖版本，实测显存和 AMP 数值。当前没有服务器端执行证据。
- 如取得作者官方实现，继续核对输入 dtype、舍入、顺序与转换；当前官方代码比对仍未完成。
- GenImage 加载、去重/来源分组、LOGO 清单和统计量计算工具现已实现；真实数据上的完整性、近重复和来源冲突仍需在服务器实际核验，见 [训练流程](training_pipeline.md)。
- AdamW/调度/AMP、early stopping、验证 AP 和断点恢复现已实现并完成合成数据 smoke；正式 GenImage 训练和 CUDA 验证仍未执行。
- 目前只证明实现和随机输入运行检查通过；泛化能力、WDRM 判别价值、消融效果与 24 GB 上 batch 32 的可行性都需要真实实验验证。
