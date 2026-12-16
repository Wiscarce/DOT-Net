# DOF-Net 投稿大纲与证据计划

**目标** 是 ICME 2027 Regular Paper 双盲初投。[会议要求与编译说明](README.md) 和 [LaTeX 入口](main.tex) 分开维护。以下按项目当前主实验安排，优先写清 WDRM。标题暂定 *Learning Directional Wavelet Relations for AI-Generated Image Detection with DOF-Net*。

## 1. 全文要回答的问题

只用 SD1.4 来源的图像训练时，在一个位置同时提供 **同方向的邻域残差** 和 **不同方向的有符号相似度**，能否比直接输入三个细节子带更好地迁移到未见生成器？当模型已有块均值映射分支时，这些关系还有多少增益？

用同一处边缘串起全文。某个块有很强的左右反差，上下邻块是否重复这一反差，描述同一方向上的局部延续性。该块同时出现的上下反差和左右反差之间的关系，则涉及两个方向。真实图像的边缘和角点也会产生这些响应，因此需要比较真实与生成图像的分类表现，并控制编码、尺寸、内容和模型容量。单看热图不能判定来源。

贡献按证据强度排列。

1. **可直接描述的设计** 是在同一 Haar 网格上分开建模两类关系。各方向独立预测，随后共用嵌入层，保留嵌入和相似度两组特征。不要声称首次用小波、邻域预测或双分支。
2. **可推导的性质** 是块内像素置换保持块均值，可能改变细节系数的符号。三张显式关联图恰好是正则化通道向量的局部 Gram 矩阵三个不同的非对角元。这一运算给首个融合层提供乘性项。更深的 CNN 也可能学到类似关系。
3. **依赖实验的结论** 包括哪类关系有效、是否互补、是否跨源迁移、是否耐压缩。待对照结果确定再改摘要末句、引言贡献和结论。标题暂不承诺通用性、鲁棒性或领先性能。

## 2. 六页如何分配

以下为成稿预算，已含浮动图表。当前 PDF 是内容初稿，页码会随结果变化。

| 部分 | 目标页数 | 段落任务和证据 |
|---|---:|---|
| 标题与 [Abstract](sections/abstract.tex) | 0.35 | 约 120 词。提出迁移问题，介绍两类关系和均值分支，最终用同协议对照、未见七源指标及差值收尾。 |
| [1 Introduction](sections/introduction.tex) | 0.65 | 四段正文分别承担背景、方法综述、近期近邻与实验动机、本文方法及验证协议。随后列三条贡献。当前 TeXcount 统计 480 词，完整排在首页。 |
| [2 Related Work](sections/related.tex) | 0.45 | 段一比较局部像素差分和逐强度映射。段二承认小波预测及学习小波表示的先例，指出本工作的预测对象、跨方向比较位置和空间分辨率。 |
| [3 Method](sections/method.tex) | 1.75 | 3.1 同网格分解和符号例子，3.2 块均值映射，3.3 WDRM 的 INCR 与 IDCR，3.4 分类与监督。预留约 0.35 页给跨栏结构图。 |
| [4 Experiments](sections/experiments.tex) | 2.10 | 协议与实现 0.40 页，主表和逐源分析 0.65 页，消融和机制检验 0.70 页，偏差、成本与局限 0.35 页。 |
| [5 Conclusion](sections/conclusion.tex) | 0.15 | 一段回答两类关系是否有效，说明最主要的限制。当前保留源文件注释。 |
| [References](references.bib) | 0.55 | 当前 14 条。按最终对照补基线原文和直接近邻，引用随正文首次出现排序。 |
| **合计** | **6.00** | 超页先合并重复解释和次要图表，保持模板规定的字号、间距和页边距。 |

## 3. Method 的推导和复现要点

| 位置 | 读者要理解什么 | 代码核对点 |
|---|---|---|
| 式 (1) 与表 1 | 每个方向都来自同一个 2×2 块。两个例子 LL/2 均为 128，三个方向的平方均为 4、4、0，乘积分别为 +4 和 −4。 | [HaarDWT](../models/wavelet.py) 的 LH 是左减右，HL 是上减下。示例展示原始符号，不代表训练后的 IDCR 数值。 |
| 式 (2) | 正交 Haar 的 LL 是块均值的两倍。把固定映射应用于 LL/2，保留四分之一灰度的精度。129.25 和 129.50 分别映为 1.25 和 −1.06。 | [PixelMapping](../models/pixel_mapping.py) 和 [统计量](../engine/statistics.py)。先映射再标准化低频三通道，高频九通道在 WDRM 前标准化。双精度舍入是本项目选择。 |
| 式 (3) | 遮住中心防止直接复制。每个方向和颜色通道独立，八个邻居权重只在初始化时相等。 | [INCR](../models/wdrm.py) 使用反射填充、无偏置；没有预测损失或权重和约束。保留系数可以区分弱响应和可预测的强响应。 |
| 式 (4)–(6) | 独立的邻域预测与共享的 6→16 仿射投影各有作用。三对方向在每个位置沿通道求内积。保留未归一化嵌入，拼接成 51 通道再投影到 32。 | [IDCR 与融合](../models/wdrm.py) 使用范数加 $10^{-6}$，保留正负号，GN 分 8 组。WDRM 参数存储量 $81+112+1664+64=1921$，含 9 个永久屏蔽的中心元素。 |
| 式 (7) | 两个独立的改造版 ResNet-18 各自池化为 512 维，再拼接分类。只有图像级交叉熵监督。 | [编码器](../models/backbone.py)、[分类头](../models/dofnet.py)、[训练](../engine/trainer.py) 和 [指标](../engine/metrics.py)。生成类为 1，阈值含等号。 |

**结构图绘制方案** 放在第 3 节开头，整图使用一张 128×128 的公共网格作为起点。上路从 LL/2 经固定映射、标准化后进入独立编码器。下路画出三个细节子带各自的中心遮罩与残差，每路同时保留原系数。三处投影标同一组参数，显式画出三对相似度及未归一化嵌入的旁路，最后标 51→32 和两个 512 维向量的融合。勿将相似度画成注意力权重。正式图完成后，可将表 1 的两个块嵌入图中以节省篇幅。

## 4. 结果出来后如何写实验

### 4.1 数据与协议

以 [主配置](../configs/default.yaml) 和 [训练流程](../docs/training_pipeline.md) 为准。SD1.4 官方 train 先对八个测试池的并集排查重叠，再去重、按内容组约 9:1 划分。统计量只用训练图像，按源域验证 AP 选模。表中列出最终清单的实际训练、验证和测试数量。全库索引总量、旧 ADM 折的排除数不能代替主实验数量。披露通过测试集内容排重的步骤，不把 pHash 连通组解释为已证实同源。

### 4.2 主表与主要问题

- **主表** 用行区分方法，列为 SD1.4、ADM、BigGAN、Midjourney、VQDM、GLIDE、SD1.5、Wukong、未见七源宏平均和全部八源宏平均。建议以未见七源 AP 为主要指标，同报固定阈值 ACC。若版面拥挤，主表逐源放 AP，宏平均放 AP 和 ACC。AUC、分类别准确率和完整逐源 ACC 可移至补充材料。
- 采用同一清单、同一验证选模规则。区分统一预处理与各方法推荐预处理。外部论文数字只在协议一致时进入直接比较。单独解释 SD1.5 与 SD1.4 的亲缘性，检查均值是否主要由相近来源推动。
- 主文优先报告对照差值、逐源方向与最差来源。三次种子 42、123、2026 是计划值，只有实际运行后才能写均值及标准差。八个子集可能共享真实图片，不可当成八组独立样本做显著性推断。

### 4.3 核心消融表

沿用 [实验计划第 20 节](../DOF-Net_V2.0_Experiment_Plan.md) 的编号。每行放参数量、未见 AP、未见 ACC 和源内 AP。所有差值用同一指标、划分、种子和单位。

| 比较 | 可以回答 | 解读限制 |
|---|---|---|
| E1 RGB、E2 全图映射、E3 原始 LL、E4 映射 LL | E4 对 E3 检验块均值映射，E2 对 E1 检验全图映射 | E2 与 E4 同时改变分辨率和输入，不能单独归因于映射。 |
| E5 原始高频、E6 仅 INCR、E7 仅 IDCR、E8 完整 WDRM | E8 对 E6 看加入 IDCR 的增量，E8 对 E7 看加入 INCR 的增量 | E5 直接拼接和其他行的投影宽度可能不同。若主张互补，补齐同宽、同投影的四格对照，再估计交互。 |
| E9 映射 LL 加原始高频、E10 完整模型 | E10 对 E9 是双分支框架下 WDRM 的核心对照 | E10 对 E4 或 E8 同时增加编码器容量，需配合参数量和容量匹配基线。 |

**最有信息量的附加对照** 是只在计算三张相似度图时错开不同方向的空间位置，保持原来的嵌入旁路不动。可使用各方向不同的二维循环移位，比较同一训练协议下的对齐组与移位组，再检查边界影响。若二者相近，需收窄对“同位置配对”的解释。这个建议只涉及后续对照，未改变模型或运行实验。

### 4.4 偏差与局限

优先报告一致 JPEG 重编码、原始尺寸分层及重采样对照。统一缩放本身不能消除已有压缩痕迹。若时间允许，再按原计划补充共享与独立投影、固定与可学习邻域、LOGO 和跨数据集测试。若只完成 GenImage 单源实验，结论限定在这一协议，避免将检测到的信号直接归因于生成过程。

## 5. 同类论文如何影响写法

### 5.1 引言的论证顺序

引言采用四段正文，方法介绍集中在第四段，之后保留三条贡献。段首分别承接“未见生成器检测需求”“内容依赖”“变换保留的统计信息”，沿用 FreqDINO 引言以具体问题推动下一段的叙述方式。以下原文支持方法描述，数学推论和待验证假设另行区分。

| 引言位置 | 对照原文 | 本稿如何处理 |
|---|---|---|
| 第 1 段，背景与任务 | [StyleGAN](https://openaccess.thecvf.com/content_CVPR_2019/papers/Karras_A_Style-Based_Generator_Architecture_for_Generative_Adversarial_Networks_CVPR_2019_paper.pdf) 与 [潜在扩散模型](https://openaccess.thecvf.com/content/CVPR2022/papers/Rombach_High-Resolution_Image_Synthesis_With_Latent_Diffusion_Models_CVPR_2022_paper.pdf) 提供生成技术背景。[CO-SPY，CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/papers/Cheng_CO-SPY_Combining_Semantic_and_Pixel_Features_to_Detect_Synthetic_Images_CVPR_2025_paper.pdf) §1 从生成图像的误用引出检测需求。 | 介绍生成图像的真实感、误用风险与检测需求，结尾收束到未见生成器检测。 |
| 第 2 段，相关工作与共性问题 | [CNNDetection，CVPR 2020](https://openaccess.thecvf.com/content_CVPR_2020/papers/Wang_CNN-Generated_Images_Are_Surprisingly_Easy_to_Spot..._for_Now_CVPR_2020_paper.pdf)、[NPR，CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/papers/Tan_Rethinking_the_Up-Sampling_Operations_in_CNN-based_Generative_Network_for_Generalizable_CVPR_2024_paper.pdf)、[UniFD，CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/papers/Ojha_Towards_Universal_Fake_Image_Detectors_That_Generalize_Across_Generative_Models_CVPR_2023_paper.pdf)、[FatFormer，CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/papers/Liu_Forgery-aware_Adaptive_Transformer_for_Generalizable_Synthetic_Image_Detection_CVPR_2024_paper.pdf)。 | 简述 RGB 分类、像素差分、冻结 CLIP 特征及小波注意力适配。用 [Zheng 等的内容偏差研究](https://proceedings.neurips.cc/paper_files/paper/2024/file/6dddcff5b115b40c998a08fbd1cea4d7-Paper-Conference.pdf) 引出内容依赖，不把单篇结果外推到所有方法。 |
| 第 3 段，近期近邻与实验动机 | [Pixel Mapping，AAAI 2026](https://arxiv.org/html/2512.17350v1) §3、式 (4)；[MLEP，NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/file/63db94e06ce85dde10871c99dd39ad98-Paper-Conference.pdf) §1、§3。 | 说明逐强度映射不估计邻域、单窗口熵对内部重排不变。完整 CNN 仍可学习空间依赖，不能据此断言整体表示或检测结果对重排不变。问题落到邻域可预测性与有符号方向关联是否增加判别信息。 |
| 第 4 段，本文方法与验证范围 | [固定映射出处](https://arxiv.org/html/2512.17350v1) 与 [GenImage 单源协议](https://arxiv.org/html/2306.08571v1)。 | 集中介绍块均值映射、高频邻域预测、共享嵌入与方向相似度、双编码器融合。W1/W2/W3 检验两类关系，E10 对 E9 比较完整 WDRM 在同样低频分支设计下的增量。只陈述实验协议，实测结果核实后补在这一段末尾。 |
| 结尾，三项贡献 | 已实现架构及实验计划第 11、20 节。 | 三项分别对应整体双分支、INCR、IDCR。主实验为 SD1.4 单源训练及七种未见生成器测试，不据此宣称已完成跨场景验证。 |

### 5.2 方法与实验段落的参照

| 原文与定位 | 用在稿件里的写法 |
|---|---|
| [Lyu & Farid, IEEE TSP 2005](https://cse.buffalo.edu/~siweilyu/papers/sp05.pdf)，式 (1)–(3) | 先交代预测对象与邻居集合，再说明预测误差怎样进入判别。该工作已有跨方向、尺度、颜色的幅值预测。本文区分同带有符号预测和后续的嵌入比较。 |
| [Wolter 等，Machine Learning 2022](https://link.springer.com/article/10.1007/s10994-022-06225-5)，§4 | 先按单通道建立变换记号，再解释彩色图像和分类器的接口。本文只推导一级 Haar。 |
| [Tan 等，CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/papers/Tan_Rethinking_the_Up-Sampling_Operations_in_CNN-based_Generative_Network_for_Generalizable_CVPR_2024_paper.pdf)，§3.3、式 (4) | 从局部网格引出差分算子。这里用块内反差和跨块邻域区分两个操作，不借用其关于上采样成因的结论。 |
| [Zhou 等，固定映射式 (4)](https://arxiv.org/html/2512.17350v1)，[AAAI 2026 书目](https://doi.org/10.1609/aaai.v40i42.40927) | 明确继承固定映射。本文给出均值缩放与小数输入的算例，不能直接继承原文的语义抑制实验结论。 |
| [GenImage，NeurIPS 2023](https://arxiv.org/html/2306.08571v1)，§3.2；[Fake or JPEG?](https://arxiv.org/html/2403.17608v1) | 区分跨生成器任务与项目额外的清理划分。讨论来源偏差，并将压缩、尺寸条件纳入结果解释。 |

## 6. 投稿前核对

- 根据真实日志补齐清单计数、最佳轮次、训练设置、逐源结果、消融、资源成本与失败情况。检查英文稿各处的数值和方向一致。
- 核对近邻方法、最终基线与原始文献的出处，按实际证据改标题、摘要和引言结尾。当前参考文献用于方法起草，未完成全面查新。
- 复核会方最新模板和生成内容披露要求，检查 PDF 字体、匿名性、6 页总限额及系统摘要。若提交补充材料，正文要引用，按官网要求单独匿名打包。
