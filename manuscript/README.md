# DOF-Net · ICME 2027 写作说明

2026-12-15 核对 [常规论文初投稿指南](https://2027.ieeeicme.org/authors/initial-author-instructions) 和 [会议日程](https://2027.ieeeicme.org/about/important-dates)。按 Regular Paper 准备双盲初稿，截止日为 2026-12-30（AoE）。US Letter，全文最多 6 页，含图表与参考文献。摘要约 100–150 词，投稿系统与正文一致，所有字体嵌入。投稿前再核对会方通知、PDF 元数据与补充材料匿名性。

## 模板与编译

官网 [模板短链](https://bit.ly/SPSpapertemplate) 指向 [IEEE SPS 官方 Overleaf 模板](https://www.overleaf.com/latex/templates/ieee-signal-processing-society-conference-and-workshop-template/xdqvgfmfghwj)。以其公开的 ieeeconf.tex v1.1 为依据，采用 10pt、doubleanonymous、IEEEtran.bst。Overleaf 公开页面未提供直接 ZIP 下载，本地 ieeeconf.cls 取自 [公开镜像 A](https://raw.githubusercontent.com/NIKHILSOURI/reliable-fgr/09011c9756966e9adddee3c57ea8c2ea5314fecd/paper/ieeeconf.cls)，与 [镜像 B](https://raw.githubusercontent.com/Duy-Huan/leafgit/7651e7b77b8b5e2606bae753e099d60ce1f90cfb/leafgit/templates/papers/leafgit-ieee-conf-50-50/ieeeconf.cls) 的文件逐字节一致。两者文件头均为 2026/11/02 v1.1，与官方模板声明一致。没有对官方 ZIP 做逐字节比对。类文件原样保留，SHA-256 为 `77950d4bb10945d218da497a94db5c880545ee5f0d9358f1cf0fbeac2d74ddc8`。官方模板页标注 LPPL 1.3c。请勿替换为 TeX Live 中 2009 年的同名 IEEEconf.cls。

模板默认显示 Anonymous submission，官网要求 Anonymous ICME Submission。在 main.tex 中替换这行文字，保留行号、匿名模式和版式。本机 LaTeX 搭配 2026/02/16 版 lineno 会把审稿行号错排在正文上，主文件对该版本修正栏标记的位置。上传前用官方最新版复核。

在本目录运行 `latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex`。需要含 IEEEtran 的 TeX Live 和 BibTeX。Overleaf 可从官方模板开新项目，保留官方类文件，导入 main.tex、sections/ 和 references.bib，将主文件设为 main.tex。大纲、说明及工作目录只供写作使用。

## 当前范围

[论文大纲](outline.md) 记录篇幅分配、文献依据与实验优先级。[方法正文](sections/method.tex) 对应项目提交 `5734ff4` 的完整模型。摘要、引言和相关工作为起草内容，实验节先记录评测设计，结论文件只保留写作提示。未填入合成测试、配置推测或未经核验的正式性能。当前 PDF 只供审读。

## 写作工具记录

本轮使用 OpenAI Codex 辅助文献检索、英文段落与公式的起草、TeX 排版和校对。最终作者需复核全部内容、补齐真实结果并按投稿时的 IEEE 和会方规定处理生成内容披露。模板核对使用本地 venue-templates，工具来源记于此处，未作为检测方法的科学依据引入正文。

Timothy Kassis, Vinayak Agarwal, Yuhuan He, Darshil Patel, and Aubrey M. Brueckner. [Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents](https://doi.org/10.48550/arXiv.2609.00065), 2026.
