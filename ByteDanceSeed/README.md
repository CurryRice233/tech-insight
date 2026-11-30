# ByteDance Seed 技术洞察总览

> 本目录收录与 ByteDance Seed 有关的 **8 个技术点**。一览表列出核心结果，逐项摘要说明各自的机制与验证边界。
> **汇总日期**为 2026-11-30，提出时间采用 **arXiv v1 首次投稿时间**（UTC）。历史条目的热度按各自报告的核查日期记录。
> **上溯**：仓库总览与公司索引见 [../README.md](../README.md)。

**本文件夹结构**：

```
ByteDanceSeed/
├── README.md                      ← 本文件（本公司技术点总览）
├── Seed-<技术点>-技术洞察.md       ← 每篇洞察（三章 + 附录）
└── <技术点缩写>-<技术点名>/         ← 该技术点的资料
    ├── research/                  ← 调研笔记（逐条附来源链接）
    └── assets/                    ← mmd 源文件 / SVG / PNG / 预览.html
```

---

## 一、一览表

| # | 技术点 | 提出时间（arXiv v1） | 编号 / 会议 | 一句话定位 | 最硬的一个数字 | 详细报告 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | **Over-Encoding（OE）** | **2025-01-28** | arXiv:2501.16975 ／ **ICML 2025** | 把**输入词表**当缩放维度：n-gram 哈希嵌入把词表放大 128× | 400M 的 OE 模型**匹配 1B 基线** | [Seed-OE-技术洞察.md](Seed-OE-技术洞察.md) |
| 2 | **FlexPrefill** | **2025-02-28** | arXiv:2502.20766 ／ **ICLR 2025 Oral** | **免训练**的 prefill 稀疏注意力：运行时逐 head 决定稀疏模式与预算 | γ=0.95 时**精度反超全注意力且快 2.43×** | [Seed-FlexPrefill-技术洞察.md](Seed-FlexPrefill-技术洞察.md) |
| 3 | **PHD-SWA** | **2025-04-21** | arXiv:2504.14992 ／ 无会议 | 重复 token 换"隐式计算步"：**滑窗只加在隐藏副本上** | 1.2B 平均分 **54.7 → 56.7** | [Seed-PHD-SWA-技术洞察.md](Seed-PHD-SWA-技术洞察.md) |
| 4 | **Triton-distributed** | **2025-04-28** | arXiv:2504.19442 ／ 无会议 | **device-initiated 通信**：把 all-to-all 融进 GEMM 的 epilogue/prologue | AG+MoE **44.97×** vs PyTorch+NCCL | [Seed-Triton-distributed-技术洞察.md](Seed-Triton-distributed-技术洞察.md) |
| 5 | **VWN（虚拟宽度网络）** | **2025-11-14** | arXiv:2511.11238 ／ 无会议 | 把**嵌入宽度**与骨干宽度解耦：r× 超宽嵌入 + 广义超连接 | 8× 虚拟宽度下**少 2.5× / 3.5× token** | [Seed-VWN-技术洞察.md](Seed-VWN-技术洞察.md) |
| 6 | **Split-KV** | **2026-11-04** | arXiv:2611.05926 ／ 无会议 | **Q≪S 的上下文并行**：KV 分片留本地、只传 query，通信与 S 解耦 | CP=64 保留 **85–91%** 弱扩展，最高 **3.67×** | [Seed-Split-KV-技术洞察.md](Seed-Split-KV-技术洞察.md) |
| 7 | **SAE Interprets MoE** | **2026-11-05** | arXiv:2611.08089 ／ 无会议 | 用 SAE 把 MoE 输出**精确分解**到专家，得到"专家—特征"二部图 | 贡献比 gating **集中得多**；多数 latent 仅 **1–2** 个主导专家 | [Seed-SAE-Interprets-MoE-技术洞察.md](Seed-SAE-Interprets-MoE-技术洞察.md) |
| 8 | **MoLT（Mixture-of-Loops Transformer）** | **2026-11-25** | arXiv:2611.34923v1 ／ 预印本 | 循环编码器从严格前缀 KV 读反馈，生成时每个新 token 遍历一次骨干 | 700M 用 **232.8B token** 匹配 OLMo3 用 400B 达到的十一域平均验证 CE | [MoLT 技术洞察](Seed-MoLT-技术洞察.md) |

> 前四篇集中在 **2025 年 1–4 月**（约 3 个月内），第五篇 VWN 在 **2025 年 11 月**——这一节奏本身就是 Seed 在"扩容新维度"上密集下注的证据。**第 6、7 篇是 2026 年 11 月的新作**，重心从"扩容"转向**系统效率**（Split-KV）与**可解释性**（SAE）。

## 二、时间线

```mermaid
flowchart LR
    subgraph Q1["2025 Q1"]
        OE["2025-01-28<br/>Over-Encoding<br/>输入词表 ×128"]
        FP["2025-02-28<br/>FlexPrefill<br/>免训练 prefill 稀疏"]
    end
    subgraph Q2["2025 Q2"]
        PHD["2025-04-21<br/>PHD-SWA<br/>重复 token + KV 生命周期"]
        TD["2025-04-28<br/>Triton-distributed<br/>通算融合 + shmem"]
    end
    subgraph Q4["2025 Q4"]
        VWN["2025-11-14<br/>VWN<br/>超宽嵌入 + GHC"]
    end
    subgraph N26["2026 Q4（新）"]
        SK["2026-11-04<br/>Split-KV<br/>Q≪S 的上下文并行"]
        SAE["2026-11-05<br/>SAE Interprets MoE<br/>专家—特征二部图"]
        MOLT["2026-11-25<br/>MoLT<br/>循环反馈与单遍生成"]
    end
    subgraph AFTER["关键技术点的后续（用于定位影响）"]
        MHC["2025-12-31 mHC · DeepSeek<br/>V4 采用 hc_mult=4"]
        ENG["2026-01 Engram · 北大+DeepSeek<br/>条件记忆成为第 4 条稀疏轴"]
        HD["2026-07 Hidden Decoding · 腾讯<br/>独立接棒到 617B"]
        EAGLE["2026 vllm-ascend VWN-Eagle3<br/>r=1.5 落地"]
    end
    OE --> FP --> PHD --> TD --> VWN
    VWN --> SK --> SAE --> MOLT
    VWN -.-> MHC
    OE -.-> ENG
    PHD -.-> HD
    VWN -.-> EAGLE
```

## 三、逐项摘要

### 1. Over-Encoding（OE）— 2025-01-28

**本系列最早、也最"零算力"的一篇。** 核心洞察是把被绑在一起的两件事拆开：**输入词表只花"查表"成本，输出词表才花"softmax"成本**，因此只放大输入侧几乎免费。做法是在既有 BPE 分词器上**叠加 1/2/3-gram 哈希嵌入**（低秩切片、层次化求和、模数 m 与词表 V 互质），把输入词表从 10 万级扩到 **1280 万级（128×）**；输出侧用**乘积分解**实现 OD，并把多 token 预测视为其近似。效果：400M 的 OE 模型**匹配 1B 基线**，OLMo2-1B 的 loss 收敛快 **5.7×**，且 loss 与 log₁₀m 呈**对数线性**（m 每放大 4×，loss 降 0.015）。代价：FLOPs 仅 +0.5%，但训练吞吐 −4.6%~−8.3%，embedding 参数量从 51M 涨到 **13.1B**。**影响**：约 45–48 篇引用，并催生了"条件记忆"这条线——美团 LongCat-Flash-Lite 论文原文把自己的层标注为 "Over-Encoding (Huang et al., 2025)"，Qwen3.8-Flash-Next 更把 **51.2B** 参数放在 n-gram 表上。工程门槛不在算法而在**词表并行**：论文用 embedding 专用张量并行 + all-to-all 把吞吐损失从 −25% 压到 <5%，否则 FSDP 下 m>5×10⁶ 就容易 OOM。

### 2. FlexPrefill — 2025-02-28（ICLR 2025 Oral）

**解决"长上下文 prefill 太贵"，且坚持免训练。** 核心洞察：稀疏模式**不止一种**（跨 query 一致的"竖线+斜线"结构化模式，与随 query 变化的"查询相关"模式），且**最优稀疏率随输入变化**。做法是用 **JS 散度**（阈值 τ=0.1）判断"便宜的池化估计能否代表真实注意力"来决定用哪种模式；再用**累计注意力阈值 γ** 最小化要计算的索引集合（论文以对偶与 KKT 证明 γ 就是拉格朗日乘子阈值）；两种模式最终**统一成同一份 block 索引**，交给单个 FlashAttention 风格 kernel。效果：γ=0.95 时 RULER 平均分 **89.18 > 全注意力 88.70**，128K 上下文快 **2.43×**；γ 压到 0.6 可换 **9.81×**。**边界与反证**：138 篇引用（influential 35），但 HF upvote 仅 1、SGLang 集成 PR 未合并、**无生产模型背书**；The Sparse Frontier（2504.17768）在 **τ=0** 条件下独立复现，结论是"matches or underperforms Vertical-Slash"。工程侧边界较硬：官方实现里 **batch=1 是硬断言、仅支持 bf16、prefill-only、不支持 MLA**，且 τ 调大即掉点。

### 3. PHD-SWA — 2025-04-21

**把"让模型多算几步"做成不涨 KV 的形式。** 做法是把每个 token **重复 K 次并交错**：第 1 份（original token）承载持久 KV 与全部长程依赖，第 2..K 份（hidden decoding token）充当额外计算步且**用完即丢**——**持久 KV 与 vanilla 完全相同**；再用**重排**把被 mask 的区域聚成连续块，注意力复杂度从 O(K²) 压到 O(K)。**PHD-SWA** 给隐藏副本加 **W=16** 局部窗口以补回局部依赖（original 仍全注意力，**故不需要 attention sink**）；**PHD-CSWA** 把窗口限制在 **C=32** 的 chunk 内，把额外 pre-filling 开销压到"仅最后一个 chunk"。效果：1.2B 平均分 **54.7→56.7（K=3）**，550M **49.3→51.1（K=5）**，单点最大 ARC-C +4.6。**边界**：FLOPs ≈ K 倍、**完全没有 32K/128K 实验、最大模型仅 1.2B、无开源、无会议**。腾讯 Hidden Decoding 独立接棒到 617B（两篇无互引）。窗口收益在 **W=4 之后即饱和**，选 W=16 是性价比折中；唯一量化延迟界是 **K=256 时解码延迟 ≤+20%**。

### 4. Triton-distributed — 2025-04-28

**本系列唯一的系统/编译器类技术点，也最贴合国产硬件。** 要解决的是：MoE 与序列并行下**通信已与计算同量级**（DeepSeek-V3 官方给出计算/通信比 ≈1:1、132 个 SM 里 20 个用于通信），而传统 host-initiated 方案（NCCL + stream 重叠）只能**在时间上**重叠、粒度太粗。它走 **device-initiated**：让 SM 在 kernel 内直接发起单边通信，靠**对称内存 / 信号交换 / 异步任务**三支柱，并把原语 lower 到 LLVM IR + bitcode；`shmem` 门面统一了 **NVSHMEM / ROCSHMEM+MORI / mxshmem（沐曦）/ ACLSHMEM（昇腾）** 四家。序列并行的两次 all-to-all 被定名为 **transpose（头维→序列维，融进 GEMM epilogue）** 与 **reverse（序列维→头维，融进 GEMM prologue）**。性能：AG+MoE **44.97×**、分布式 FlashDecode 1.7 TB/s、PCIe 场景 vs NCCL 3.11×、vs DeepEP 1.18×/1.44×（但 **64/128 卡 DeepEP 更优**，因缺 IBGDA）。**影响**：1566★、39 篇引用、**AMD MORI 官方采用它作为 EP 内核后端**。昇腾侧的独立移植（CANN ≥ 9.1.0）已用 **UDMA 引擎 + `dl.wait/dl.notify` 点对点信号量**替代全局 barrier；不过**高层 tile-centric 原语尚未开源**。

### 5. VWN（Virtual Width Networks）— 2025-11-14

**把"宽度"从物理维度变成可路由的虚拟维度。** 洞察是：嵌入查找只占极少算力，**扩宽嵌入几乎是免费的**，只有注意力/FFN 与宽度二次相关——于是把**嵌入宽度扩到 r×D**（4096→32K）而骨干宽度不变，层间用**广义超连接（GHC）**把超宽状态压回骨干、算完再扩回并携带（GHC 统一了此前的 HC 与 FC）。缩放律：loss 与 log₂r 近似线性（**r 每翻倍降约 0.0069**）；MoE-A3.3B 上 8× 虚拟宽度使达到同等 loss **少用 2.5×（下一 token）/ 3.5×（下 2-token）token**。代价：每 token 多几十到数百 FLOPs、激活显存 +8.8%，**真正的瓶颈是 I/O 而非算力**（论文自陈 1.5×–4× 才现实）。**影响两极**：论文本身仅 3 篇引用、无官方代码，但同族路线已成主流——DeepSeek 的 mHC 被 V4-Pro/Flash 采用（`hc_mult=4`）；**vllm-ascend 已把 VWN 落成 VWN-Eagle3（r=1.5）**，接受长度 0.75/0.50/0.30 优于 EAGLE3 的 0.68/0.40/0.18。另外，OE→VWN 这条线（含此前的 HC、FC）与 FlexPrefill、PHD-SWA **共享同一批作者**（Xun Zhou 出现在其中 4 篇），是同一条内部路线的产物。

### 6. Split-KV — 2026-11-04

**为 diffusion drafter 训练定制的上下文并行。** 前提是一条实证：drafter 训练里 **Q≪S**（anchor 采样出的 query 很短、上下文很长），且"context 变大而 query 预算固定时 acceptance 长度稳定"。现有 CP（Ulysses/Ring/RingX）的通信量都随 S 增长；LV-XAttn 虽只传 query，但 query 串行跳转且不做均衡。Split-KV 让 **KV 分片永不出 rank**、只复制 query：局部 key 是全局 key 的不相交划分，于是用 **log-sum-exp 合并**可**精确**重建注意力，再由 OProj 的线性性用 reduce-scatter 收尾。通信 `(P−1)/P·4QH` **与 S 无关**。效果：CP=64 保留 **85–91%** 弱扩展效率、最高 **3.67×** vs 最快 CP 基线；配套 cost-aware LPT 不平衡 **<1%**、规划快三个数量级。边界：内存里 `2PQ` 随 CP 度增长（复制 query 的代价）；只在 DFlash/Qwen3.5 上验证；**一周内的新论文，无引用、无第三方复现**。

### 7. SAE Interprets MoE — 2026-11-05

**把"专家负责什么"从"被选频率"换成"实际贡献"。** 关键观察：MoE 输出是 `Σ w_i·e_i`、SAE 编码器仿射 ⇒ 每个 latent 的 pre-activation 可**精确分解**到各专家（代数恒等式，不是近似）。在 Qwen3-30B-A3B 的 **layer 4/30/46** 上训练 **TopK SAE（2²⁰ latent、k=100）**，聚合出贡献份额并对 **τ=0.2** 建"专家—latent"**二部图**（dominance graph）；再用 GPT-5.5 自动解释主导集（每专家 ≤2000 个 latent，带随机对照）。发现：**贡献比 gating 集中得多**、多数 latent 只有 **1–2** 个主导专家、**最重叠的 20 对专家里 19 对同领域**，并揭示 Java vs 前端 Web、几何 vs 算术/多项式的**细分分工**，各领域占用专家数极不均衡。**注意归属**：作者单位是**上海财经大学**，但代码/权重/项目页全在 **ByteDance-Seed 组织**下。

### 8. MoLT（Mixture-of-Loops Transformer）— 2026-11-25

华中科技大学、ByteDance Seed 与多伦多大学合作研究循环层该传递什么。MoLT-R 保留本位置上一轮的残差，MoLT-KV 则每轮从词嵌入开始，只读取更早位置的反馈记忆。U-MoLT 进一步把建记忆与预测分给编码器、解码器，提示可以并行处理，每个新 token 只走一遍骨干。700M 模型以 232.8B token 匹配基线 400B 的验证损失，同样训满时计算量为 2.01 倍。3B MoE 固定末轮的十任务均分提高 2.1 个百分点，接近单轮基线的 Hybrid 延迟则测于约 113M 模型。[报告与图表](Seed-MoLT-技术洞察.md)

## 四、横向对比

| | **模型架构侧（第 1、2、3、5、8 篇）** | **系统侧（第 4、6 篇）** | **可解释性侧（第 7 篇）** |
| --- | --- | --- | --- |
| 关心的问题 | 如何权衡容量、训练算力、输入数据量与推理延迟 | 如何让**通信/占用**不再吃掉算力 | **专家到底负责什么** |
| 主要手段 | 哈希嵌入扩词表、动态稀疏、重复 token、超宽嵌入、跨轮 KV 反馈 | kernel 内单边通信、Q≪S 的 CP、算子融合 | SAE + 精确归因 + LLM 自动解释 |
| 验证方式 | 训练 loss / 下游 benchmark | 加速比 / 带宽 / rank-秒 | 主导集规模 / Jaccard 重叠 / 主题校验 |
| 落地形态 | 改模型结构（需重训）或推理期插件 | 改训练/推理栈（可渐进采用） | **诊断工具**（不改模型） |
| 成熟度信号 | OE 与 FlexPrefill 已有第三方接棒 | MORI 反向采用 TD；Split-KV 太新 | 代码+权重+项目页齐全，刚发布 |

## 五、系列关系与两条值得注意的共性

**① 同一批作者构成了"Seed 扩容"的作者内核。** 交叉核对 5 篇的作者列表可以发现：**Xun Zhou 出现在其中 4 篇**（OE、FlexPrefill、PHD-SWA、VWN），**Defa Zhu / Yutao Zeng / Banggu Wu / Qiyang Min / Hongzhi Huang** 覆盖 OE 与 VWN，**Yiyuan Ma / Jianqiao Lu** 分别覆盖 FlexPrefill 与 PHD-SWA。同一条内部链清晰可见：**HC（2024-09）→ FC（2025-03）→ OE（2025-01）→ VWN（2025-11）**。**Triton-distributed 是例外**，来自 Seed Infrastructures Team（Size Zheng 等 22 人），与前四篇无作者重叠。

**（新增）第 6、7 篇把这个图景扩了一档，也出现了两种新的"归属形态"**：
- **Split-KV**：**Tiantian Fan 同时出现在 VWN 与 Split-KV**，说明它接在同一条线上；但它是 **NUS / Stanford / ByteDance Seed 三方合作**，脚注写明 "work done during internship at ByteDance Seed"——**"实习期产出"是 Seed 与高校合作的常见形态**。
- **SAE Interprets MoE**：四位作者全部来自**上海财经大学**，与 Seed 员工无重叠；但**代码、SAE 权重、项目页都发布在 `ByteDance-Seed` 组织下**。所以它是"**Seed 发布的工作**"，而不是"Seed 员工的工作"——这是本系列里"机构与作者分离"最明显的一例。

**② 方法论高度一致：把"静态超参"变成"运行时/可规划的决策"。** OE 把词表大小变成可缩放维度并给出对数线性律；FlexPrefill 把稀疏率变成运行时旋钮 γ（并证明它是对偶变量）；VWN 把 r 变成可预测的缩放维度；PHD 把"KV 是否驻留"变成生命周期策略；Triton-distributed 把通信从"算子外的调用"变成"kernel 内的一次访存"。**五篇共享同一个母题：为已被当作固定超参的设计维度，寻找可解释、可规划、可组合的表达方式。**

**（新增）第 6、7 篇延续了同一母题，但换了一个更"元"的层次**：Split-KV 把"通信量"从"随上下文长度增长"改成"与长度无关"（换的是**通信对象**，不是通信方式）；SAE 把"专家语义"从"按领域标注计数"改成"按贡献精确归因"（换的是**度量单位**，不是度量工具）。**二者都不是"做得更快更准"，而是"换一个坐标系，让原本不可测/不可控的量变得可测/可控"**——这与前五篇的"把超参变成决策"是同一种思维。

**MoLT 的作者联系。** 核对署名后，MoLT 六位作者与本目录前七篇均无直接重合。其直接前作 MoDA 有三位共同作者（Lianghui Zhu、Shijie Wang、Xinggang Wang），MoDA 的 Yutao Zeng 和 Ya Wang 又同时出现在 OE 与 PHD-SWA 的作者表中。[逐篇署名核查](MoLT-Mixture-of-Loops-Transformer/research/技术谱系与影响-调研笔记.md)

## 六、未决事项与阅读建议

| 项 | 说明 |
| --- | --- |
| **MoLT 的同规模对照** | 尚待验证 3B MoE 在 Hybrid 调度下的任务质量和服务延迟，也缺与基线等 FLOPs 且各自完成学习率衰减的训练对照。[实验核查](MoLT-Mixture-of-Loops-Transformer/research/实验证据-调研笔记.md) |
| ⏳ **待你确认的一处修订** | [Seed-FlexPrefill-技术洞察.md](Seed-FlexPrefill-技术洞察.md) 的 §3.1/§3.7 尚未补入两项内容：①The Sparse Frontier 的独立反证（τ=0 条件下不如均匀 Vertical-Slash）；②引用坐标系（138 篇 vs MInference 487 / NSA 551 / MoBA 221，且 HF upvote 仅 1）。本文 §三.2 已按最新口径陈述，但那份详细报告仍待打补丁。 |
| 🆕 **第 6、7 篇是新论文** | 均发表于 **2026-11-04/05**，本报告写于 2026-11-11，**尚无引用、无第三方复现**。因此两篇的第 3 章以"谱系定位 + 变种预测"为主，并按约定显式标注"尚无影响证据"——**不要把它们当作已被验证的结论引用**。 |
| ⚠️ **SAE 正文表格数字未获取** | 该文 arXiv **HTML 不存在（404）**、PDF 为 CID 编码字体，无法直接抽正文。报告中的方法/规模/阈值均来自**官方仓库 README 与摘要**；**Table 1 / Table 2 的具体数字未获取**，已在附录 C 标注。 |
| 想快速判断"值不值得做" | 先读每篇的 **TL;DR 表** + **§3 技术影响**；篇内的"未找到/不可外推"小节是最容易被忽略、也最关键的部分。 |
| 与国产硬件最相关 | 第 4 篇（Triton-distributed，含昇腾移植与 UDMA 实践）。 |
| 最容易踩坑的两处 | ①PHD-SWA 常被当成"通用 SWA"，实际是**token 类型分化 SWA**且**无长上下文验证**；②"flex attention"常被混为 PyTorch 的 `flex_attention`，与 FlexPrefill **无同源、无互引、无代码依赖**。 |
