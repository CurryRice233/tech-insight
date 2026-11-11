# ByteDance Seed SAE Interprets MoE（用稀疏自编码器解构 MoE 专家的分工）技术洞察

> **洞察对象**：*SAE Interprets MoE: Sparse AutoEncoders Reveal That MoE Experts Exhibit Human-Interpretable Fine-Grained Specialization*
> **论文**：arXiv:2611.08089（**v1 2026-11-05**，cs.LG，仅一版）
> **作者**：Anyuan Zhuo、Shaohua Zhang、Yuan Lin、**Pinyan Lu（陆品燕）** —— 作者单位 **上海财经大学（SUFE）**
> **代码**：[ByteDance-Seed/SAE-interprets-MoE](https://github.com/ByteDance-Seed/SAE-interprets-MoE)（Apache-2.0，4★，2026-11-05 创建）
> **SAE 权重**：[ByteDance-Seed/Qwen3-30B-A3B-MoE-SAE](https://huggingface.co/ByteDance-Seed/Qwen3-30B-A3B-MoE-SAE)（Hugging Face）
> **项目页**：[bytedance-seed.github.io/SAE-interprets-MoE](https://bytedance-seed.github.io/SAE-interprets-MoE/)（含 128 个专家的交互式浏览器）
> **文档版本**：2026-11-11
> **系列关系**：本报告是"ByteDance Seed 技术洞察"系列的第 7 篇（前序：[VWN](Seed-VWN-技术洞察.md)、[Over-Encoding](Seed-OE-技术洞察.md)、[FlexPrefill](Seed-FlexPrefill-技术洞察.md)、[PHD-SWA](Seed-PHD-SWA-技术洞察.md)、[Triton-distributed](Seed-Triton-distributed-技术洞察.md)、[Split-KV](Seed-Split-KV-技术洞察.md)）。

> ⚠️ **归属澄清（本文最重要的元信息）**
> **作者在高校，产出在字节。** 四作者的单位是**上海财经大学**，但**代码、SAE 权重、项目页全部发布在 `ByteDance-Seed` 组织下**，论文亦以 ByteDance Seed 名义对外。按仓库"按公司/实验室分类"的规则，本篇归入 **ByteDanceSeed/**（而非 SUFE），并在附录中记录作者单位。
> 这正是 skill 提醒的"机构错配"：**论文正文的 affiliation、开源组织、作者个人主页可能指向三个不同主体**。

> **目录与流程约定**：仓库根目录只放技术洞察文档，每个技术洞察一个文件夹；调研笔记统一收在对应文件夹的 `research/` 下，图表资产收在 `assets/` 下；调研完成后自动清理原始抓取件。

---

## 0. 结论速览（TL;DR）

| 维度 | 结论 |
| --- | --- |
| **技术定位** | 一套**用稀疏自编码器（SAE）在"特征空间"里解剖 MoE 专家分工**的方法：不在领域标注语料上数"专家被选了几次"，而是测"**专家对哪些语义特征有实际贡献**" |
| **核心洞察** | MoE 层的输出是**路由加权求和** `y = Σ w_i · Expert_i(x)`，而 **SAE 编码器是仿射的** ⇒ 每个 latent 的 pre-activation 可以**精确分解**到各专家头上。于是"专家负责什么"从"被选中频率"变成"**贡献份额**" |
| **关键构造** | ①**贡献份额** `s(j,i)`：把 (专家, latent) 的贡献在专家维归一化；②**dominance graph**：对贡献分数取阈值 **τ = 0.2**，得到"专家—latent"二部图；③**Jaccard 重叠**衡量两个专家的主导集重合度 |
| **实证对象** | **Qwen3-30B-A3B** 的 **layer 4 / 30 / 46**（每层 128 专家）；SAE 为 **TopK，2²⁰ 个 latent，k = 100**，每层一个 |
| **主要发现（摘要口径）** | ①**贡献比 gating 集中得多**；②**多数 latent 只有 1–2 个主导专家**；③主导集的重叠**集中在少数专家对**上；④自动解释揭示"**粗粒度领域之下的细分分工**"——例如 **Java vs 前端 Web 代码**、**几何 vs 算术/多项式**分别由不同专家承担；⑤**各粗粒度领域占用的专家数极不均衡** |
| **配套发现（仓库口径）** | **最重叠的 20 对专家中，有 19 对落在同一个领域内**——说明"重叠"不是噪声，而是**领域内的协同** |
| **工程规模** | 验证集约 **1.5B tokens**（Dolma 3 + Dolci-Think + Dolci-Instruct，截断 4096）；Qwen3-30B-A3B bf16 约 **61 GB**，每层 fp32 SAE 编码器 **8 GB** ⇒ 追踪三层需 **2×80 GB** GPU |
| **关键判断** | 它的价值不在"又一种可解释性"，而在**把 MoE 的分析单位从"专家"换成"特征"**：一旦有了"专家→特征"的二部图，**路由分析、专家剪枝/合并、负载均衡、甚至 MoE 的容量规划**都能获得一个可度量的语义坐标系 |

---

## 1. 技术背景：业界在什么场景下遇到什么问题

### 1.1 场景一：MoE 越用越多，但"专家到底负责什么"仍无共识

MoE 已成主流扩容手段（每 token 只激活少数专家），但一个基础问题长期悬空：**单个专家在语义上负责什么？** 这直接影响多个下游决策：

- **可解释性/安全**：某个专家被异常激活时，意味着什么？
- **专家剪枝与合并**：哪些专家冗余、可以合并？
- **负载均衡**：不均衡是"路由 bug"还是"领域真的需要更多专家"？
- **容量规划**：新增专家应该补在哪个领域？

### 1.2 场景二：既有方法在三个地方失真

论文对既有做法（在**领域标注语料**上统计专家的**选择频率**）提出三条批评：

| 缺陷 | 含义 | 后果 |
| --- | --- | --- |
| **分类体系预先固定** | 用人工领域标签（数学/代码/多语言…）当坐标系 | 只能看到"粗粒度领域"，**发现不了领域内部的分工** |
| **粒度粗** | 统计单位是"专家 vs 领域" | 无法回答"这个专家处理 Java 还是前端" |
| **记录"被选中"而非"实际贡献"** | 只看 router 选谁 | 一个被频繁选中但**输出被路由权重压低**的专家，会被误判为"重要" |

第三条尤其关键：**router 的选择是一个"意图"，而实际输出贡献是"结果"**——两者可能显著背离。

### 1.3 场景三：SAE 已被证明能拆解 dense 模型的残差流，但少有人用它拆 MoE

稀疏自编码器（SAE）在可解释性领域的标准用法是：在 dense 模型的**残差流**上训练一个过完备稀疏字典，把"多义激活"分解成"单义特征"。但 MoE 的特殊结构（**多个专家 + 路由加权求和**）此前很少被这样拆解——而这恰恰是一个**天然可分解**的结构。

### 1.4 场景四：MoE 的输出结构使"精确归因"成为可能

这是本篇的方法论支点。MoE 层输出：

```
y = Σ_{i ∈ TopK} w_i · Expert_i(x)          （路由加权求和）
```

若 SAE 编码器是仿射的（`z = ReLU(y·W_enc + b_enc)`，再过 TopK），则**每个 latent 的 pre-activation 对 `y` 是线性的**，于是它对各专家的贡献可以**逐项拆开**——不是近似，是**代数上的精确分解**。dense 模型做不到这一点（没有"专家"这个可加分解的单位）。

### 1.5 问题图谱（汇总）

```mermaid
flowchart TB
    subgraph Q["悬空的问题"]
        A1["MoE 越用越多"]
        A2["但单个专家负责什么，无共识"]
    end
    subgraph DOWN["受影响的决策"]
        B1["可解释性 / 安全审计"]
        B2["专家剪枝与合并"]
        B3["负载均衡：bug 还是真需求"]
        B4["容量规划：新专家补在哪"]
    end
    subgraph OLD["既有方法的三处失真"]
        C1["领域标签预先把坐标系钉死<br/>→ 看不到领域内部分工"]
        C2["粒度粗：专家 vs 领域"]
        C3["只记『被选中』，不记『实际贡献』<br/>→ 高选择 ≠ 高贡献"]
    end
    subgraph NEW["本方法：换坐标系"]
        D1["在 MoE 层输出上训 SAE<br/>→ 得到『特征』作为坐标"]
        D2["利用 router 加权求和 + 仿射编码器<br/>→ 每个 latent 精确分解到专家"]
        D3["聚合出 contribution share s(j,i)<br/>→ dominance graph（τ=0.2）"]
        D4["对主导集做自动解释<br/>→ 专家语义标签与领域划分"]
    end
    A1 --> A2
    A2 --> DOWN
    DOWN --> OLD
    OLD --> NEW
    NEW --> OUT["可度量的『专家→特征』语义坐标系"]
```

---

## 2. 技术介绍

### 2.1 一句话定义与核心洞察

**在 MoE 层的输出上训练一个稀疏自编码器，把"专家对每个 latent 的贡献"精确算出来；再按贡献给每个专家配一组"主导 latent"，用 LLM 自动解释这组 latent，就得到了这个专家在语义上到底做什么。**

核心洞察一句话：**MoE 的"加权求和"结构 + SAE 的"仿射编码"结构，两者相乘正好给出一个精确的归因通道**——这让"专家语义"第一次可以被**定量、细粒度、无预设分类**地测量。

### 2.2 精确分解：为什么能"算"而不是"猜"

记 MoE 层输出 `y ∈ R^d`，SAE 的编码器为 `z = ReLU(y·W_enc + b_enc)`（再过 TopK 保留 `k` 个）。

因为 `y` 本身是专家输出的加权和 `y = Σ_i w_i·e_i`，且编码器仿射，所以 latent `j` 的 pre-activation 可以写成：

```
(z_j 的 pre-activation) = (Σ_i w_i·e_i)·W_enc[:,j] + b_enc[j]
                        = Σ_i [ w_i · (e_i·W_enc[:,j]) ] + b_enc[j]
                          └──────── 专家 i 对 latent j 的贡献 ────────┘
```

**每一括号项就是专家 `i` 对 latent `j` 的贡献**——无需近似、无需梯度归因，是代数恒等式。

论文在实现上（仓库 `contribution/trace.py`）对每个被追踪层 hook MoE block，在前向中完成上述计算，按 `(expert, latent)` 累加。**两个严格约定**：

1. **latent 被视为"激活"的条件**：既被 TopK 选中，**且**激活值 > 0（避免 ReLU 截断后的零激活被计入）；
2. **份额归一化**：聚合后按专家维归一化，得到贡献份额 `s(j,i)`（论文式 9），使不同 latent 之间可比。

### 2.3 dominance graph：把"贡献"变成"归属"

把贡献份额在语料上平均后，对每个 latent 取**阈值 τ = 0.2**：份额超过阈值的专家即为该 latent 的**主导专家（dominator）**。于是得到一个**"专家—latent"二部图**：

```
专家 e ──(成为 latent j 的 dominator)── latent j
```

- 一个 latent 的 dominator 数 = 该特征的"责任专家数"（论文报告**多数 latent 只有 1–2 个**）；
- 一个专家的主导集 = 它主要负责的那组 latent（可交给 LLM 自动解释）。

```mermaid
flowchart LR
    subgraph LAYER["某一 MoE 层"]
        direction TB
        X["输入 x"] --> R["Router<br/>TopK 选 k 个专家"]
        R --> E1["Expert 1"]
        R --> E2["Expert 2"]
        R --> EK["Expert k"]
        E1 --> SUM["加权求和 y = Σ w_i·e_i"]
        E2 --> SUM
        EK --> SUM
    end
    SUM --> SAE["SAE 编码器（仿射）<br/>z = ReLU(y·W_enc + b_enc) → TopK_100"]
    SAE --> DEC["精确分解：<br/>专家 i 对 latent j 的贡献"]
    DEC --> AGG["语料聚合 + 按专家归一化<br/>→ 份额 s(j,i)"]
    AGG --> DG["dominance graph<br/>τ = 0.2"]
    DG --> INT["对主导 latent 做 auto-interpretation<br/>→ 专家语义标签"]
```

### 2.4 三个分析视角

| 视角 | 做法 | 回答的问题 |
| --- | --- | --- |
| **rank profile**（§4.1, Fig 2） | 比较"gating 排名"与"贡献排名" | **选择频率与实际贡献差多少？** 结论：贡献远比 gating 集中 |
| **dominance graph**（§4.2） | 统计二部图的度分布（τ=0.2） | 专家/ latent 的连接度是否符合"少数专家管很多特征" |
| **dominance overlap**（§4.3, Table 1） | 两两专家主导集的 **Jaccard 重叠** | **哪些专家在干同一类事**（可用于合并/协同分析） |

### 2.5 自动解释流水线

1. 对某专家的主导集，**均匀抽样最多 2000 个 latent**；
2. 用 **GPT-5.5**（`gpt-5.5-2026-04-24`，OpenAI 兼容端点）按固定 prompt 为每个 latent 生成**一句话解释**；
3. 得到该专家的"解释集合"；
4. **主题校验**（§5.2, Table 2）：让 LLM 判断每条解释是否属于某主题，并与"从其它专家随机抽 2000 条"做**对照**，以排除"任何专家都像"的假阳性；
5. **专家分域**（§5.3, Fig 5）：把 128 个专家的标签聚成 **11 个领域**，统计各领域占用的专家数。

> **方法论亮点**：Table 2 里的 **Random 行**（从其它专家随机采样做对照）是这套自动解释能否被信任的关键——没有对照，"某专家 80% 的解释都关于代码"这句话是不可证伪的。

### 2.6 类图（UML）

```mermaid
classDiagram
    class MoEHook {
        +int layer
        +trace_forward(x) Tensor
        +per_expert_outputs() List
        +router_weights() Tensor
    }
    class SAE {
        +int n_latents
        +int k
        +Tensor W_enc
        +Tensor b_enc
        +Tensor W_dec
        +Tensor b_dec
        +encode(y) Tensor
        +decode(acts) Tensor
    }
    class ContributionTracer {
        +accumulate(expert, latent, value) void
        +aggregate() Tensor
    }
    class DominanceGraph {
        +float tau
        +build(shares) Graph
        +dominators(latent) List
        +dominant_set(expert) Set
    }
    class AutoInterp {
        +int n_samples
        +explain(latents) List
        +theme_check(theme) float
        +label_expert(expert) str
    }
    MoEHook --> SAE : 对层输出编码
    SAE --> ContributionTracer : 仿射分解
    ContributionTracer --> DominanceGraph : 份额 s(j,i)
    DominanceGraph --> AutoInterp : 主导集
```

### 2.7 计算流程时序（UML）

```mermaid
sequenceDiagram
    autonumber
    participant D as 验证集（1.5B tokens）
    participant M as Qwen3-30B-A3B（layer 4/30/46）
    participant S as SAE（TopK, 2^20, k=100）
    participant C as 贡献累加器
    participant G as dominance graph

    D->>M: 前向（截断 4096 token）
    M->>M: Router 选 TopK 专家，得到 w_i 与 e_i
    M->>S: 把 MoE 层输出 y 送入 SAE 编码器
    S->>C: 分解出「专家 i 对 latent j 的贡献」（仿射恒等式）
    C->>C: 按 (expert, latent) 跨语料累加<br/>（仅计 TopK 且激活>0 的 latent）
    C->>G: 归一化为份额 s(j,i)
    G->>G: 阈值 τ=0.2 → 二部图
    G->>G: 度分布 / Jaccard 重叠
    Note over G: 下游：auto-interp → 专家标签 → 11 个领域
```

### 2.8 实验配置与规模（仓库口径）

| 项 | 值 |
| --- | --- |
| 模型 | **Qwen3-30B-A3B** |
| 追踪层 | **layer 4 / 30 / 46**（每层 128 专家） |
| SAE | **TopK SAE，2²⁰（约 105 万）latent，k = 100**，每层一个 |
| SAE 权重形状 | `W_enc [2048, 2²⁰]`、`b_enc [2²⁰]`、`W_dec [2²⁰, 2048]`（行单位 L2）、`b_dec [2048]` |
| 编/解码 | `TopK_100(ReLU(y·W_enc + b_enc))`；`acts·W_dec + b_dec`（编码器不减 `b_dec`，训练时的缩放已折进权重） |
| 验证数据 | 约 **1.5B tokens**：Dolma 3 预训练 **5/8** + Dolci-Think（推理 CoT）**1/4** + Dolci-Instruct **1/8**；截断 **4096** |
| 阈值 | dominance graph 的 **τ = 0.2** |
| 显存 | 模型 bf16 约 **61 GB** + 每层 fp32 编码器 **8 GB** ⇒ 三层一遍需 **2×80 GB** |
| 自动解释 | GPT-5.5；每专家最多抽 **2000** 个 latent；对照为"其它专家随机 2000 条" |
| 规模 | layer 30 共 **128 专家 → 11 个领域** |

### 2.9 主要发现（摘要 + 仓库口径）

| 发现 | 含义 |
| --- | --- |
| **贡献比 gating 集中得多** | "被频繁选中"的专家未必"贡献大"——**选择 ≠ 贡献**，这是本方法最核心的实证结论 |
| **多数 latent 只有 1–2 个 dominator** | 特征在专家层面是**稀疏归属**的，而非"多专家平均承担" |
| **主导集重叠集中在少数专家对** | 大多数专家彼此"正交"，少数成对专家高度重叠 |
| **最重叠的 20 对里有 19 对同领域** | 重叠是**领域内协同**，不是随机噪声（§5.3） |
| **领域之下的细分分工** | 存在专门处理 **Java** 与专门处理**前端 Web 代码**的专家；**几何**与**算术/多项式**也分别由不同专家承担 |
| **各领域占用专家数极不均衡** | 粗粒度领域之间资源分配高度不均 |

### 2.10 局限（论文自陈 + 方法本身）

1. **只在 Qwen3-30B-A3B 的三层上做**：4/30/46 是否代表整体？不同架构（DeepSeek 系/细粒度专家）是否成立未知。
2. **SAE 的已知问题**：feature splitting（一个语义被拆成多个 latent）、latent 覆盖不全、对 SAE 宽度与 `k` 敏感——这些都会传导到"主导集"。
3. **贡献是"线性归因"**：它把 `y` 的贡献按专家拆开，但**不考虑专家之间的非线性交互**（路由是离散的，换一个专家可能整条路径都变）。
4. **阈值 τ=0.2 是人为选择**：主导集大小、重叠结论都对 τ 敏感；论文给了 τ 的度分布分析，但**没有给出"τ 怎么选"的原则**。
5. **自动解释依赖一个闭源强模型**（GPT-5.5），**可复现性受 API 版本影响**；且 LLM 解释本身有幻觉风险。
6. **成本不低**：三层需 2×80GB、1.5B tokens 前向、每专家 2000 条 LLM 解释。

---

## 3. 技术影响

### 3.1 影响力的坐标系（**发表 6 天，尚无影响证据**）

| 维度 | 状态 |
| --- | --- |
| 引用数 | **尚无可统计引用**（v1 2026-11-05） |
| 同行评审 | 无会议/期刊信息（预印本，cs.LG） |
| 开源 | ✅ **代码 + SAE 权重 + 项目页三件套齐全**（Apache-2.0，4★），**可复现性在本批三篇里最好** |
| 产业落地 | 无外部采用（刚发布） |

> 值得单独指出：**"代码 + 权重 + 交互式项目页"同时发布的规格，明显高于一般学术论文**——这更像产研团队的交付方式，也是它被归入 ByteDance Seed 的另一个侧证。

### 3.2 影响一：MoE 分析的单位从"专家"换成"特征"

过去的 MoE 分析几乎都以专家为原子（"第 7 个专家负责数学"）。本方法给出的是**二部图**：专家 ↔ 特征。这让一系列原本定性的事情变得可计算：

- **剪枝/合并**：Jaccard 重叠高的专家对是合并的第一批候选；
- **负载均衡**：负载不均可以解释为"某些领域的特征天然需要更多专家"，而不是路由 bug；
- **容量规划**：新增专家应补在"特征多但专家少"的领域（论文发现各领域专家数极不均衡）。

**推测**：这套"专家—特征"图会成为 MoE 诊断的标配工具之一，类似 attention head 可视化之于 Transformer。

### 3.3 影响二：给"MoE 可解释性"提供了一条不依赖标注的路径

既有方法依赖**领域标注语料**（人先定好 taxonomy）。本方法**不需要任何领域标签**——它从模型自身输出里长出坐标系，再用 LLM 事后命名。这在多语言/多模态/垂直领域语料上尤其有价值（因为标注成本高且容易带偏见）。

### 3.4 变种技术（已出现/相邻）

| 工作 | 与本篇的关系 |
| --- | --- |
| **SAE on dense 残差流**（Anthropic 系工作等） | 方法论母体；本篇把它搬到 **MoE 层输出**并利用可加结构 |
| **MoE 路由分析（选择频率/领域计数）** | 被本篇直接对标并指出三处失真 |
| **expert merging / pruning** | 下游应用；Jaccard 重叠提供合并候选 |
| **attribution / circuit 分析** | 同属"归因"家族；本篇的归因是**代数精确**的（因为 MoE 是可加结构） |
| **LLM-as-judge 的自动解释** | 本篇的标注环节；Table 2 的 Random 对照是其可信度保障 |

### 3.5 变种技术（方向预测，**均为推测**）

| # | 方向 | 核心想法 | 支撑证据 | 受益场景 | 风险 |
| --- | --- | --- | --- | --- | --- |
| 1 | **跨层追踪同一特征** | 同一语义在 layer 4/30/46 是否由"同源"专家承担 | 论文已追踪三层，但未做跨层对齐 | 深度方向的可解释性 | 层的表征空间不同，latent 不可直接对齐 |
| 2 | **用主导集指导专家合并** | Jaccard 高的专家对合并后微调 | 19/20 最重叠对同领域 | 压缩 MoE、降低 EP 通信 | 合并可能损失细分能力 |
| 3 | **非线性归因** | 引入 Shapley/消融，捕捉专家间交互 | 论文自陈只做线性归因 | 更准的责任划分 | 组合爆炸、成本高 |
| 4 | **把 τ 变成可学习/自适应** | 按 latent 的贡献分布自适应定阈值 | 论文固定 τ=0.2 | 不同层的稀疏度差异 | 阈值不统一则跨层不可比 |
| 5 | **从"解释"走向"控制"** | 用主导集做定向干预（抑制/增强某领域专家） | 二部图给出"专家→语义"映射 | 安全对齐、领域增强 | 干预可能破坏路由平衡 |
| 6 | **多模态 MoE** | 视觉/语音 MoE 的专家分工 | 方法不依赖文本 | 多模态模型诊断 | 跨模态特征的可解释性更弱 |
| 7 | **SAE 质量对结论的敏感性分析** | 换宽度/k/种子看主导集是否稳定 | 论文未做 | 结论可信度 | 计算成本随组合增长 |

### 3.6 风险与不确定性

1. **新到无法评估**：6 天、无引用、无第三方复现。
2. **单模型单架构**：Qwen3-30B-A3B（128 专家/层）；细粒度专家（如 DeepSeek 的 256 专家 + 共享专家）是否成立未知。
3. **SAE 的固有偏差**：feature splitting 会让"主导集"被人为切碎，从而**低估专家的语义广度**。
4. **线性归因的边界**：MoE 的路由是离散的，线性分解描述的是"当前路由下"的贡献，**不是反事实贡献**。
5. **LLM 解释的可信度**：依赖 GPT-5.5 与特定 prompt；论文用 Random 对照缓解，但**解释的"正确性"仍无金标准**。
6. **成本门槛**：复现需 2×80GB + 大规模前向 + 大量 LLM 调用。

### 3.7 对研发团队的启示

> 结合本仓库上下文（Ascend/NPU、TorchTitan、Qwen 实验、MoE 训练）。

| 优先级 | 建议 | 理由 |
| --- | --- | --- |
| **P0** | 直接**复用其 SAE 权重与代码**做一次复现（权重已开源，成本最低） | 本批三篇里唯一"开箱可跑"的；能在自有环境验证"贡献 ≠ 选择"这一结论 |
| **P0** | 把 **dominance graph** 作为 MoE 诊断的常规工具（先只看 layer 0/中间/末尾三层） | 比"按领域统计专家频率"信息量大得多，且不需要标注 |
| **P1** | 用它指导**专家合并/剪枝**的候选筛选（Jaccard 高者优先） | 19/20 最重叠对同领域，说明合并有语义基础 |
| **P1** | 若做 MoE 负载均衡，先区分"路由 bug"与"领域真需求" | 论文发现各领域占用专家数极不均衡——不均衡可能是**合理的** |
| **P2** | 在 Ascend 上评估 SAE 前向的开销（8GB/层的 fp32 编码器） | 复现的主要显存瓶颈在 SAE 侧 |
| **P2** | 关注是否扩展到更多层/更多模型 | 目前只有三层、一个模型 |

---

## 附录 A. 参考资料

| # | 资料 | 链接 |
| --- | --- | --- |
| 1 | 论文（arXiv:2611.08089） | https://arxiv.org/abs/2611.08089 |
| 2 | 代码仓库（Apache-2.0，含各实验 `run.sh`） | https://github.com/ByteDance-Seed/SAE-interprets-MoE |
| 3 | SAE 权重（每层 `sae.safetensors` + `config.json`） | https://huggingface.co/ByteDance-Seed/Qwen3-30B-A3B-MoE-SAE |
| 4 | 项目页（含 128 专家交互浏览器） | https://bytedance-seed.github.io/SAE-interprets-MoE/ |
| 5 | 论文检索页（含代码链接） | https://papers.cool/arxiv/2611.08089 |
| 6 | Qwen3-30B-A3B（被分析模型） | https://huggingface.co/Qwen/Qwen3-30B-A3B |
| 7 | Olmo 3 / Dolma 3 / Dolci（验证数据来源） | https://huggingface.co/datasets/allenai/olmo-mix-1124 |

> 说明：SAE 的原始方法论文献（Anthropic 的 sparse autoencoder 系列）**未在本轮逐一核实编号**，故不列出可能错误的链接。

## 附录 B. 术语表

| 术语 | 英文 / 缩写 | 含义 |
| --- | --- | --- |
| 稀疏自编码器 | SAE, sparse autoencoder | 过完备 + 稀疏瓶颈的自编码器，用于把多义激活拆成单义特征 |
| TopK SAE | — | 只保留激活最大的 k 个 latent 的 SAE（本篇 k=100） |
| 贡献份额 | contribution share `s(j,i)` | 专家 i 对 latent j 的贡献，在专家维归一化 |
| 主导专家 | dominator | 对某 latent 的份额超过阈值 τ 的专家 |
| 主导集 | dominant set | 某专家主导的全部 latent |
| 主导图 | dominance graph | 专家与 latent 的二部图（τ=0.2） |
| 自动解释 | auto-interpretation | 用 LLM 为一组 latent 生成自然语言解释 |
| 主题校验 | theme check | 判断解释是否属于某主题，并与随机对照比较 |

## 附录 C. 事实、推测与资料核查

### C.1 事实与推测的分界

| 类别 | 内容 |
| --- | --- |
| **已证实事实（一手·仓库/摘要）** | 题目/作者/日期；**代码、权重、项目页均在 ByteDance-Seed 组织下**（Apache-2.0、4★、2026-11-05 创建）；SAE 规格（TopK、2²⁰、k=100、每层一个、权重形状与编解码公式）；贡献统计的实现口径（hook MoE block、仅统计 TopK 且激活>0 的 latent、按专家归一化）；dominance graph 的 **τ=0.2**；Jaccard 重叠；**19/20 最重叠对同领域**；验证集构成（1.5B tokens、三源配比、4096 截断）；显存需求（61GB + 8GB/层、2×80GB）；自动解释（GPT-5.5、每专家≤2000 latent、Random 对照）；layer 30 有 128 专家、聚成 11 个领域；摘要中的四条主要发现（贡献比 gating 集中、多数 latent 1–2 个 dominator、重叠集中、细分分工与领域不均） |
| **⚠️ 未获取/待核** | **论文正文的 Table 1 / Table 2 具体数字**（HTML 404、PDF 为 CID 编码无法直接抽文）；式 6/7/9 的确切形式（仅从仓库说明推断语义）；rank profile 的具体倍数；各领域专家数的具体分布 |
| **分析推测（文中已标注）** | §3.2/§3.3 的影响判断；§3.5 的 7 个方向；§3.7 建议优先级；"这套图会成为 MoE 诊断标配"的推断 |
| **未找到** | 会议接收；引用数（新政论文，属"尚无可统计"）；第三方复现；跨模型/跨层验证 |

### C.2 归属核实过程（值得记录的方法论）

1. arXiv abs 页只给作者名，**不显示机构**；
2. 检索作者 → **Pinyan Lu 的主页在 `scai.sufe.edu.cn`** ⇒ 初步判断为上海财经大学；
3. 但论文声明"SAEs and code are available"，追到 **`github.com/ByteDance-Seed/SAE-interprets-MoE`**，且 SAE 权重、项目页同属 ByteDance-Seed ⇒ 判定为 **ByteDance Seed 出品、作者单位 SUFE（合作）**；
4. 因此本报告归入 `ByteDanceSeed/`，而非 `SUFE/`。

> 这正是 skill 第 1 步强调的"**论文 affiliation / 开源组织 / 作者主页可能是三个不同主体**"的实例。

### C.3 调研支撑文件（工作区内）

| 路径 | 内容 |
| --- | --- |
| `ByteDanceSeed/SAE-MoE-Interpretability/research/SAE-MoE-机制精读-调研笔记.md` | 逐节精读笔记（含仓库核实、公式语义、可获取的实验数字） |
| `ByteDanceSeed/SAE-MoE-Interpretability/assets/` | mermaid 图表产物与 `预览.html` |
