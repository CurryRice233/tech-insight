# ByteDance Seed Split-KV（Diffusion Drafter 训练的上下文并行）技术洞察

> **洞察对象**：*Split-KV: Efficient Context Parallelism for Training Diffusion Drafters*
> **论文**：arXiv:2611.05926（**v1 2026-11-04**，仅一版）
> **机构**：1 National University of Singapore（Geng Zhang、Yang You）· 2 Stanford University（Fangzhao Zhang）· **3 ByteDance Seed（Cong Xie、Tiantian Fan）**
> **署名细节**：Geng Zhang 与 Fangzhao Zhang 为共同一作；脚注明确 "**Work done during internship at ByteDance Seed**"；通讯作者 Yang You（NUS）
> **代码**：[github.com/zxgx/verl](https://github.com/zxgx/verl)（论文声明有代码，见 §2.9 核实结果）
> **文档版本**：2026-11-11
> **系列关系**：本报告是"ByteDance Seed 技术洞察"系列的第 6 篇（前序：[VWN](Seed-VWN-技术洞察.md)、[Over-Encoding](Seed-OE-技术洞察.md)、[FlexPrefill](Seed-FlexPrefill-技术洞察.md)、[PHD-SWA](Seed-PHD-SWA-技术洞察.md)、[Triton-distributed](Seed-Triton-distributed-技术洞察.md)）。
> **目录与流程约定**：仓库根目录只放技术洞察文档，每个技术洞察一个文件夹；调研笔记统一收在对应文件夹的 `research/` 下，图表资产收在 `assets/` 下；调研完成后自动清理原始抓取件。

---

## 0. 结论速览（TL;DR）

| 维度 | 结论 |
| --- | --- |
| **技术定位** | 面向 **diffusion drafter（扩散草稿模型）训练**的**精确**上下文并行（CP）方法：让**KV 分片留在本地**，每层注意力的通信**只传 query 大小的张量**，从而让通信量与上下文长度 **S 解耦** |
| **核心洞察** | diffusion drafter 的训练存在 **Q ≪ S** 的结构性不对称（anchor 采样产生的 query 很短、上下文很长），而 Ulysses / Ring / RingX / LV-XAttn 的通信量都随 S 增长——**把这个不对称利用起来，通信就能只与 Q 有关** |
| **为什么能"精确"** | 局部 key 集合是全局 key 的**不相交划分**，于是单机结果可由各 rank 的 `(o_p, ℓ_p)` 通过 **log-sum-exp 合并**精确重建（式 3–5）；再由 `OProj` 的线性性把输出投影与求和交换顺序，用 **reduce-scatter** 落地 |
| **通信/内存（Table 1）** | Split-KV 通信 `(P−1)/P · 4QH`（**与 S 无关**），峰值内存 `(2(S+Q)+2PQ)·H/P`；对比 Ulysses `(P−1)/P·4H(S+2Q)`、Ring `2(3P−2)/P·(S+Q)H`、LV-XAttn `2(3P−2)/P·QH` |
| **效果（论文自报）** | CP=64 时保留 **85–91% 弱扩展效率**；相对**最快的 CP baseline 最高 3.67×**；配套的 cost-aware LPT **不平衡 < 1%**，且**规划速度比最好的负载均衡基线（DCP）快三个数量级** |
| **实证前提（很关键）** | 论文先做了控制实验：**context 增大但 query 预算固定时 acceptance length 保持稳定**；而**增大 query 预算收益递减**——这两条共同确立了 Q≪S 是可用的工作区间（否则整套设计没有意义） |
| **实验平台** | 最多 8 节点 × 8 加速器（节点内 600 GB/s 双向、跨节点 400 Gb/s RDMA）；工作负载是 **Qwen3.5-35B-A3B（8 层 drafter）与 Qwen3.5-27B（5 层 drafter）** 的 DFlash drafter |
| **关键判断** | 这是**"为特定训练形态定制 CP"**的典型样本：它不以"更强的通信原语"取胜，而以**"承认 Q≪S 并据此重排通信/均衡的抽象"**取胜。它的价值外溢到所有"query 少、context 多"的训练场景（长上下文 SFT、RAG 蒸馏、多模态 cross-attention），而不只是 diffusion drafter |

---

## 1. 技术背景：业界在什么场景下遇到什么问题

### 1.1 场景一：推测解码的草稿模型从"自回归"走向"扩散"

推测解码用一个便宜的 drafter 先猜若干 token，再由目标模型一次前向验证，从而缓解 decode 的访存瓶颈。drafter 有两条路线：

| | **自回归 drafter** | **扩散 drafter（本篇对象）** |
| --- | --- | --- |
| 代表 | **EAGLE** 家族、**MTP**（DeepSeek 系） | **DFlash**（块扩散）、DiffuSpec、SpecDiff、Domino、DSpark |
| 生成方式 | 逐 token 串行前向 | **一次前向并行去噪一个 block** |
| 代价 | 串行 → 延迟随 draft 长度线性增长 | 并行 → 单次前向出多个 draft |
| 训练注意力 | 因果自注意力 | **cross-attention + block-sparse mask**（对长上下文） |

**关键差异在训练**：扩散 drafter 用 **anchor sampling** 构造"紧凑的 draft queries"——在长序列上抽取若干锚点位置，每个锚点开一个长度为 `B` 的 block（其余 `B−1` 个位置是待去噪的 mask token）。于是：

```
query 长度  Q = N · B      （N = b · A，A 为每样本 anchor 预算，b 为 micro-batch）
context 长度 S              （由训练样本决定，远大于 Q）
```

这就是本篇的立足点：**Q 与 S 被解耦了**。

### 1.2 场景二：Q ≪ S 不是假设，而是有实验支撑的"工作区间"

论文做了一个容易被忽略但极重要的前置验证：**如果扩大 S 就必须同步扩大 Q 才能维持接受长度，那么"Q 与 S 解耦"的系统收益就不存在**。其控制实验（SFT）结论是：

- **固定 query 预算、增大 context：acceptance length 保持稳定**；
- **增大 query 预算：质量收益递减**。

两者合起来 ⇒ **Q ≪ S 是可用的训练区间**。这一步把"系统优化"建立在"模型质量不受损"的前提上，而不是先做系统再补质量。

### 1.3 场景三：现有 CP 方法的通信量都随 S 增长

| 方法 | 通信量（论文 Table 1） | 负载均衡手段 | 对 diffusion drafter 的问题 |
| --- | --- | --- | --- |
| **Ulysses** | `(P−1)/P · 4H(S+2Q)` | head 切分 | 通信含 **S**；且 CP 度受 head 数限制 |
| **Ring Attention** | `2(3P−2)/P · (S+Q)H` | — | 通信含 **S**，且要轮转 KV |
| **RingX** | `(P−1)/P · 2H(2S+3Q)` | **无** | 通信含 **S**；无均衡 |
| **LV-XAttn** | `2(3P−2)/P · QH` | **无** | 通信已与 S 无关，但**query 侧状态要串行跳转**，且**不解决负载均衡** |
| **DCP**（Dynamic CP） | — | 超图划分 | 均衡准但**规划开销大** |
| **Split-KV（本篇）** | `(P−1)/P · 4QH` | **cost-aware LPT** | 通信与 S 无关 **且**均衡便宜 |

> 一句话：**"通信与 S 无关"这件事 LV-XAttn 已经做到过；Split-KV 的增量在于"同时把 anchor 采样造成的非线性负载均衡做便宜"。**

### 1.4 场景四：anchor 采样把负载从"规则三角形"变成"样本相关的非线性"

因果自注意力的每位置代价是**规则的线性剖面**，所以 Zigzag 可以用"镜像位置配对"来均衡。但 anchor 采样后：

- 每个 anchor 只访问 `[s_i, a_i)` 这段窗口 + 自己 block 内的 `B` 个 token；
- 不同样本的 anchor 位置不同 ⇒ **context 访问剖面是样本相关、非线性的**；
- 于是"按位置配对"的 Zigzag 失效，而 DCP 那类超图划分虽准但**规划太慢**（在训练 step 的时间尺度上不可接受）。

### 1.5 问题图谱（汇总）

```mermaid
flowchart TB
    subgraph BG["背景：推测解码的 drafter 演进"]
        A1["自回归 drafter（EAGLE / MTP）<br/>串行前向，延迟随 draft 长度增长"]
        A2["扩散 drafter（DFlash 等）<br/>一次前向并行去噪一个 block"]
    end
    subgraph TR["训练侧的结构性特征"]
        B1["anchor sampling<br/>构造紧凑 draft queries"]
        B2["cross-attention + block-sparse mask<br/>对很长的 context"]
        B3["Q ≪ S：query 短、context 长<br/>（acceptance 稳定 + query 收益递减 已实证）"]
    end
    subgraph CP["现有 CP 的硬伤"]
        C1["Ulysses / Ring / RingX：<br/>通信量 ∝ S"]
        C2["LV-XAttn：通信 ∝ Q，但 query 串行跳转<br/>且不做负载均衡"]
        C3["Zigzag：假设规则三角剖面<br/>对 anchor 采样失效"]
        C4["DCP：均衡准但规划开销大"]
    end
    A2 --> B1 --> B2 --> B3
    B3 --> SK["Split-KV:<br/>KV 本地 + 只传 query + cost-aware LPT"]
    C1 --> SK
    C2 --> SK
    C3 --> SK
    C4 --> SK
```

---

## 2. 技术介绍

### 2.1 一句话定义与核心洞察

**Split-KV 是一种精确的上下文并行方法：它把 query 行与 KV 源行都按行切分到 P 个 rank，但只**复制投影后的 query**，KV 分片始终留在本地；每层注意力的通信因此只涉及 query 大小的张量（前向）与其梯度（反向），与上下文长度 S 无关。**

核心洞察两句：

1. **不对称可以被"通信对象"利用**：既然 `Q ≪ S`，那就让**贵的那一侧（KV）不动**，只搬便宜的那一侧（query）；
2. **"不动 KV"仍能精确**：因为各 rank 的局部 key 集合是全局 key 的**不相交划分**，注意力输出可以通过 **log-sum-exp 合并**精确重建——不需要任何近似。

### 2.2 精确性证明（式 3–5）

记 `X ∈ R^{Q×H}` 为 query 源行、`U ∈ R^{(S+Q)×H}` 为 KV 源行，按行切分为 `X = ⊔X_p`、`U = ⊔U_p`。

对单个 query 与单个 head，rank `p` 上的局部 log-sum-exp 与局部输出：

```
ℓ_p = log Σ_j exp(z_p,j)                    z_p = q·k_pᵀ/√d + M_p   （M_p 为 block-sparse mask）
o_p = Σ_j exp(z_p,j − ℓ_p) · v_p,j
```

由于局部 key 集合互不相交，全局结果可**精确**合并：

```
ℓ = log Σ_p exp(ℓ_p)
o = Σ_p exp(ℓ_p − ℓ) · o_p  =  Σ_p ō_p        其中 ō_p = exp(ℓ_p − ℓ)·o_p
```

再由 **OProj 的线性性**把投影与求和交换顺序：

```
Y_p = [ Σ_p OProj(ō_p) ]_p = [ OProj( Σ_p ō_p ) ]_p
```

最后这个"求和 + 取本 rank 的 query 行"正好由一次 **sum reduce-scatter** 完成。

> **结论（论文原话的意思）**：**不移动任何 KV 行**即可重建单机注意力；前向只通信 `q` 与投影输出，反向只通信它们的梯度。

### 2.3 算法（Algorithm 1 摘要）

```text
前向（rank p）：
  q_p ← QProj(X_p)
  launch q ← AllGather(q_p)                 # 只 gather query
  k_p, v_p ← KeyValueProj(U_p)              # 与 AG 重叠（KV 永不出 rank）
  wait q
  (o_p, ℓ_p) ← Attn(q, k_p, v_p, M_p)       # 局部注意力（含 block-sparse mask）
  (ℓ, ō_p) ← Merge_AR(o_p, ℓ_p)             # all-reduce 合并 LSE
  ȳ_p ← OProj(ō_p)
  Y_p ← ReduceScatter_sum(ȳ_p)

反向（rank p）：
  g ← AllGather(dY_p)
  dō_p ← OProjBwd(g)
  (do_p, dℓ_p) ← MergeBwd_AR(dō_p)
  (dq^(p), dk_p, dv_p) ← AttnBwd_p
  launch dq_p ← ReduceScatter_sum(dq^(p))
  dU_p ← KeyValueProjBwd(dk_p, dv_p)        # 与 RS 重叠
  wait dq_p
  dX_p ← QProjBwd(dq_p)
```

**四个工程要点**：①KV 投影与 query 的 all-gather **重叠**；②KV 反向投影与 query 梯度的 reduce-scatter **重叠**；③通信量 `(P−1)/P·4QH`，**不含 S**；④内存 `(2(S+Q)+2PQ)·H/P`——注意 `2PQ` 项说明 **query 副本随 P 线性增长**，这是"复制 query"的代价。

### 2.4 与现有 CP 的通信/内存对比（Table 1 重排）

| 方案 | 通信量 | 峰值内存 | 负载均衡 |
| --- | --- | --- | --- |
| 无 CP（P=1） | — | `(2(S+Q)+2Q)·H` | N/A |
| Ulysses | `(P−1)/P·4H(S+2Q)` | `(4(S+Q)+2Q)·H/P` | head 切分 |
| Ring Attention | `2(3P−2)/P·(S+Q)H` | `(4(S+Q)+2Q)·H/P` | Zigzag |
| RingX | `(P−1)/P·2H(2S+3Q)` | `(4(S+Q)+2Q)·H/P` | 无 |
| LV-XAttn | `2(3P−2)/P·QH` | `(2(S+Q)+8Q)·H/P` | 无 |
| **Split-KV** | **`(P−1)/P·4QH`** | `(2(S+Q)+2PQ)·H/P` | **cost-aware LPT** |

> **读法**：在 `Q ≪ S` 时，Ulysses 的通信被 `S` 主导；Split-KV 只留 `Q`。但 Split-KV **不是全面更优**——它的内存里 `2PQ` 会随 CP 度增长，因为每个 rank 都要持有完整的 query 副本。

```mermaid
xychart-beta
    title "通信量随上下文长度 S 的增长（Q 固定，示意；按 Table 1 公式归一化）"
    x-axis "上下文长度 S" ["32K", "64K", "128K", "256K", "512K", "1M"]
    y-axis "相对通信量" 0 --> 34
    line [1, 2, 4, 8, 16, 32]
    line [1, 1, 1, 1, 1, 1]
```

> 上图为**按公式绘制的示意曲线**（第一条≈Ulysses 的 `S+2Q` 项，第二条≈Split-KV 的 `Q` 项），用于表达"是否随 S 增长"这一结构性差异，非实验测量值。

### 2.5 负载均衡：cost-aware LPT

Split-KV 的另一个副产品是：**因为每个 rank 都拿到了全局的 query**，所以它可以**在不通信的情况下估算每个 KV chunk 的真实注意力代价**（每个 anchor 的窗口与 block-sparse mask 决定它对各 chunk 的访问量）。

于是均衡问题退化成一个**代价已知的调度问题**，用 **LPT（longest-processing-time-first）**：

1. 估算每个 KV chunk 对全部 query 的注意力代价（由 mask + anchor 位置决定，是样本相关、非线性的）；
2. 按代价降序，把 chunk 依次分配给当前累计负载最小的 rank；
3. 结果：**不平衡 < 1%**，且规划只需毫秒级——比 DCP 的超图划分**快三个数量级**。

> **这是本方法最"巧"的地方**：它没有改进 CP 原语，而是**用"复制 query"换来的全局视图**把负载均衡从"启发式规则"降级为"已知代价的贪心"。

### 2.6 类图（UML）

```mermaid
classDiagram
    class SplitKVAttention {
        +int P
        +int Q
        +int S
        +forward(X, U, mask) Tensor
        +backward(dY) Tuple
        -local_lse(o_p, l_p) Tuple
        -merge_forward(l_p) Tensor
    }
    class RankShard {
        +Tensor X_p
        +Tensor U_p
        +Tensor k_p
        +Tensor v_p
        +Tensor mask_p
    }
    class LSE merger {
        +all_reduce_lse() Tensor
        +rescale_output() Tensor
    }
    class LPTPlanner {
        +estimate_cost(chunk) float
        +assign(chunks, ranks) Map
    }
    class CommOps {
        +all_gather_q()
        +reduce_scatter_y()
    }
    SplitKVAttention *-- RankShard
    SplitKVAttention *-- LSE merger
    SplitKVAttention *-- CommOps
    SplitKVAttention ..> LPTPlanner : 每 step 规划一次
```

### 2.7 前向/反向时序（UML）

```mermaid
sequenceDiagram
    autonumber
    participant R as rank p（本地）
    participant A as All ranks（集合通信）
    R->>R: q_p = QProj(X_p)
    R->>A: AllGather(q_p)  ← 只有 query
    R->>R: k_p, v_p = KVProj(U_p)（与 AG 重叠，KV 不出 rank）
    R->>R: Attn(q, k_p, v_p, M_p) → (o_p, ℓ_p)
    R->>A: AllReduce 合并 ℓ（log-sum-exp）
    R->>R: ō_p = exp(ℓ_p − ℓ)·o_p ；ȳ_p = OProj(ō_p)
    R->>A: ReduceScatter_sum(ȳ_p) → Y_p
    Note over R,A: 反向对称：AG(dY) → OProjBwd → MergeBwd_AR → AttnBwd → RS(dq)
```

### 2.8 实验设置与结果

**平台**：最多 **8 节点 × 8 加速器**；节点内 **600 GB/s** 双向，跨节点 **400 Gb/s RDMA**。
**工作负载**：**DFlash** drafter，目标模型为 **Qwen3.5-35B-A3B**（drafter 8 层、d_model 2048、32 q head / 4 kv head、head dim 128）与 **Qwen3.5-27B**（5 层、5120、32/8/128）。
**评测口径**：离线训练设置——直接把目标模型隐状态喂给 drafter，**只测 drafter 训练 step 时间**（不含目标模型特征提取）；固定长度样本、prompt:response = **1:3**；diffusion block size **B=16**，用 anchor 预算 `A` 控制 query 长度。

| 实验 | 配置 | 结果 |
| --- | --- | --- |
| **弱扩展** | `b=4`，每样本 context **256K**、query **8K** ⇒ 打包后 **S=1M、Q=32K**；CP 度 8→**64** | CP=64 时保留 **85–91%** 弱扩展效率 |
| **主对比** | 同上，对比 Ulysses / Ring / RingX / LV-XAttn / DCP | 相对**最快 CP baseline 最高 3.67×** |
| **负载均衡** | cost-aware LPT vs Zigzag / DCP | **不平衡 < 1%**；规划**快 3 个数量级** |
| **Q/S 比值消融** | 改变 query 预算与 context 长度 | 支撑 Q≪S 的可行性（配合附录 A 的 acceptance 实验） |

### 2.9 代码与开源性核实

论文声明代码在 `github.com/zxgx/verl`——即**在 verl 之上做了 Split-KV 的训练侧改造**（而非独立框架）。⚠️ 该仓库的 star/维护状态与是否包含可复现脚本，**需以实际仓库为准**（本报告在"附录 C"标注核实状态）。

### 2.10 局限（论文口径 + 可推断）

1. **只针对 diffusion drafter 的注意力模式**（cross-attention + block-sparse mask + anchor 采样）；对因果自回归训练的收益不直接成立。
2. **内存不占优**：`2PQ` 项使峰值内存随 CP 度增长——"复制 query"是拿内存换通信。
3. **依赖 Q≪S**：一旦业务要求 `Q` 与 `S` 同阶（例如整段双向编码），通信优势消失。
4. **均衡依赖代价模型**：LPT 的"真实注意力代价"来自 mask + anchor 的解析估计，若实际 kernel 代价与估计偏离，<1% 不平衡未必保持。
5. **实验只在单一机型拓扑**（8 节点 × 8 卡、600 GB/s + 400 Gb/s）；跨超节点/NVLink 域的表现未知。
6. **仅 DFlash 架构**验证（论文称 Domino / DSpark 沿用同一注意力模式，但**未做实验**）。

---

## 3. 技术影响

### 3.1 影响力的坐标系（**本文发表仅 1 天，尚无影响证据**）

| 维度 | 状态 |
| --- | --- |
| 引用数 | **尚无可统计引用**（v1 于 2026-11-04 上传，本报告 2026-11-11 撰写） |
| 同行评审 | 无会议/期刊信息（预印本） |
| 代码 | 论文声明有（`github.com/zxgx/verl`），未见生态集成 |
| 产业落地 | **无生产模型/框架声明使用** |

> 按系列约定：**这一节不做"影响已发生"的陈述**，只做**谱系定位**与**变种预测**，并把"尚无证据"明确写出。

### 3.2 影响一：把"训练形态"作为 CP 设计的第一性输入

现有 CP 方法（Ulysses / Ring / Zigzag）诞生于**因果自注意力的长序列训练**，其设计假设是"query 与 key 同阶、代价剖面规则"。Split-KV 的贡献是**换了一个假设**：

> 当 `Q ≪ S` 时，CP 的正确优化对象不是"如何轮转 KV"，而是"**如何让 KV 不动**"。

这条思路可迁移到所有"query 少、context 多"的训练场景——**长上下文 SFT（少量监督 query、超长文档 context）、RAG 蒸馏、多模态 cross-attention（少量 text query attend 大量视觉 token）**。**推测**：这些场景会出现"Split-KV 式"的变体。

### 3.3 影响二：负载均衡从"位置规则"降级为"已知代价的贪心"

Zigzag 用位置配对，DCP 用超图划分，本质都是**在没有全局代价视图时逼近最优**。Split-KV 因为复制了 query 而**天然拥有全局视图**，于是：

- 均衡精度：`<1%`（接近最优）；
- 规划开销：**比 DCP 快三个数量级**（毫秒级，可放进训练 step）。

**这可能比通信优化本身更有迁移价值**：任何"复制 query 便宜、搬运 KV 昂贵"的并行方案，都能顺带获得一个廉价的全局负载视图。

### 3.4 变种技术（已出现 / 相邻工作）

| 工作 | 与本篇的关系 |
| --- | --- |
| **LV-XAttn** | 同样做到"通信与 S 无关"，但 query 侧状态串行跳转、**不做均衡**——Split-KV 的直接对照 |
| **DCP（Dynamic CP）** | 用超图划分做均衡，准确但**规划慢**——被 LPT 在"精度/开销"两个维度同时对标 |
| **RingX / Zigzag** | 面向因果或双向 cross-attention，**按位置**均衡，对 anchor 采样失效 |
| **DFlash** | 本篇采用的具体 drafter 架构；**Domino / DSpark** 沿用同一注意力模式（论文称适用但未实验） |
| **EAGLE / MTP** | 自回归 drafter，不走 block-sparse cross-attention，**不适用**本篇 |
| **verl** | 训练框架；本篇在其上改造（`github.com/zxgx/verl`） |

```mermaid
flowchart TB
    CP["上下文并行 (CP) 方法族"]
    CP --> G1["① 通信∝S<br/>Ulysses（head 切分，受 head 数限制）<br/>Ring Attention（轮转 KV）<br/>RingX（双向 cross-attn，无均衡）"]
    CP --> G2["② 通信∝Q<br/>LV-XAttn（query 串行跳转，无均衡）<br/>Split-KV（query 复制 + LPT 均衡）"]
    CP --> G3["③ 均衡优先<br/>Zigzag（按位置镜像，假设规则剖面）<br/>DCP（超图划分，规划慢）"]
    G1 -.->|"通信随 S 增长"| BAD["Q≪S 时被 S 主导"]
    G3 -.->|"规则剖面假设失效 / 规划太慢"| BAD
    G2 --> GOOD["Q≪S 时的正确抽象：KV 不动，只搬 query"]
    style GOOD fill:#ffe9b0
```

### 3.5 变种技术（方向预测，**均为推测**）

| # | 方向 | 核心想法 | 支撑证据 | 受益场景 | 风险 |
| --- | --- | --- | --- | --- | --- |
| 1 | **Q≪S 场景的通用 CP 抽象** | 把"KV 不动、只搬 query"抽成通用原语，供 SFT / RAG / 多模态复用 | LV-XAttn 与 Split-KV 各自独立走到同一结论 | 长上下文训练 | 各场景的 mask 结构不同，通用化会牺牲特化收益 |
| 2 | **与 Ulysses 的混合** | 在 Q 较大时切回 head 并行，Q 小时用 Split-KV | 两者通信量分别主导于 Q 与 S | Q 动态变化的训练 | 切换阈值与 kernel 两套实现 |
| 3 | **降低 query 副本的内存代价** | `2PQ` 是主要内存项，可分级复制/压缩 | Table 1 的内存公式 | 大 CP 度、显存紧张 | 分级复制会牺牲"全局视图"的均衡优势 |
| 4 | **代价模型与真实 kernel 对齐** | 用实测 micro-benchmark 校准 LPT 的代价估计 | 均衡 <1% 依赖估计精度 | 异构 kernel / 新硬件 | 校准成本随硬件增加 |
| 5 | **与扩散 drafter 的推理侧联动** | 训练侧的 anchor 策略与推理侧接受长度联合优化 | 论文已证明 acceptance 对 context 不敏感 | 端到端投机解码加速 | 训练/推理目标不完全一致 |
| 6 | **跨超节点扩展** | 在 400 Gb/s RDMA 之外，利用 NVLink 域/UB-Mesh 做分层 Split-KV | 实验仅覆盖 8×8 单拓扑 | 千卡级训练 | 分层后"KV 不动"的假设在跨域时被打破 |

### 3.6 风险与不确定性

1. **新到无法评估**：1 周内的工作，无引用、无第三方复现、无集成。
2. **收益强依赖 Q/S 比值**：若实际训练的 anchor 预算偏高（Q 接近 S），通信优势迅速消失。
3. **内存代价**：`2PQ` 让 CP 度越大越吃显存，可能与"用 CP 省显存"的初衷相抵。
4. **只在 DFlash 上验证**：Domino/DSpark 的适用性为论文声明，**无实验**。
5. **代码可复现性未知**：`github.com/zxgx/verl` 是否包含完整训练脚本、是否跟进上游 verl，需实测。
6. **单一硬件拓扑**：8 节点 × 8 卡、固定带宽；结论能否外推到 NVL72/UB-Mesh 未知。

### 3.7 对研发团队的启示

> 结合本仓库上下文（Ascend/NPU、TorchTitan、Qwen 实验、投机解码方向）。

| 优先级 | 建议 | 理由 |
| --- | --- | --- |
| **P0** | 先确认**自家 drafter 训练的 Q/S 实际比值**（anchor 预算 vs 训练样本长度） | 这是判断 Split-KV 是否适用的唯一前提；Q 不≪S 时它的优势不存在 |
| **P0** | 复现其**通信量核算**（Table 1）到自有集群带宽下，算出理论收益上限 | 公式简单，可在不写代码前判断值不值得做 |
| **P1** | 评估"KV 不动 + 只搬 query"能否用于**长上下文 SFT / RAG 蒸馏** | 这是比 drafter 更广的场景，且同样满足 Q≪S |
| **P1** | 关注其 **LPT 规划**：即使不做 Split-KV，"复制 query 换全局负载视图"也可用于自有 CP 的均衡 | 迁移成本低、收益确定 |
| **P2** | 跟踪代码仓库与后续版本（是否支持更多 drafter 架构、是否合并进 verl 上游） | 决定工程可用性 |
| **P2** | 在 NPU 上验证：query all-gather 与 reduce-scatter 的实际带宽/延迟是否满足"通信与 S 无关"的假设 | 该方法的收益完全来自通信量，硬件差异会直接影响结论 |

---

## 附录 A. 参考资料

| # | 资料 | 链接 |
| --- | --- | --- |
| 1 | 论文（arXiv:2611.05926v1） | https://arxiv.org/abs/2611.05926 ｜ https://arxiv.org/html/2611.05926v1 |
| 2 | 代码（论文声明，verl 改造） | https://github.com/zxgx/verl |
| 3 | Ulysses（DeepSpeed 序列并行） | https://arxiv.org/abs/2309.14509 |
| 4 | Ring Attention | https://arxiv.org/abs/2310.01889 |
| 5 | Zigzag Ring Attention | https://arxiv.org/abs/2404.07927 |
| 6 | EAGLE（自回归 drafter 代表） | https://arxiv.org/abs/2406.16858 |
| 7 | DeepSeek-V3（MTP） | https://arxiv.org/abs/2412.19437 |
| 8 | verl（RL 训练框架） | https://github.com/volcengine/verl |

> 说明：DFlash / DiffuSpec / SpecDiff / Domino / DSpark / LV-XAttn / DCP 的准确编号**未在本轮核实**（论文引用表可见，但本报告未逐一打开验证），故不在此处给出可能错误的 arXiv 号——按 skill 规则，宁缺勿错。

## 附录 B. 术语表

| 术语 | 英文 / 缩写 | 含义 |
| --- | --- | --- |
| 扩散草稿模型 | diffusion drafter | 一次前向并行去噪一个 block 的投机解码 drafter |
| 锚点采样 | anchor sampling | 在长序列上抽取锚点位置、每个锚点开一个 block 构造 draft query |
| 上下文并行 | CP, context parallelism | 把序列维切分到多设备 |
| query 长度 / 上下文长度 | Q / S | 前者由 anchor 预算决定，后者由训练样本决定；本篇的立足点是 Q ≪ S |
| 对数-求和-指数合并 | LSE merge | 用局部 `(o_p, ℓ_p)` 精确重建全局注意力输出 |
| 最长处理时间优先 | LPT | 按代价降序贪心分配到当前最空 rank 的调度策略 |
| 块稀疏掩码 | block-sparse mask | drafter 对长上下文做 cross-attention 时的稀疏结构 |

## 附录 C. 事实、推测与资料核查

### C.1 事实与推测的分界

| 类别 | 内容 |
| --- | --- |
| **已证实事实（一手）** | 题目/作者/机构/共同一作与实习脚注、v1 日期（2026-11-04）、代码链接；Q≪S 的两条实证结论；Table 1 的全部通信/内存公式；式 3–5 的精确性推导与 Algorithm 1 的通信序列；实验平台（8×8、600 GB/s、400 Gb/s）、模型（Qwen3.5-35B-A3B / 27B 的 DFlash drafter 配置）、B=16、1:3、离线评测口径；弱扩展配置（S=1M、Q=32K、P=8→64）与头条数字（85–91%、3.67×、<1%、快 3 个数量级） |
| **分析推测（文中已标注）** | §3.2/§3.3 的"影响"判断；§3.5 的 6 个演进方向；"可迁移到长上下文 SFT/RAG/多模态"的推断；§3.7 的建议优先级 |
| **未核实 / 未找到** | 代码仓库的 star/维护状态与内容完整性；Domino/DSpark 的适用性（论文声明、无实验）；跨超节点/超大规模表现；DFlash 等被引工作的准确 arXiv 编号（故附录 A 未列）；**引用数为 0 属"尚无可统计引用"，非"引用很少"** |

### C.2 与既有系列的呼应

- 本篇的**"KV 不动、只搬 query"**与前序 [Triton-distributed](Seed-Triton-distributed-技术洞察.md) 的**"device-initiated 通信 + 算子融合"**是同一目标的两条路：TD 改**通信的执行方式**（kernel 内单边通信），Split-KV 改**通信的对象与量级**（不算 S）。两者可叠加。
- 本篇与 [VWN](Seed-VWN-技术洞察.md) 的 vllm-ascend **VWN-Eagle3** 草稿模型同处"投机解码"链：一个是**推理侧草稿头结构**，一个是**训练侧草稿模型并行**。

### C.3 调研支撑文件（工作区内）

| 路径 | 内容 |
| --- | --- |
| `ByteDanceSeed/SplitKV-Context-Parallelism/research/SplitKV-机制精读-调研笔记.md` | 逐节精读笔记（含 Table 1、Algorithm 1、实验配置与数字核实） |
| `ByteDanceSeed/SplitKV-Context-Parallelism/assets/` | mermaid 图表产物与 `预览.html` |
