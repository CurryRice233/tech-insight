# Tsinghua AdaFloor（MoE RL 后训练的长尾编排与 rank-time 复用）技术洞察

> **洞察对象**：*AdaFloor: Adaptive Floor Planning and Rank-Time Reuse for Long-Tail MoE RL Rollouts*
> **论文**：arXiv:2611.06984（**v1 2026-11-04 / v2 2026-11-06**，15 页含附录）
> **机构**：**清华大学 计算机科学与技术系**（Jia Wei、Ziyi Qiu、Yi Xu、Xuehai Qian*；通讯作者 Xuehai Qian，邮箱 `@tsinghua.edu.cn`）
> **代码**：未在 abs 页声明开源（见 §2.9）
> **文档版本**：2026-11-11
> **系列关系**：本报告是"Tsinghua 技术洞察"系列的第 1 篇；也是全仓库第 6 个技术点（ByteDance Seed 系列见 [其总览](../ByteDanceSeed/README.md)）。

> ⚠️ **版本与命名澄清（重要，引用时必须注意）**
> - **v1 的系统名是 `FlexFloor`**，v1 标题为 *"Resource-Efficient Reinforcement Learning Post-Training through Elastic Expert Parallelism"*；
> - **v2 改名为 `AdaFloor`**，标题为 *"AdaFloor: Adaptive Floor Planning and Rank-Time Reuse for Long-Tail MoE RL Rollouts"*。
> - 同一个机制的**两个名字在文献里同时存在**；本报告以 **v2 为准**，统称 **AdaFloor**，并在正文首次出现处标注 v1 名。
> - 另：v1 正文里模型/系统名混用（标题 FlexFloor、方法内部又称 floor），引用具体数字时请注明版本。

> **目录与流程约定**：仓库根目录只放技术洞察文档，每个技术洞察一个文件夹；调研笔记统一收在对应文件夹的 `research/` 下，图表资产收在 `assets/` 下；调研完成后自动清理原始抓取件。

---

## 0. 结论速览（TL;DR）

| 维度 | 结论 |
| --- | --- |
| **技术定位** | 面向 **MoE 模型 RL 后训练的 rollout 阶段**：解决"**局部已生成完的 rank 仍被 EP 集体通信与专家驻留绑住**"造成的算力空转，把这部分算力**回收再利用** |
| **核心洞察** | 长尾 rollmout 里，rank 的"完成"与"可释放"是两件事——**本地请求完成 ≠ 可以退出 EP 组**（未完成的请求仍需要它托管的专家）。论文把这段"已完成但仍被占用"的时间命名为 **dummy run**，并证明它占 **32.83% 的 rank-time** |
| **两个指标** | **rollout 吞吐 `Q = W/T`**（生成 token/秒）与 **rank-time 资源效率 `E = W/H`**（生成 token/rank-秒）；由 `E = Q/N̄` 可知，**降低平均占用卡数**会把收益放大 |
| **机制四件套** | ①**TailGuard**：历史长度预测 + 分位数上限，压长尾；②**floor-conditioned KV 准入**：判断更小的 EP 组还能否装下存活请求的 KV；③**quorum-aware 匹配（ILP）**：以"完成定额"而非"局部均衡"为目标排布 prompt；④**弹性 EP 运行时**：渐进 detach → 少卡继续生成 → 全组恢复 |
| **效果（论文自报，v2）** | 在 DeepScaleR 数学推理 rollout、3 个 policy seed 上，`Natural floor2 + TailGuard` 把 vanilla 的 **29393.9 rank-秒** dummy run 降到 **1131.7 rank-秒（−96.15%）**；其中"缩短 rollout"消除 **18693.6**、"协同退出"再转化 **9568.6**；吞吐 **+52.74%**、rank-time 效率 **+65.40%** |
| **旁路复用（sidecar）** | `Planned floor4`（不带 TailGuard）在副任务上每 epoch 服务 **3134 个 Qwen3-8B GSM8K 查询**、准确率 **99.46%**，主任务吞吐只降 **2–3%** |
| **工程难点** | 拓扑一变，decode graph 就失效 ⇒ 需要 **topology-aware 全解码重捕获**（capture bucket + 生命周期管理）；且 EP 组大小受"专家数可整除"约束（论文举华为 CANN 的 MoE dispatch 为例） |
| **关键判断** | 这不是"更快的 kernel"，而是**把"资源占用"本身当成一等优化对象**：它重新定义了指标（rank-time efficiency）、把调度写成带定额约束的优化问题、并把"释放/恢复"做成可回滚的运行时状态机。**对任何"同步 + 长尾 + 集体通信"的训练框架都成立**，不限于 RL，也不限于 MoE |

---

## 1. 技术背景：业界在什么场景下遇到什么问题

### 1.1 场景一：RL 后训练的瓶颈从"算不动"变成"等不齐"

RL 后训练（生成多个回答 → 打分 → 更新策略）里，**生成 rollout 是主要计算开销**。而 rollout 是**同步**的：一个 step 内所有 prompt 的所有回答都要生成完，才能进入打分与训练。于是：

- 回答长度分布是**重尾**的（同一 prompt 的不同采样、不同 prompt 之间都差异巨大）；
- 一个 step 的墙钟时间由**最慢的 rank** 决定；
- 其余 rank 早已把本地请求做完，却**不能走**。

这是一个和"算力不足"完全不同的问题：**算力是有的，只是被"等"住了**。

### 1.2 场景二：MoE 让"不能走"变得结构性——完成 ≠ 可释放

如果只是数据并行，"本地做完"就可以直接空闲甚至释放。但在 **专家并行（EP）** 下不行：

- 每个 rank **托管一部分专家**；
- 未完成的请求分布在其它的 rank 上，但它们的 token 仍可能被路由到**本 rank 托管的专家**；
- 因此本 rank 必须继续参与 **dispatch / 专家计算 / combine** 这三个集体步骤；
- 换句话说：**rank 被"专家所有权"绑在了集体里**，即使它自己的请求已经完成。

论文把这段"本地已完成、但仍被 EP 绑住"的区间命名为 **dummy run**——名字强调的是**占用**，而不是"所有 kernel 都在空转"（有些 kernel 仍在为别人的 token 服务）。

**量化**：在一个代表性的 **16 加速器、Qwen3-30B-A3B** rollout 中，dummy run 占 **32.83% 的 rank-time**。也就是说，**约三分之一的卡时**花在"本地没事做但不能走"。

### 1.3 场景三：既有的"减长尾"手段只解决了一半

| 手段 | 做法 | 局限 |
| --- | --- | --- |
| **tail-aware batching / 长度预测** | 把长度相近的 prompt 放一起、控制边长 | 只让**尾部更短**，不解决"完成后仍被绑住" |
| **worker-level reuse** | 利用 worker 之间的空隙跑副任务 | 作用在 **worker 之间**，不管 **EP 组内部**的耦合 |
| **异步/半异步 RL** | 放松同步约束 | 改变算法语义（on-policy → off-policy），影响收敛 |
| **直接宣告设备空闲** | 把 rank 标记为空闲 | **不可行**：专家还在被别人用，集体通信会挂 |

**残留缺口**：**如何在"保持 EP 正确性"的前提下，把已完成的 rank 真正释放出来并复用**。这需要同时解决三件事：①释放后**存活 rank 仍要覆盖全部专家**；②存活 rank 的 **KV 要装得下**；③**通信组与 decode graph 要能改拓扑并恢复**。

### 1.4 场景四：约束是硬的——EP 组大小不能任意取

一个容易忽略的工程事实：**EP 通信库对组大小有限制**。论文举的例子是**华为 CANN 的 MoE dispatch 算子要求"被路由的专家数可被托管路由专家的 rank 数整除"**；在没有专门共享专家 rank 的情况下，这等价于**EP 组大小必须整除专家数**。

于是"缩减到几卡"不是一个连续变量，而是一组**离散的可行 floor**（如 N → f₁ → f₂ → …）。这让问题从"调小并发"变成**"在可行的阶梯上选一条能最大化释放面积的路径"**。

### 1.5 问题图谱（汇总）

```mermaid
flowchart TB
    subgraph PAIN["RL 后训练的结构性低效"]
        A1["同步 rollout：墙钟由最慢 rank 决定"]
        A2["回答长度重尾：局部早就做完"]
        A3["但 MoE + EP 下不能走：<br/>未完成请求仍需要本 rank 托管的专家"]
    end
    subgraph DEF["论文定义"]
        B1["dummy run = 本地已完成但仍被 EP 绑住的区间"]
        B2["16 卡 Qwen3-30B-A3B 实测：<br/>占 32.83% rank-time"]
    end
    subgraph GAP["既有手段的缺口"]
        C1["tail-aware batching：只缩短尾部"]
        C2["worker-level reuse：只管 worker 之间"]
        C3["异步 RL：改变算法语义"]
        C4["直接标空闲：集体通信会挂"]
    end
    subgraph HARD["硬约束"]
        D1["存活 rank 必须覆盖全部专家"]
        D2["存活 rank 的 KV 必须装得下"]
        D3["EP 组大小须整除专家数（离散 floor）"]
        D4["拓扑一变，decode graph 失效"]
    end
    A1 --> A2 --> A3 --> B1 --> B2
    B2 --> GAP --> AF["AdaFloor：<br/>规划（floor/KV/定额）+ 弹性运行时（detach/restore）"]
    HARD --> AF
```

---

## 2. 技术介绍

### 2.1 一句话定义与核心洞察

**AdaFloor（v1 名 FlexFloor）是一个面向 MoE RL rollout 的"资源释放 + 复用"系统：它用长度预测与 KV 准入决定"能缩到几卡、按什么顺序缩"，用带完成定额约束的匹配决定"prompt 怎么摆"，再用弹性 EP 运行时把已完成的 rank 摘出去、并在需要时无损恢复全组。**

核心洞察两句：

1. **优化对象不是时间而是"占用"**：即使墙钟不变，只要**平均占用的卡数**下降，资源效率就提升（`E = Q/N̄`）；
2. **释放是"状态转换"而非"标记空闲"**：必须同时保证专家覆盖、KV 容量、集体通信顺序与 graph 有效性——任一不满足就不能释放。

### 2.2 两个指标：为什么必须同时看吞吐与效率

论文定义了清晰的记账口径（这是它能自证收益的前提）：

```
W  = 实际生成并保留的 response token 数（排除 prompt、padding、重算的重复工作）
T  = rollout 窗口时长
H  = Σ_s Σ_r ∫ a_{s,r}(t) dt      （a=1 表示 rank r 在该时刻被主任务占用）

Q = W / T          → 吞吐（token/s）
E = W / H          → rank-time 资源效率（token/rank-s）
E = Q / N̄          → N̄ = H/T 为平均占用卡数
```

**两条关键设计**：

1. **"占用"包含所有区间**：准备、prefill、decode、专家切换、graph 清理、native sleep，以及**后来重新加入全组恢复**所占用的时间，全部计入 `H`。论文特别强调：**首次 detach 的时间戳不是生命周期的终点**（如果同一 rank 之后又被回收）。
2. **`E = Q/N̄` 的乘性放大**：降低平均占用卡数会让效率收益**超出**吞吐收益——这正是"释放"比"加速"更值钱的原因。

### 2.3 规划：从"均衡负载"改为"推进完成定额"

#### 2.3.1 TailGuard：压长尾

- 对 prompt `i`，用**最大回答长度**（而非均值）作为尾部代理：`M_i = max_j L_{i,j}`；
- 用 EMA 预测下个 epoch：`M̂_i^(k+1) = α·M̂_i^(k) + (1−α)·M_i^(k)`（`0 ≤ α < 1`）；
- 按 `M̂` 排序切成目标大小的 step（长度相近的放一起）；
- **TailGuard** 再用"单侧历史比值" `r_i⁺ = max(1, M_i/(M̂_i+ε))` 的 `q` 分位数 `ρ_q`，给**预测为短**的 step 设上限：

```
C_t = min( L_max, max( C_min, δ_C · ⌈ ρ_q · S_t / δ_C ⌉ ) )      S_t = max_{i∈B_t} M̂_i
```

即：**只压"预测短但实际长"的意外**，天然长的 step 保留全局上限。

#### 2.3.2 floor-conditioned KV 准入：能缩到几卡

缩卡后，KV 要挤到更少的 rank 上。论文用一个**"同时未完成回答的活跃 token 峰值"**做代理：

```
A_e = max_τ  τ · |{ ℓ ∈ L_e : ℓ ≥ τ }|          （对候选 pair e 的历史长度多重集）
```

再用安全系数 `μ ≥ 1` 放大、按 cap 裁剪得 `A_{μ,e}`，与"floor `f` + 驻留策略 `m` 下的有效预算"比较：

```
E_{t,f} = { e | A_{μ,e} ≤ C^{eff}_{f,m} }        （不满足的 pair 直接不进入匹配）
```

> **为什么不用"总 HBM ÷ 每 KV 字节"**：因为缩卡后**存活的专家副本、通信工作区**都要占内存，有效预算必须**实测校准**，而不是理论摊销。

#### 2.3.3 quorum-aware 匹配：目标函数是"释放面积"

这是全篇最反直觉的一点：**"让各 rank 完成时间接近"并不等于"让释放更早发生"**。

论文的对照例子：四个 rank、每 prompt 两个回答、KV 上限 144 token——
- 按"长度接近"配对（50 与 52），在 token 位置 39 时四条回答都还活着，峰值 **156 > 144**，**不可行**；
- 按"峰值安全"配对（0 与 3，尾部差更大但峰值仅 78），**可行**；
- 即使都可行，"局部完成最早"的匹配在 22 就完成第一个 rank，但**到达两卡定额要到 60**；而"面向释放"的匹配第一个 rank 更晚（50），但**定额在 52 就达成**——后者释放面积更大（82 vs 66 rank-time 单位）。

形式化：对可行 floor 阶梯 `N = f₀ > f₁ > … > f_S`，到达第 `s` 级需要 **`N − f_s` 个 rank 完成**（**完成定额 quorum**），释放得分为

```
R̂_{f_S}(τ) = Σ_{s=1..S} (f_{s-1} − f_s) · (T_t − τ_s)
```

匹配用 0-1 变量 `x_e` 加两类约束：

```
Σ_{e∋i} x_e = 1                     （每个 prompt 恰好配一次）
Σ_{e: M_e ≤ τ_s} x_e ≥ N − f_s       （每一级都要凑够完成定额）
```

然后**按预测释放面积降序**尝试 shrink 日程，选**第一个存在 KV-safe 匹配**的方案；同一日程内再用加权代价（尾部差、完成早、峰低）挑具体配对。

**两个细节**：①floor 不是越小越好——**更小的 floor 会挤紧 KV，可能把配对推到更晚**，所以要比较**总释放面积**，相等时选**更大的 floor**（少一次转换）；②**预测完成的 rank 不能"提前退出"**，实际退出由**观测到的完成**与合法集体决定。

### 2.4 运行时：渐进 detach、全组恢复、graph 重捕获

```mermaid
stateDiagram-v2
    [*] --> FullWorld: 安装放置/上限/存活计划
    FullWorld --> FullWorld: 生成中（所有 rank 参与 EP）
    FullWorld --> Detaching: 观测到完成数达到某级定额<br/>且存活者满足专家覆盖 + KV 准入
    Detaching --> ReducedWorld: 组创建/切换按序完成
    ReducedWorld --> ReducedWorld: 少卡继续生成（存活者托管全部专家）
    ReducedWorld --> Detaching: 下一级定额达成
    ReducedWorld --> Sidecar: 已释放 rank 满足<br/>算力/显存/时间三重准入
    Sidecar --> Restore: 副任务停止并确认资源释放
    ReducedWorld --> Restore: rollout 结束，需要全组做打分/训练
    Detaching --> FullWorld: 预测失效 → 延迟或跳过收缩（不丢弃未完成请求）
    Restore --> FullWorld: 全组恢复（含新策略权重）
    note right of Detaching: 退出者从活跃专家组摘出但保持存活，等待恢复
    note right of ReducedWorld: 每级拓扑变化都会使 decode graph 失效 → 需要重捕获
```

**三个必须一起成立的机制**：

| 机制 | 作用 | 关键约束 |
| --- | --- | --- |
| **无损专家可用性** | 缩卡后每个逻辑专家仍可被访问（存活者用**常驻副本**，平均托管数从 `X/f` 上升） | KV 预算要算上**所有常驻专家权重**，而不是只算主副本 |
| **Natural vs Planned 驻留** | Natural 按需构造存活资源（偏向**回收**）；Planned 预置资源（偏向**吞吐**，但多占 KV） | 两种模式对应**不同的容量剖面**与**不同的可行 floor 集** |
| **拓扑感知 graph 重捕获** | 每个"批次桶 × 拓扑世代"各自 capture；拓扑变化后重新捕获 | 合法性取决于**存活者身份、通信子、专家映射、当前权重、KV 地址**，不只是 floor 与 batch size |

> **graph 这一节是整个系统最"脏"的部分，也最有工程价值**：弹性拓扑和 CUDA graph 天然冲突（graph 把地址与通信子固化）。论文的做法是把 **prefill / 重算 / floor 决策 / 组创建 / 分配**都留在 graph 之外，只把 **decode 数据面**capture，并在拓扑切换时**先使旧 graph 失效、再为新世界重捕获**。

### 2.5 类图（UML）

```mermaid
classDiagram
    class Planner {
        +List floors
        +predictLengths(history) Tensor
        +tailGuardCap(step) int
        +kvAdmission(pair, floor) bool
        +matchQuorum(step, floor) Matching
        +selectFloor(releaseArea) int
    }
    class TailGuard {
        +float alpha
        +float rho_q
        +int C_min
        +int L_max
        +cap(step) int
    }
    class KVProfile {
        +int floor
        +str residency
        +int C_eff
        +admit(pair) bool
    }
    class ElasticRuntime {
        +detach(rank) void
        +restore() void
        +isTopologyLegal(quorum) bool
    }
    class GraphManager {
        +capture(bucket, topology) void
        +invalidate(topology) void
        +recapture() void
    }
    class SidecarAdmission {
        +checkCompute() bool
        +checkMemory() bool
        +checkTime() bool
    }
    Planner *-- TailGuard
    Planner *-- KVProfile
    Planner ..> ElasticRuntime : 下发存活计划
    ElasticRuntime *-- GraphManager
    ElasticRuntime *-- SidecarAdmission
```

### 2.6 前向时序（UML）

```mermaid
sequenceDiagram
    autonumber
    participant P as Planner（离线，每个 epoch）
    participant D as Driver
    participant R as Rank 组（EP）
    participant G as GraphManager

    P->>P: 历史长度 → 预测 → TailGuard cap
    P->>P: 逐 floor 做 KV 准入 + 定额匹配 + 选释放面积最大者
    P->>D: 安装 prompt 放置 / cap / 存活计划 / ladder
    D->>G: 按「批次桶 × 拓扑」准备 capture
    loop rollout 生成
        R->>R: 各 rank 生成，周期报告未完成请求
        R->>D: 观测完成数
        alt 达成某级定额 且 存活者覆盖全部专家 且 KV 准入
            D->>R: 按 ladder 缩减 EP 组（退出者 detach 但保持存活）
            D->>G: 使旧拓扑 graph 失效并为新拓扑重捕获
        else 预测失效
            D->>R: 延迟或跳过收缩（不丢弃未完成请求）
        end
    end
    D->>R: 全组恢复（Restore）→ 用新策略权重刷新专家副本
    Note over R: 恢复后进入打分与训练
```

### 2.7 实验与数字

**平台/负载**：vLLM **0.14.1**；16 加速器；**Qwen3-30B-A3B**；**DeepScaleR** 数学推理 rollout；**3 个 policy seed**（用 seed 的均值报告）；另有代码生成 workload 与 GSM8K sidecar。

| 项 | 数字 |
| --- | --- |
| dummy run 基线（`Vanilla`） | **29393.9 rank-秒** |
| `Natural floor2 + TailGuard` 后 | **1131.7 rank-秒（−96.15%）** |
| ├ 由"缩短 rollout"消除 | **18693.6 rank-秒** |
| └ 由"协同退出"转化 | **9568.6 rank-秒** |
| 吞吐 `Q` | **+52.74%** |
| rank-time 效率 `E` | **+65.40%** |
| 代码生成 workload | 吞吐 **+22.02%**；pass@1 **70/160 vs 71/160**（几乎无质量损失） |
| sidecar（`Planned floor4`，无 TailGuard） | 每 epoch 服务 **3134 个 Qwen3-8B GSM8K 查询**，准确率 **99.46%**，主任务吞吐仅 **−2~3%** |

```mermaid
xychart-beta
    title "dummy run 的 rank-秒分解（Vanilla 29393.9 → AdaFloor 1131.7）"
    x-axis ["缩短 rollout", "协同退出", "残留"] 
    y-axis "rank-秒" 0 --> 20000
    bar [18693.6, 9568.6, 1131.7]
```

> 读法：**18693.6 + 9568.6 + 1131.7 ≈ 29393.9**，正好还原基线——这说明收益来自两个**可分离**的机制（尾部缩短 + 拓扑收缩），而不是一个笼统的"优化"。

### 2.8 与既有工作的差异

| 对照 | 差异 |
| --- | --- |
| **verl**（基线框架） | AdaFloor 在 verl 之上加了规划器与弹性运行时；基线只有"同步全组 rollout" |
| **tail-aware batching / 长度预测** | 只缩短尾部；AdaFloor **额外**把"完成任务后的卡"释放掉 |
| **worker-level reuse** | 作用在 worker 之间；AdaFloor 作用在 **EP 组内部** |
| **DCP 等负载均衡** | 均衡关注"同时长"；AdaFloor 关注"**到达完成定额**的时间" |
| **异步 RL** | 改变算法语义；AdaFloor **保持同步语义**（恢复后统一打分/训练） |

### 2.9 代码与开源性

**未找到官方代码或权重声明**（abs 页与 v2 HTML 均未见 code/repo 链接；本轮未做 GitHub 组织级检索）。因此所有数字均为**论文自报**，无第三方复现。**这一点在复用其结论时必须计入风险。**

### 2.10 局限（论文口径 + 可推断）

1. **单模型单集群**：Qwen3-30B-A3B + 16 加速器；更大规模/更多节点的扩展性未验证。
2. **依赖长度预测的稳定性**：TailGuard 与定额规划都建立在"历史可预测"之上；分布漂移（如 RL 中策略快速变化）会削弱收益。
3. **只覆盖 3 个 seed 的数学与一个代码 workload**；GSM8K 只用于 sidecar。
4. **graph 重捕获的开销**：论文用 capture bucket 摊薄，但**拓扑频繁切换**时开销仍可能吃掉收益（论文未给"每次 recapture 的毫秒数"）。
5. **受 EP 组大小约束**：可用的 floor 是离散的（须整除专家数），**释放粒度被硬件/通信库限制**。
6. **无开源**：复现门槛高。
7. **"rank-time" 指标依赖自建记账**：`H` 的边界（哪些区间计入）由作者定义，跨系统比较时需对齐口径。

---

## 3. 技术影响

### 3.1 影响力的坐标系（**发表仅 1 周，尚无影响证据**）

| 维度 | 状态 |
| --- | --- |
| 引用数 | **尚无可统计引用**（v1 2026-11-04） |
| 同行评审 | 无会议/期刊信息（预印本）；⚠️ 排版告警显示"page layout violates the ICML style"，暗示曾按 ICML 模板准备，但**未见接收** |
| 开源 | **未找到**代码/权重 |
| 产业落地 | **无生产框架声明** |

> 因此本节只做**谱系定位**与**变种预测**。

### 3.2 影响一：把"资源占用"提为独立优化对象（而不只是"时间"）

过去 RL 训练系统的优化目标几乎都是**吞吐/步时**。AdaFloor 引入了一个更"财务"的视角：

> **在同步 + 长尾 + 集体通信的系统里，"卡-秒"比"墙钟"更贴近成本。**

这个视角的价值在于：**即使墙钟不变，减少平均占用卡数也能直接省资源**；而当多个任务共享集群时，被释放的卡可以立刻跑别的活（论文的 sidecar 就是这个思路的实例）。

**推测**：这一指标会被更多训练框架采纳，尤其是在"按卡时计费"的云上训练场景。

### 3.3 影响二：调度目标从"均衡"改为"定额"

"让每个 rank 完成时间接近"是一个**直觉上正确但目标错误**的启发式。AdaFloor 给出了反例（局部完成更早但定额达成更晚），并把目标改成**到达每一级完成定额的时间**。

这个改造是通用的：**任何"分阶段释放资源"的系统（弹性训练、渐进式 serving、分层推理）都应把目标写成"到达定额的时间"而不是"均衡负载"**。

### 3.4 变种技术（已出现 / 相邻）

| 工作 | 关系 |
| --- | --- |
| **verl** | 基线框架；AdaFloor 在其上实现 |
| **tail-aware batching / 长度预测类**（论文引用 Gao 2026、He 2026） | 只做尾部缩短，AdaFloor 与之**正交可叠加**（论文的 TailGuard 就是这类） |
| **worker-level reuse**（Hu 2026） | 作用域不同（worker 间 vs EP 组内），**正交** |
| **DCP（Dynamic Context Parallelism）** | 同样做"动态并行度"，但面向 attention 负载均衡；AdaFloor 面向 EP 组收缩 |
| **弹性训练（elastic training）** | 传统弹性是为**容错/抢占**，AdaFloor 是为**长尾释放**——同一套"改拓扑"能力，动机相反 |

### 3.5 变种技术（方向预测，**均为推测**）

| # | 方向 | 核心想法 | 支撑证据 | 受益场景 | 风险 |
| --- | --- | --- | --- | --- | --- |
| 1 | **从 RL rollout 推广到"任何同步长尾"** | 预训练数据并行、批量推理、评测任务都有同样的"等最慢" | dummy run 的定义与 EP 无关的部分可复用 | 批量推理、评测集群 | 非 EP 场景没有"专家绑定"，释放逻辑需重写 |
| 2 | **把 rank-time 作为一等 SLO** | 调度器按"卡-秒"而非"步时"做决策 | `E = Q/N̄` 的乘性放大 | 云上按卡时计费 | 指标口径不统一，跨系统难比较 |
| 3 | **更细粒度的释放单元** | 从"整 rank"降到"专家组/张量片" | EP 组大小受整除约束，粒度粗 | 大规模 EP | 通信子重建代价随粒度细化上升 |
| 4 | **预测器升级** | 用在线学习/上下文特征替代 EMA | 论文只用 EMA + 分位数 | 策略快速漂移的 RL | 预测器本身的训练成本 |
| 5 | **与投机解码/草稿模型联动** | 用 drafter 缩短长尾回答本身 | AdaFloor 的"缩短 rollout"分支已证明占收益 64% | 推理加速 + 系统调度 | 两条线的收益可能重叠 |
| 6 | **graph 重捕获的编译期优化** | 把"拓扑世代"编进 graph，减少重捕获 | 论文已用 capture bucket 摊薄 | 频繁弹性切换 | 编译器支持度 |
| 7 | **sidecar 的市场化** | 把释放的卡做成"可抢占租约"跑低优先级任务 | 论文 floor4 sidecar 已实测（3134 查询/epoch、99.46%、−2~3%） | 混部集群 | 主任务尾延迟被 sidecar 干扰 |

### 3.6 风险与不确定性

1. **无开源、无第三方复现**：所有数字为自报。
2. **规模外推**：16 卡 → 数百卡的"定额达成"统计特性会变（大数定律让长尾更平滑，收益可能下降）。
3. **预测依赖**：策略更新越快，历史长度越不可靠。
4. **graph 重捕获的隐藏成本**：论文给了摊薄策略但没给单次开销。
5. **EP 组约束**：floor 离散，可能"想缩到 3 卡但只能缩到 4 卡"，收益受限。
6. **sidecar 的干扰**：副任务会占带宽/显存，主任务尾延迟的影响论文只给了吞吐口径（−2~3%），**未给 P99 延迟**。

### 3.7 对研发团队的启示

> 结合本仓库上下文（Ascend/NPU、TorchTitan、Qwen 实验、RL 后训练）。

| 优先级 | 建议 | 理由 |
| --- | --- | --- |
| **P0** | 先在自有 RL 训练里**测出 dummy run 占比**（本地完成 → 全局 step 结束的区间） | 这是判断有没有 30% 级浪费的唯一依据，一天就能测 |
| **P0** | 把 **rank-time（卡-秒）**加入训练监控指标 | 即使不做弹性，也能暴露"等最慢"的成本 |
| **P1** | 评估 **TailGuard 式 cap**（只压"预测短但实际长"的意外） | 实现成本极低、不改变算法语义，通常立刻有收益 |
| **P1** | 若用 Ascend：**先确认 EP 组大小的整除约束**（论文明确提到 CANN 的限制） | 决定可用的 floor 阶梯，直接影响方案可行性 |
| **P2** | 评估 **decode graph 在拓扑变化下的重捕获**可行性 | 这是整个方案最重的工程改造；若无 graph，可用 eager 但收益打折 |
| **P2** | 关注 sidecar 混部（释放的卡跑副任务） | 与"提升集群利用率"的目标一致；注意尾延迟 |
| **P2** | 跟进是否有开源/后续版本 | 当前无代码，复现成本高 |

---

## 附录 A. 参考资料

| # | 资料 | 链接 |
| --- | --- | --- |
| 1 | 论文 v2（arXiv:2611.06984v2） | https://arxiv.org/abs/2611.06984 ｜ https://arxiv.org/html/2611.06984v2 |
| 2 | 论文 v1（系统名 FlexFloor，标题不同） | https://arxiv.org/html/2611.06984v1 |
| 3 | verl（基线 RL 训练框架） | https://github.com/volcengine/verl |
| 4 | vLLM（实验用推理引擎，0.14.1） | https://github.com/vllm-project/vllm |
| 5 | Qwen3-30B-A3B（实验模型） | https://huggingface.co/Qwen/Qwen3-30B-A3B |
| 6 | DeepScaleR（数学推理 rollout 数据集） | https://huggingface.co/datasets/agentica-org/DeepScaleR-Preview-Dataset |

> 说明：论文引用的 tail-aware batching（Gao 2026、He 2026）、worker-level reuse（Hu 2026）、DCP 等工作的准确编号**本轮未逐一核实**，故不列出可能错误的 arXiv 号。

## 附录 B. 术语表

| 术语 | 英文 / 缩写 | 含义 |
| --- | --- | --- |
| 空转占用 | dummy run | 本地请求已完成、但因专家仍被他人需要而无法退出的区间 |
| rank-time 资源效率 | `E = W/H` | 每"卡-秒"产出的 response token 数 |
| 平均占用卡数 | `N̄ = H/T` | 用于把效率收益分解为吞吐 × 占用 |
| 完成定额 | quorum | 到达某一级缩容所需的"已完成 rank 数" |
| floor | — | 缩容后可用的 EP 组大小（离散、须整除专家数） |
| 驻留策略 | Natural / Planned | 按需构造 vs 预置存活资源（吞吐↑但 KV 更紧） |
| 释放面积 | release area | 预测可回收的 rank-time 总量，用于比较日程 |
| 拓扑感知重捕获 | topology-aware recapture | 拓扑变化后重新 capture decode graph |

## 附录 C. 事实、推测与资料核查

### C.1 事实与推测的分界

| 类别 | 内容 |
| --- | --- |
| **已证实事实（一手）** | 机构（清华 CS&T）、作者与通讯、v1/v2 日期与**标题/系统名变更**（FlexFloor→AdaFloor）、32.83% dummy 占比、两个指标定义与 `E=Q/N̄`、TailGuard 公式、KV 准入的活跃峰值公式、定额匹配 ILP（式 11/12）与释放面积（式 10）、弹性运行时（detach/restore/驻留策略/graph 重捕获）、全部实验数字（29393.9→1131.7、18693.6、9568.6、+52.74%、+65.40%、+22.02%、70/160 vs 71/160、3134 查询/99.46%/−2~3%）、平台（vLLM 0.14.1、16 卡、Qwen3-30B-A3B、DeepScaleR、3 seed）、CANN 整除约束这一细节 |
| **论文内部不一致 / 需注意** | ①**v1 与 v2 的系统名与标题都不同**（引用须注明版本）；②v1 正文存在"标题写 FlexFloor、方法内称 floor"的混用；③**无开源**，数字全为自报；④未给 graph 重捕获的单次开销与 sidecar 场景的 P99 延迟 |
| **分析推测（文中已标注）** | §3.2/§3.3 的影响判断、§3.5 的 7 个方向、§3.7 的建议优先级、"rank-time 会成为通用指标"的推断 |
| **未找到** | 官方代码/权重；会议接收；第三方复现；跨规模（>16 卡）验证；被引工作的准确 arXiv 编号 |

### C.2 与 ByteDance Seed 系列的对照（跨公司）

| | **AdaFloor（清华）** | **Triton-distributed（Seed）** |
| --- | --- | --- |
| 优化对象 | **资源占用**（卡-秒） | **通信与计算的融合** |
| 手段 | 改**并行拓扑**（EP 组收缩） | 改**通信执行方式**（kernel 内单边通信） |
| 共同点 | 都在"MoE + EP + 集体通信"这一硬约束下做文章 | 同左 |
| 可叠加性 | 两者正交：TD 让通信更便宜，AdaFloor 让占用更少（**推测**） | — |

### C.3 调研支撑文件（工作区内）

| 路径 | 内容 |
| --- | --- |
| `Tsinghua/research/AdaFloor-机制精读-调研笔记.md` | 逐节精读笔记（含 v1/v2 差异、公式、实验数字） |
| `Tsinghua/assets/` | mermaid 图表产物与 `预览.html` |
