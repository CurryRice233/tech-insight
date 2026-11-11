# AdaFloor（arXiv:2611.06984）机制精读 · 调研笔记

> 本体：`Tsinghua/Tsinghua-AdaFloor-技术洞察.md` 的支撑笔记
> 采集时间：2026-11-11　｜　来源：arXiv abs（v1/v2）、HTML v1 与 v2

## 0. 身份与版本【事实】
- 机构：**清华大学 计算机科学与技术系**（Dept. of Computer Science and Technology, Tsinghua University）；作者 Jia Wei、Ziyi Qiu、Yi Xu、Xuehai Qian\*（通讯）
- **v1 2026-11-04 / v2 2026-11-06**；15 页含附录；无会议信息；**未找到开源代码**
- ⚠️ **命名变更**：v1 标题 *"Resource-Efficient Reinforcement Learning Post-Training through Elastic Expert Parallelism"*、系统名 **FlexFloor**；v2 标题 *"AdaFloor: Adaptive Floor Planning and Rank-Time Reuse for Long-Tail MoE RL Rollouts"*、系统名 **AdaFloor**。本文以 v2 为准。
- HTML 里出现排版告警（"page layout violates the ICML style"），暗示曾按 ICML 模板准备，但**未见接收**。

## 1. 问题【事实】
- 同步 MoE RL rollout：回答长度重尾，墙钟由最慢 rank 决定。
- 更深一层：**EP 下"本地完成"≠"可释放"**——未完成请求仍可能需要本 rank 托管的专家，因此本 rank 必须继续参与 dispatch / 专家计算 / combine。
- 该区间命名为 **dummy run**；16 加速器 Qwen3-30B-A3B 实测占 **32.83% rank-time**。
- 既有手段的缺口：tail-aware batching 只缩尾；worker-level reuse 作用在 worker 之间；异步 RL 改变算法语义；直接标空闲会挂集体通信。

## 2. 指标【事实】
- `W` = 实际生成并保留的 response token（排除 prompt/padding/重复工作）
- `T` = rollout 窗口时长；`H = Σ_s Σ_r ∫ a_{s,r}(t) dt`
- `Q = W/T`（吞吐）；`E = W/H`（rank-time 效率）；**`E = Q/N̄`**，`N̄ = H/T`
- `H` 计入：准备、prefill、decode、专家切换、graph 清理、native sleep、以及**恢复全组**的占用；**首次 detach 的时间戳不是生命周期终点**。

## 3. 规划【事实】
- **TailGuard**：`M_i = max_j L_{i,j}`；EMA `M̂_i^(k+1) = α M̂_i^(k) + (1−α) M_i^(k)`；单侧比值 `r_i⁺ = max(1, M_i/(M̂_i+ε))` 的 q 分位 `ρ_q`；cap
  `C_t = min(L_max, max(C_min, δ_C·⌈ρ_q·S_t/δ_C⌉))`，`S_t = max_{i∈B_t} M̂_i`。
- **KV 准入**：活跃 token 峰值 `A_e = max_τ τ·|{ℓ ∈ L_e : ℓ ≥ τ}|`，乘安全系数 μ 得 `A_{μ,e}`；可行对 `E_{t,f} = {e | A_{μ,e} ≤ C^eff_{f,m}}`。
- **quorum-aware 匹配**：到达第 s 级需 `N − f_s` 个 rank 完成；释放得分 `R̂(τ) = Σ_s (f_{s−1}−f_s)(T_t − τ_s)`；ILP 约束 `Σ_{e∋i} x_e = 1` 与 `Σ_{e: M_e ≤ τ_s} x_e ≥ N − f_s`。
- 反直觉结论：**"局部完成更早"≠"释放更早"**；floor 更小会挤紧 KV，故按**总释放面积**选日程。
- 硬约束：EP 组大小须**整除被路由专家数**（论文举华为 CANN 的 MoE dispatch）；缩卡后仍需**无损专家可用性**（常驻副本；KV 预算要含全部常驻专家权重）。

## 4. 运行时【事实】
- Natural vs Planned 驻留策略；渐进 detach → 少卡继续生成 → 全组恢复（Restore）。
- 拓扑一变 **decode graph 失效** ⇒ **topology-aware 重捕获**：按"批次桶 × 拓扑世代"capture；合法性依赖存活者身份、通信子、专家映射、当前权重、KV 地址。
- prefill / 重算 / floor 决策 / 组创建 / 分配都在 graph 之外，只 capture decode 数据面。
- sidecar：已释放 rank 需通过「算力/显存/时间」三重准入。

## 5. 实验【事实】
- vLLM **0.14.1**；**16 加速器**；**Qwen3-30B-A3B**；**DeepScaleR** 数学推理；**3 个 policy seed**。
- `Natural floor2 + TailGuard`：dummy run **29393.9 → 1131.7 rank-秒（−96.15%）**；
  其中 rollout shortening **18693.6**、coordinated exits **9568.6**（三者相加≈基线，可还原）。
- 吞吐 **+52.74%**；rank-time 效率 **+65.40%**。
- 代码 workload：吞吐 **+22.02%**；pass@1 **70/160 vs 71/160**。
- sidecar（`Planned floor4`，无 TailGuard）：每 epoch **3134** 个 Qwen3-8B GSM8K 查询、准确率 **99.46%**、主任务吞吐 **−2~3%**。

## 6. 局限【事实/推断】
- 单模型单集群（16 卡）；更大规模未验证。
- 依赖长度预测稳定性（策略快速变化会削弱收益）。
- 仅 3 seed 的数学 + 一个代码 workload；GSM8K 仅用于 sidecar。
- graph 重捕获的单次开销**未给**；拓扑频繁切换可能吃掉收益。
- EP 组约束使 floor 离散，释放粒度受限。
- **无开源**，数字全为自报。
- sidecar 对主任务 **P99 延迟**的影响未给。

## 7. 未找到
- 官方代码/权重；会议接收；第三方复现；被引工作（Gao 2026 / He 2026 / Hu 2026 / DCP）的准确编号；graph recapture 的毫秒级开销。
