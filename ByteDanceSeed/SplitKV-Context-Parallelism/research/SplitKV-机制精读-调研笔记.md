# Split-KV（arXiv:2611.05926v1）机制精读 · 调研笔记

> 本体：`ByteDanceSeed/Seed-Split-KV-技术洞察.md` 的支撑笔记
> 采集时间：2026-11-11　｜　来源：arXiv abs / HTML v1、GitHub 链接（论文声明）

## 0. 身份【事实】
- 标题：*Split-KV: Efficient Context Parallelism for Training Diffusion Drafters*
- 作者：Geng Zhang\*¹、Fangzhao Zhang\*²、Cong Xie³、Tiantian Fan³、Yang You¹（\*共同一作）
- 单位：1 NUS · 2 Stanford · **3 ByteDance Seed**；脚注 **"Work done during internship at ByteDance Seed"**；通讯 Yang You（NUS）
- v1：**2026-11-04 04:16:46 UTC**（仅一版）；无会议信息
- 代码：https://github.com/zxgx/verl （论文摘要声明；**star/内容未核实**）

## 1. 问题设定【事实】
- diffusion drafter：一次前向并行去噪一个 block；与 EAGLE/MTP 的串行自回归不同。
- **anchor sampling**：在长序列上取 anchor 位置 `a_i`，每个 anchor 开一个长 `B` 的 block（其余 `B−1` 为待去噪 mask token）；
  query 长度 `Q = N·B`，`N = b·A`（A 为每样本 anchor 预算，b 为 micro-batch）。
- 注意力：**cross-attention + block-sparse mask**；每个 anchor 只看窗口 `[s_i, a_i)` 与自身 block 的 `B` 个 token。
- **Q ≪ S** 是本文的立足点，且有实证支撑（见 §3）。

## 2. 为什么现有 CP 不够【事实】
| 方法 | 通信量（Table 1） | 峰值内存 | 均衡 |
|---|---|---|---|
| 无 CP | — | `(2(S+Q)+2Q)H` | N/A |
| Ulysses | `(P−1)/P·4H(S+2Q)` | `(4(S+Q)+2Q)H/P` | head 切分 |
| Ring | `2(3P−2)/P·(S+Q)H` | `(4(S+Q)+2Q)H/P` | Zigzag |
| RingX | `(P−1)/P·2H(2S+3Q)` | `(4(S+Q)+2Q)H/P` | 无 |
| LV-XAttn | `2(3P−2)/P·QH` | `(2(S+Q)+8Q)H/P` | 无 |
| **Split-KV** | **`(P−1)/P·4QH`** | `(2(S+Q)+2PQ)H/P` | **cost-aware LPT** |

两条批评：①Ulysses/Ring/RingX 的通信都含 **S**；②LV-XAttn 虽只传 Q，但 query 侧状态串行跳转且**不做均衡**；③Zigzag 假设规则三角剖面，对 anchor 采样失效；④DCP 均衡准但规划慢。

## 3. Q≪S 的实证【事实（摘要/附录 A 口径）】
- 固定 query 预算、增大 context：**acceptance length 保持稳定**；
- 增大 query 预算：**质量收益递减**。
⇒ 存在"queries 远短于 context"的可用区间。

## 4. 设计【事实】
- 把 `X ∈ R^{Q×H}`（query 源行）与 `U ∈ R^{(S+Q)×H}`（KV 源行）按行切分到 P 个 rank；**只复制投影后的 query**，KV 分片留在本地。
- 局部 LSE：`ℓ_p = log Σ_j exp(z_{p,j})`，`o_p = Σ_j exp(z_{p,j}−ℓ_p)v_{p,j}`（`z_p = q k_pᵀ/√d + M_p`）。
- 精确合并：`ℓ = log Σ_p exp(ℓ_p)`；`o = Σ_p exp(ℓ_p−ℓ)o_p = Σ_p ō_p`。
- 线性性：`Y_p = [OProj(Σ_p ō_p)]_p`，由 **sum reduce-scatter** 实现。
- 结论：**不移动任何 KV 行即可精确重建单机注意力**；前向只通信 q 与投影输出，反向只通信其梯度。
- **Algorithm 1**：前向 `QProj → AG(q)（与 KVProj 重叠）→ Attn → Merge_AR → OProj → RS`；反向 `AG(dY) → OProjBwd → MergeBwd_AR → AttnBwd → RS(dq)（与 KVProjBwd 重叠）`。

## 5. 负载均衡【事实】
- 因每个 rank 都持有**全局 query**，可离线估算每个 KV chunk 的真实注意力代价（由 mask + anchor 位置决定，样本相关且非线性）。
- 用 **cost-aware LPT**：按代价降序贪心分配到当前最空 rank。
- 结果：**不平衡 < 1%**；规划**比最好的负载均衡基线（DCP）快三个数量级**。

## 6. 实验【事实】
- 平台：最多 **8 节点 × 8 加速器**；节点内 **600 GB/s** 双向；跨节点 **400 Gb/s RDMA**。
- 负载：**DFlash** drafter；目标模型 **Qwen3.5-35B-A3B**（drafter 8 层、d_model 2048、n_q 32 / n_kv 4、d_h 128）与 **Qwen3.5-27B**（5 层、5120、32/8/128）。
- 口径：离线训练（直接喂目标模型隐状态），**只测 drafter 训练 step 时间**；固定长度样本、prompt:response = **1:3**；block size **B=16**；用 anchor 预算 A 控 query 长度。
- 弱扩展：`b=4`、每样本 context **256K**、query **8K** ⇒ **S=1M、Q=32K**；P 从 8 → **64**。
- 头条数字：CP=64 保留 **85–91%** 弱扩展效率；**最高 3.67×** vs 最快 CP baseline；LPT **<1%** 不平衡、**快 3 个数量级**。

## 7. 局限【事实/推断】
- 仅适用于 diffusion drafter 的注意力模式（cross-attn + block-sparse + anchor）。
- 内存 `2PQ` 随 CP 度增长（复制 query 的代价）。
- 依赖 Q≪S；Q 与 S 同阶时优势消失。
- 均衡依赖代价模型与真实 kernel 的吻合度。
- 单一硬件拓扑（8×8、600GB/s + 400Gb/s）；跨超节点未知。
- 仅 DFlash 验证；Domino/DSpark 为论文声明、无实验。
- 代码仓库内容与维护状态**未核实**。

## 8. 未找到
- 各 baseline 的逐项 step 时间表（正文表格未逐格抄录）；
- 附录 A 的 acceptance 具体数值；
- DFlash / DiffuSpec / Domino / DSpark / LV-XAttn / DCP 的准确 arXiv 编号（未逐一打开核实，故正文不引用具体编号）。
