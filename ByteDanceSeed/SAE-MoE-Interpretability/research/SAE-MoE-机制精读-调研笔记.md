# SAE Interprets MoE（arXiv:2611.08089v1）机制精读 · 调研笔记

> 本体：`ByteDanceSeed/Seed-SAE-Interprets-MoE-技术洞察.md` 的支撑笔记
> 采集时间：2026-11-11　｜　来源：arXiv abs、官方仓库 README、HF 权重页描述、项目页说明
> ⚠️ 该文 **arXiv HTML 不存在（404）**；PDF 为 CID 编码字体，直接抽流得到的是字形表而非正文 ⇒ **正文表格数字未能获取**，本笔记只记录可核实项。

## 0. 身份与归属（重点）【事实】
- 标题：*SAE Interprets MoE: Sparse AutoEncoders Reveal That MoE Experts Exhibit Human-Interpretable Fine-Grained Specialization*
- 作者：Anyuan Zhuo、Shaohua Zhang、Yuan Lin、**Pinyan Lu（陆品燕）**
- 作者单位：**上海财经大学（SUFE）**（依据 Pinyan Lu 主页 `scai.sufe.edu.cn/lpy/main.htm`）
- v1：**2026-11-05 14:35:08 UTC**（cs.LG，仅一版）；无会议信息
- **但产出物全在 ByteDance-Seed 组织下**：
  - 代码 https://github.com/ByteDance-Seed/SAE-interprets-MoE （**Apache-2.0、4★、2026-11-05 创建、2026-11-06 推送**）
  - SAE 权重 https://huggingface.co/ByteDance-Seed/Qwen3-30B-A3B-MoE-SAE
  - 项目页 https://bytedance-seed.github.io/SAE-interprets-MoE/ （含 128 专家交互浏览器）
- ⇒ 判定：**ByteDance Seed 出品、作者单位 SUFE（合作）**；本仓库归入 `ByteDanceSeed/`。

## 1. 方法【事实（README 口径）】
- 在 **MoE 层输出**（不是残差流）上训练 SAE。
- 关键恒等：MoE 输出 `y = Σ_i w_i·e_i`（路由加权和），SAE 编码器仿射 ⇒ latent `j` 的 pre-activation 可**精确分解**到各专家：
  `pre_j = Σ_i [ w_i·(e_i·W_enc[:,j]) ] + b_enc[j]`。
- `contribution/trace.py`：hook 每层 MoE block，前向中编码层输出并累加「专家 i 对 latent j 的贡献」（论文式 6/7）；**不落盘逐 token**；到最深追踪层即停。
- **latent 记为激活的条件**：被 TopK 选中 **且** 激活 > 0。
- `contribution/aggregate.py`：按 `(expert, latent)` 汇总 → 按专家归一化得份额 **`s(j,i)`**（式 9）。
- **dominance graph**：对份额取阈值 **τ = 0.2**，得到专家—latent 二部图。
- **dominance overlap**：两两专家主导集的 **Jaccard 重叠**（Table 1）。
- **auto-interpretation**：每个专家从主导集均匀抽 **≤2000** 个 latent，用 **gpt-5.5-2026-04-24** 生成解释；主题校验带 **Random 对照**（从其它专家随机 2000 条）。

## 2. 规模【事实】
- 模型 **Qwen3-30B-A3B**；追踪 **layer 4 / 30 / 46**（layer 30 共 **128 专家**）
- SAE：**TopK，2²⁰（≈105 万）latent，k = 100**，每层一个
- 权重形状：`W_enc [2048, 2²⁰]`、`b_enc [2²⁰]`、`W_dec [2²⁰, 2048]`（行单位 L2）、`b_dec [2048]`
- 编/解码：`TopK_100(ReLU(y@W_enc + b_enc))` / `acts@W_dec + b_dec`（编码器不减 `b_dec`；训练缩放已折进权重）
- 验证集：约 **1.5B tokens** = Dolma 3 **5/8** + Dolci-Think **1/4** + Dolci-Instruct **1/8**；截断 **4096**
- 资源：模型 bf16 ≈ **61 GB** + 每层 fp32 编码器 **8 GB** ⇒ 三层一遍需 **2×80 GB**
- 领域划分：128 专家 → **11 个领域**

## 3. 主要结果【事实（摘要/README 口径）】
- 贡献比 gating **集中得多**（"选择 ≠ 贡献"）
- 多数 latent 只有 **1–2 个 dominator**
- 主导集重叠**集中在少数专家对**
- **最重叠的 20 对里 19 对落在同一领域内**（§5.3）
- 细分分工：**Java vs 前端 Web 代码**；**几何 vs 算术/多项式**
- 各粗粒度领域占用的专家数**极不均衡**

## 4. 仓库与可复现性【事实】
- 每个实验目录有 `run.sh`；`docs/` 是预构建项目页（GitHub Pages 从 `main`/`docs` 发布）
- 依赖 `transformers<5`（需 `Qwen3MoeSparseMoeBlock` 的 per-expert ModuleList）
- 无模型/无 API key 时，部分结果可从发布数据复现：`explanation_wordcloud.py`、`theme_check/table.py`、`expert_domains/domain_stats.py`
- 发布数据：`data/layer30/explanations/e{1,50,57,76}.jsonl`、`expert_labels.jsonl`、`expert_groups.json`、`theme_check/`

## 5. 局限【事实/推断】
- 单模型（Qwen3-30B-A3B）、三层；细粒度专家架构（如 DeepSeek 256 专家 + 共享专家）未验证
- SAE 固有偏差：feature splitting、latent 覆盖不全、对宽度 k 敏感
- **线性归因**：描述"当前路由下"的贡献，不是反事实贡献
- τ=0.2 人为选择；论文未给"如何选 τ"的原则
- 自动解释依赖闭源强模型（GPT-5.5），可复现性受 API 版本影响
- 成本：2×80GB + 1.5B tokens 前向 + 大量 LLM 调用

## 6. 未找到 / 待补
- **Table 1（Jaccard 重叠）与 Table 2（主题校验）的具体数字**
- 式 6/7/9 的精确形式（仅从 README 语义推断）
- rank profile 的具体倍数
- 11 个领域各自的专家数分布
- 会议接收；引用数（新论文，属"尚无可统计"）
