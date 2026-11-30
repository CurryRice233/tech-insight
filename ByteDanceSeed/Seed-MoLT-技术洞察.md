# 华中科技大学、ByteDance Seed 与多伦多大学 MoLT 技术洞察

> **洞察对象**　《Mixture-of-Loops Transformer》，arXiv:2611.34923v1，2026-11-25（UTC）首次提交。本文核查版本为 v1，文档日期为 2026-11-30。[arXiv 记录][abs]
>
> **归属与系列**　Lianghui Zhu 同署华中科技大学与 ByteDance Seed，Shijie Wang（项目负责人）、Jinze Bai 署名 Seed，Xinggang Wang（通讯作者）、Xiang Bai 署名华中科技大学，Bo Wang 署名多伦多大学。代码由华中科技大学视觉团队的 `hustvl` 组织发布。本篇收录为 [ByteDance Seed 系列](README.md)第 8 篇。[论文首页][paper] · [作者仓库][repo]
>
> **术语**　MoLT 是模型家族，MoLA 是一次注意力运算，MoL 是逐 token 的推理调度。「Mixture」指查询在多个 KV 来源间分配注意力权重。实验中的 MoE 是前馈层选择专家，两种机制可以共存。[论文 §3、表 4][paper]

## 0. 结论速览（TL;DR）

| 要回答的问题 | 论文给出的答案 |
| --- | --- |
| 循环模型为何能少算一遍？ | 编码器每轮从词嵌入重新开始。跨轮反馈只来自更早的 token，位置 $t$ 的本地各层 KV 在本次遍历内产生。生成时，历史反馈已在缓存中，新 token 只需走一遍网络。[§3.1–3.5][mechanism] |
| 哪一部分可以精确跳过？ | 纯注意力 U-MoLT 的解码器逐层读取编码器 KV。在给定编码器计算和可见前缀 KV 时，只为需要 logits 的位置运行解码器，预测保持不变。把固定两轮切换为 MoL 或 Hybrid，另有不同的等价条件。[附录 B.1、B.3][proof] |
| 同样多的数据换到多少质量？ | 各训 400B token，3B MoE（每 token 激活 660M）固定末轮评测的十任务均分从 60.1% 升至 62.2%，十域平均 PPL 从 13.99 降至 13.24。[表 4、5][quality] |
| 达到同样损失花多少？ | 700M 独立配对实验中，U-MoLT 用 232.8B token 达到基线 400B 的十一域平均 CE，省 41.8% 输入。训满同样的 400B，理论 FLOPs、墙钟和峰值活跃显存分别为基线的 2.01、1.99 和 1.34 倍。[表 10、11][cost] |
| 接近基线延迟在哪测到？ | 约 113M 的模型，4,096-token 提示加 64 个单 token 解码步。U-MoLT Hybrid-2 总计 996.6 ms，单轮 OLMo3 为 1,000.6 ms；单看 prefill 分别为 26.5 和 18.1 ms。[图 2b、表 7][timing] |
| 哪些部分现在能核对？ | 已发布 S 规格 U-MoLT、表 2 第 (26) 项配置、MoLA Triton 内核及测试。大规模训练配方、MoL-Hybrid 推理实现仍列为待发布。[项目清单][repo] |
| 研发判断 | 【推测】有数据约束、还能追加训练算力时，700M 结果值得作为试验起点。若目标是固定 GPU 小时或 3B 在线服务，尚缺同预算训练及同规模 Hybrid 质量与延迟的配对测量。[附录 A.1][cost] · [§4.4][timing] |

**目录与流程约定**　主报告位于参与机构的系列目录，三份按问题拆分的核查笔记存于 [research/](MoLT-Mixture-of-Loops-Transformer/research/)，Mermaid 源文件、SVG、PNG 及[离线图表预览](MoLT-Mixture-of-Loops-Transformer/assets/预览.html)存于同名资料目录的 assets/。笔记保留一手来源链接。

## 1. 技术背景

### 1.1 共享参数解决了容量问题，逐 token 生成仍须等待

循环 Transformer 让一组层用同一套权重再读一次上下文。论文的小模型对照很直观。保持 112.972M 参数，将 12 层 OLMo3 从单轮改为双轮，验证 CE 从 3.318 降至 3.299，训练步耗时从 494 升至 942 ms。传统循环把当前 token 的第一轮输出交给第二轮，算完第一遍才能启动第二遍；固定两轮解码还须为各轮分别保留历史 KV。参数共享解决了权重存储，串行依赖和缓存仍随轮数增长。[§4.2、表 2][ablation] · [附录 B.3][cache]

### 1.2 哪些历史信息值得保留

| 场景 | 已有路线或对照 | MoLT 针对的缺口 |
| --- | --- | --- |
| 想重新读取较浅层的特征 | 同团队前作 MoDA 让同一 query 同时读取序列和同位置较浅层的 KV，1.5B 实验十域平均 PPL 改善 0.2。[MoDA][moda] | 循环引入了第二个选择，即保留上一轮的哪些状态，供哪些 token 使用。 |
| 想为每个新 token 省掉一次遍历 | S 规格的 MoLT-R 固定两轮，4K 提示加 64 步耗时 1,976.8 ms，单轮基线为 1,000.6 ms。[表 7][timing] | 即使把上一轮信息写成 KV，只要本位置仍依赖上一轮的自己，第二轮仍需等待。 |
| 提示很长，只需要末位置的预测 | YOCO 分开建缓存和预测，支持提前结束 prefill；U-MoLT 进一步要处理多轮训练和每层独立的 KV 投影。[YOCO][yoco] · [表 1][related] | U-MoLT 若从空缓存逐 token 扫 4K 提示，单是 prefill 就用 46.2151 s，须让提示位置恢复并行。[表 7][timing] |
| 已有混合注意力的预训练模型 | Qwen3.5-0.8B 的 24 层包括 18 层 Gated DeltaNet（GDN）与 6 层全注意力。[§4.5][adapt] | 即使改变注意力层的 KV 来源，GDN 的跨位置依赖仍会限制可以跳过的计算。 |

### 1.3 从依赖关系选择模型

```mermaid
flowchart TB
    A["共享层重复运行<br/>当前 token 是否读取上一轮的自己？"]
    A -->|"保留同位置依赖"| R["MoLT-R<br/>残差与跨轮局部 KV"]
    R --> RF["固定 N 轮生成<br/>每轮保留序列 KV"]
    A -->|"跨轮只读更早位置"| K["MoLT-KV<br/>每轮从词嵌入开始"]
    K --> KF["MoL 或 Hybrid<br/>每个新 token 遍历一次"]
    K --> U["U-MoLT<br/>编码器建记忆，解码器做预测"]
    U --> UF["提示并行编码<br/>仅在所需位置执行解码器读出"]
    style U fill:#e1f2e8,stroke:#286443
```

图 1　先检查同位置跨轮依赖，再检查解码器有没有向未来写状态。这两个问题分别决定能否单遍生成、能否裁去读出计算。[§3、附录 B][paper]

## 2. 技术介绍

### 2.1 MoLA 如何把序列和深度放进同一个注意力头

设位置为 $t$、当前层为 $\ell$、循环编号为 $r$。令 $S$ 表示跨 token 的序列 KV，$D$ 表示同一 token 的深度 KV。对一个查询头，式 (5) 可以写成

$$
o_t=\sum_{i\in S\sqcup D}\frac{\exp(q_t^\top k_i/\sqrt{d_h})}
{\sum_{j\in S\sqcup D}\exp(q_t^\top k_j/\sqrt{d_h})}\,v_i .
$$

两类来源共享一个 softmax 分母，所以历史 token 和同位置的浅层表征直接竞争权重。每个深度源来自写入层的**输入**投影，进入该层的注意力更新前就已可读。键按头归一化并加上 RoPE，之后的读者重用投影结果。作者沿用了 MoDA 的序列与深度联合读取，新增的设计选择是跨轮连接方式。[§3.2、式 (3)–(5)][mechanism] · [MoDA][moda]

| 变体 | 本轮从何处开始 | 序列 KV 与同位置 KV | 生成时的约束 |
| --- | --- | --- | --- |
| MoLT-R | 首轮用嵌入，此后用上一轮本位置的归一化输出 | 序列取本轮本层 $j\le t$；深度可取本轮较浅层及上一轮各写入层在 $t$ 的局部 KV | 上一轮的 $t$ 是输入，须固定轮数顺序执行。 |
| MoLT-KV | 每轮都用 $e(x_t)$ | 反馈层首轮取本轮序列 $j<t$，此后按层投影上轮输出 $z^{r-1}_{j<t}$。深度取本轮位置 $t$ 的选定写入层，全历史配置包含本层自身 KV | 避开同位置跨轮边后，可用单遍 MoL。稀疏反馈配置中的普通自注意力层仍缓存本轮序列 KV。 |
| U-MoLT | 编码器遵循 MoLT-KV，解码器从本轮编码器末层的原始残差开始 | 解码器每层分别将归一化编码器输出投影为 KV，允许 $j\le t$。解码器写出的隐状态只沿同位置向上走 | 新 token 经过一次编码器和一次解码器。仅需一个下词预测时，提示阶段仅为末位置执行读出。 |

表中为家族的主配置。论文也试过给 loop KV 添回同位置跨轮深度源；该消融会重新引入逐轮等待。[图 3、§3.1–3.3、§4.2][paper]

### 2.2 从并行训练到单遍解码

对启用全层反馈的编码器，依赖关系可简化为 $z_t^r=F_\theta(e(x_t),z_{<t}^{r-1})$（反馈轮）。以位置 2 为例，它会读位置 0、1 的前缀记忆。位置 2 自身的浅层信息来自这次遍历刚写下的局部 KV。由此产生两种不同的执行顺序。[§3.4–3.5、附录 B.1][proof]

1. **训练沿轮展开。** 完成上一轮整段序列后，本轮可并行处理所有位置。loop forcing 对各轮用同一真实下词目标监督，损失为 $\sum_r w_r\,\mathrm{CE}_r/\sum_r w_r$，各轮权重为正。S 模型把两轮权重从 1∶1 改为 1∶4，第二轮 CE 从 3.279 降到 3.272，第一轮从 3.306 升到 3.322。优化末轮会改变作为反馈来源的首轮表现。[§3.4、表 3][ablation]
2. **生成沿位置展开。** 已完成前缀保存各层所需的投影，新位置生成 $z_t$ 之后，再将它的记忆 KV 追加给未来位置。在确定性执行下，从空缓存逐 token 扫描与足够深的并行展开具有同一稳定解；从位置 0 计，位置 $t$ 在 $r\ge t+2$ 时稳定。Hybrid 先并行算完提示再冻结其缓存，等价结论只针对该固定提示下的续段展开。训练只用两轮，固定两轮预测与上述稳定解的接近程度要靠实测。[§3.5、附录 B.1][proof]

纯注意力 U-MoLT 还有一条独立的性质。只要编码器输出及所有可见位置的逐层 decoder KV 一致，省略中间轮的解码器，或只在提示末位置执行 query、交叉注意力和 FFN，所请求的 logits 在数学上相同。要计算提示全文每个位置的损失时，每个目标位置都要保留读出。[附录 B.3 命题 2][cache]

### 2.3 实现结构与缓存

```mermaid
classDiagram
    direction TB
    class UMoLT {
        forward_unrolled()
        forward_recurrent()
        recurrent_step()
    }
    class MoLTEncoder {
        forward()
    }
    class MoLTDecoder {
        forward()
    }
    class MoLTBlock {
        attention_input()
        finish()
    }
    class MoLA {
        query()
        project_kv()
        project_memory()
        output()
    }
    UMoLT *-- MoLTEncoder
    UMoLT *-- MoLTDecoder
    MoLTEncoder *-- MoLTBlock : encoder layers
    MoLTDecoder *-- MoLTBlock : decoder layers
    MoLTBlock *-- MoLA
```

图 2　官方最小实现的类与方法。编码器、解码器分别持有自己的 block 实例。解码器重用 MoLA 的投影与注意力实现，每一层从同一份编码器输出构造独立 KV。[固定提交的模型源码][code]

```mermaid
sequenceDiagram
    participant T as 输入与预测
    participant E as 编码器
    participant C as 持久 KV
    participant D as 解码器
    T->>E: 输入整个提示
    E->>E: 并行处理所有位置，按顺序执行两轮
    E->>C: 最后一轮输出投影为前缀记忆及解码器 KV
    E->>D: 提示末位置的原始残差
    C-->>D: 各层读取可见前缀 KV
    D-->>T: 第一个续写预测
    loop 每个新增 token
        T->>E: 新 token 的嵌入
        C-->>E: 反馈层读取严格前缀记忆
        E->>E: 使用本次遍历的局部深度 KV
        E->>C: 追加本位置记忆及解码器 KV
        E->>D: 本位置的原始残差
        C-->>D: 各层读取到当前位置
        D-->>T: 下一个预测
    end
```

图 3　按论文还原纯注意力 U-MoLT 的 Hybrid-2，图中编码器取全层反馈示例。公开代码可分别核对展开和递推入口，仓库将完整 Hybrid 调度列入待发布项。[§3.5、表 12][cache] · [官方清单][repo]

以下伪代码描述上图中一个新 token 的更新。两类投影都来自同一份归一化输出，读者和可见范围不同。[式 (4)、(6)][mechanism]

```python
raw = encoder_once(embedding(token), memory_kv)  # 读取严格前缀，局部深度 KV 在本次遍历中形成
z = boundary_norm(raw)
memory_kv.append(project_for_encoder_layers(z))  # 下一位置才可读取
decoder_kv.append(project_for_decoder_layers(z))  # 本位置即可读取
logits = prediction_head(decoder_at_current_position(raw, decoder_kv))
```

对一条长度为 $T$ 的序列，设 $H_{kv}$ 是 KV 头数，$d_h$ 是头维度，$L_E,L_D$ 是两半层数。固定 $N$ 轮时，持久 KV 标量数为 $2TH_{kv}d_h(NL_E+L_D)$；MoL 或 Hybrid 为 $2TH_{kv}d_h(L_E+L_D)$。双轮且两半等深时，相对同深同 KV 宽度单轮基线，前者为 1.5×，后者为 1×。式子未计临时深度 KV、激活与运行时缓冲，不能直接换算服务峰值显存。[附录 B.3 式 (11)、表 13][cache]

### 2.4 怎样读配置和消融

| 项目 | `UMoLTConfig` 默认值 | 论文表 2 第 (26) 项的公开配置 |
| --- | --- | --- |
| 骨干 | 编码器 6 层、解码器 6 层，宽度 768，12 个 query 头、3 个 KV 头 | 相同。训练上下文 1,024，FineWeb 3B token |
| 编码器反馈层及深度读取层 | 全部 6 层 | 第 0、2、4 层，索引从 0 起，其余层保留常规因果注意力 |
| 跨轮反馈梯度 | 截断 | 允许回传 |
| 两轮损失权重 | 1∶2 | 1∶1 |
| 优化与复查入口 | 结构类负责模型设置 | `umolt_s.json` 配合 BlaGPT 训练入口，Muon，seed 11，5,722 次更新 |

同样叫 S 规格，配置文件与模型类默认值覆盖的是不同实验。官方还提供融合 Triton 内核与对照测试，可检查掩码、深度来源及前反向计算。[模型源码][code] · [实验配置][config] · [内核测试][tests]

表 2 固定同一套训练条件后，可以分辨哪些改动贡献了验证收益。

| 表 2 对照 | 末轮 CE ↓ | 能读出的结论 |
| --- | --- | --- |
| (2) 普通双轮 → (5) MoLT-R，全层跨轮深度读取 | 3.299 → 3.284 | 保留残差并增加可读取的深层表征，有额外收益，参数增量为零。 |
| (24)/(25)/(26)，固定稀疏跨层编码器，只换解码器 KV | 自注意力 3.296，共享投影 3.289，逐层投影 3.279 | 同一个编码器来源值得让不同层分别投影。论文六组三路对照的排序一致。 |
| (26) 可单遍配置 vs. (29) 最低 CE 配置 | 3.279 vs. 3.273 | (29) 同时改为稠密放置并读取上轮同位置的 KV，无法沿用标准单遍调度。最低 CE 与最低解码成本来自不同配置。 |

(26) 相对**双轮**基线新增 0.886M 参数和 0.35% 理论训练 FLOPs，步耗时为 965 vs. 942 ms。单轮基线的步耗时为 494 ms。训练预算评估必须先选对分母。[§4.2、表 2][ablation]

### 2.5 主要实验与反例

**从零预训练。** 三组都用 OLMo3 管线、4,096 上下文和 400B 输入 token，循环模型用固定末轮输出。PPL 为十个域各自困惑度的算术平均。[§4.1、表 4–5][quality]

| 规模 | OLMo3 → U-MoLT 十任务准确率 | OLMo3 → U-MoLT 十域 PPL |
| --- | --- | --- |
| 700M dense | 56.6% → 59.1%（+2.5 个百分点） | 15.64 → 14.86 |
| 1.5B dense | 61.2% → 62.6%（+1.4 个百分点） | 13.86 → 13.15 |
| 3B MoE，660M 激活 | 60.1% → 62.2%（+2.1 个百分点） | 13.99 → 13.24 |

700M 上固定执行 MoLT-R 得到 59.2% / 14.84，两项略优于 U-MoLT。3B MoE 上 U-MoLT 的十个任务均提高，ARC-C 从 36.7% 到 41.8%；在 1.5B 上 ARC-E 持平（74.2%）。这让模型选型有了直接的质量对照。[表 4–5][quality]

**数据效率与算力预算。** 作者另取一份确定性的 400B 数据切分，比较 700.53M 单轮模型与 711.02M 的 19+19 层双轮 U-MoLT。基线的十一域平均 CE 为 2.598，U-MoLT 在约 232.8B token 匹配该值，到 400B 降至 2.553。两者都训满时，64 张 H20 上分别用 110.1 / 219.2 小时，峰值活跃显存为 43.6 / 58.4 GiB。按表 11 的每 token 理论成本换算，达到相同 CE 的 U-MoLT 已用约 $2.01\times232.8/400=1.17$ 倍基线 FLOPs。作者在约 198.9B token 时就已用完基线 FLOP 预算，此时仍处在原 400B 学习率计划中段；正式等算力试验还需把学习率在该预算内衰减完毕。[附录 A、表 10–11][cost]

**不同推理调度。** 同一 S 规模 U-MoLT 检查点、相同文本，表 6 每种调度只计 8 个窗口、7,168 个 teacher-forced 目标。128-token 提示加 895 个解码步，单张 H20、batch 1。固定两轮用 23.430 s，Hybrid-2 用 16.873 s，按未取整值计算的平均 CE 差为 −0.0005。该测量回答短样本上的似然和耗时；长篇自由生成与 3B 下游任务还需要各自的测试。[§4.4、表 6][decode]

表 7 另测 4,096-token 提示加 64 个解码步。将秒换为毫秒后，能看出请求成本花在哪里。[表 7、图 2b][timing]

| S 规格调度 | Prefill（ms） | Decode 合计（ms） | 总计（ms） |
| --- | ---: | ---: | ---: |
| OLMo3，固定单轮 | 18.1 | 982.5 | 1,000.6 |
| U-MoLT，固定两轮 | 24.5 | 1,443.0 | 1,467.5 |
| U-MoLT，Hybrid-1 | 18.3 | 971.2 | 989.5 |
| U-MoLT，Hybrid-2 | 26.5 | 970.1 | 996.6 |

**继续预训练。** 从同一个 Qwen3.5-0.8B-Base 出发，用相同的 100B token 和 AdamW 学习率计划。CT1 保留 decoder GDN 自身写状态，CT2 把它的 KV、衰减门与更新强度改由编码器输出投影。十一域平均 CE 依次为原架构 2.496、CT1 2.480、CT2 2.483。CT1 在各域用 66.3–78.3B token 匹配各自基线终点，逐域比值平均为 1.4×。CT2 的九层 GDN 仍有长度 4 的 query 因果卷积，合起来需末尾 28 个位置；将纯注意力版「只算末位置」的规则移植到这里会改变计算结果。[§4.5、表 8、图 5][adapt]

## 3. 技术影响

### 3.1 和哪些工作属于同一条技术路线

MoDA 与 MoLT 共有 Lianghui Zhu、Shijie Wang 和 Xinggang Wang 三名作者。前作把同一位置较浅层的 KV 放入注意力候选，后作把问题推进到不同循环之间，并给出训练与推理的不同执行顺序。YOCO 提供另一条参照，它在 cross-decoder 中复用全局 KV，U-MoLT 则保留逐层独立投影，并让编码器参与循环。仓库已有的 PHD-SWA 也讨论额外计算与 KV 寿命，但它靠重复 token 形成计算步，机制不同。[MoDA][moda] · [YOCO][yoco] · [MoLT 表 1][related] · [PHD-SWA 洞察](Seed-PHD-SWA-技术洞察.md)

### 3.2 公开成果和证据成熟度

| 截至 2026-11-30 | 证据 |
| --- | --- |
| 学术与工程 | arXiv 记录列出 v1。GitHub API 快照为 132 stars、9 forks，记录的是发布初期关注。公开提交包含 U-MoLT 的展开与逐 token 推理、训练示例和融合内核。未找到项目根目录的明确许可文件。[arXiv][abs] · [GitHub 元数据][api] · [源码快照][tree] |
| 已验证的变体 | 作者报告了 MoLT-R、MoLT-KV、纯注意力 U-MoLT、带 GDN 的 CT1/CT2。它们分别回答表达力、单遍生成、读出裁剪和已有模型迁移的问题。[表 1–9][paper] |
| 外部验证 | Semantic Scholar 同日查询为 MoLT 0 篇引用、MoDA 9 篇。两篇 v1 分别提交于 11 月 25 日和 3 月 16 日，累计时长不同。本次检索未找到可核实的独立训练复现、公开大模型权重或生产部署。[MoLT 引用记录][s2molt] · [MoDA 引用记录][s2moda] · [作者仓库][repo] · [Hugging Face 论文条目][hf] |

### 3.3 对研发投入的判断

| 优先级与条件 | 可验证的下一步 | 判断依据 |
| --- | --- | --- |
| 优先 · 目标是提高有限文本的利用率 | 【推测】先按公开 (26) 配置比较固定 token 下的 CE，同时记录 GPU 小时。再给双方相同 FLOPs 和各自完整的学习率衰减，只比较终点。 | 表 11 同时给出 41.8% 的 token 节省和约两倍的同 token 成本，两种约束会导向不同决策。[表 11][cost] |
| 优先 · 目标是上线推理 | 【推测】在同一目标规模、同一检查点上测固定双轮与 Hybrid 的任务准确率、首 token 延迟、每 token 延迟和峰值缓存；按实际提示与输出长度分组。 | 现有证据分属 3B 模型固定调度的质量和 113M 模型的调度计时。4K 提示下 Hybrid-2 的 prefill 比单轮基线多 8.4 ms。[表 4、5][quality] · [表 6、7][timing] |
| 条件性 · 骨干含 GDN 等有状态层 | 【推测】先列出各层跨位置的读写依赖，验证末位置 logits，再决定 decoder 可裁去多少。 | CT1 在所有十一域都优于 CT2，且 CT2 也只能把依赖缩短到末尾 28 个位置。[§4.5][adapt] |
| 探索 · 进一步增加循环深度 | 【推测】可将循环集中在中段，比较前段表征、循环段和读出段的深度分配。作者提到 encoder–neck–decoder 的初步观察，尚无系统的分配消融或可引用的收益数字。 | [§5 讨论][discussion] |

**证据边界。** 作者的训练规模上限为 1.5B dense / 3B MoE，文本训练上下文为 4,096。附录 A.2 中，700M 模型在 55 项答案 BPB 评测里改善 44 项；BPB 衡量给定参考答案的条件似然，代码生成通过率需要执行生成的代码另测。对于等算力训练、多请求并发、长文本自由生成以及更大规模的 Hybrid，本文保留为待验证问题。[§5][discussion] · [附录 A.2][cost]

## 附录 A. 参考资料

| 一手来源 | 用途 |
| --- | --- |
| [arXiv 元数据与提交历史][abs]、[v1 全文][paper] | 标题、署名、版本、全部公式与实验 |
| [表 2–3][ablation]、[表 4–5][quality]、[表 6][decode]、[表 7–8][timing]、[表 10–11][cost] | 查消融、规模化、推理、迁移和算力账 |
| [附录 B.1][proof]、[附录 B.3][cache] | 核对稳定解、解码器裁剪和 KV 标量数的前提 |
| [项目发布清单][repo]、[固定提交的源码][code]、[S 配置][config]、[Triton 测试][tests] | 复查代码覆盖、类结构、超参与测试范围 |
| [MoDA][moda]、[YOCO][yoco] | 深度注意力和分离式解码器的前序工作 |

## 附录 B. 术语表

| 术语 | 本文含义 |
| --- | --- |
| local / depth KV | 当前 token 在某个写入层生成的键和值，可被当前或后续读者按模型配置使用。 |
| memory KV | 由归一化的编码器或循环输出按读取层投影得到的前缀记忆，反馈层读取 $j<t$。 |
| decoder KV | 从同一轮的编码器输出为各个解码层独立投影，用于 $j\le t$ 的因果交叉注意力。 |
| loop forcing | 每轮都监督下一个 token，借助上轮已算好的前缀记忆，在轮内并行处理序列位置。 |
| Hybrid-$k$ | 提示部分并行执行 $k$ 轮，之后每个新增 token 执行一次 MoL 更新。 |
| CE / PPL / BPB | 交叉熵 / 困惑度 / 每字节比特数。三者均以较低为好，比较平均数时须保持测试域与聚合方法一致。 |
| token efficiency | 两模型达到同一指定指标所需输入 token 数之比，另用 FLOPs、GPU 小时衡量计算成本。 |

## 附录 C. 事实、推测与资料核查

### C.1 事实与推测的分界

模型定义、消融、缓存公式、质量与计时来自作者论文与实现。1.17× 达标算力及 8.4 ms prefill 差值是依据表中数字换算，非独立训练或测量。本报告未复跑训练或 GPU 基准。§3.3 的试验优先级为【推测】。

### C.2 容易误读的数值与口径

| 核查点 | 引用口径 |
| --- | --- |
| 图 2 的两栏 | 图 2a 比较 700M 和 3B MoE 的质量，图 2b 的 4,096+64 延迟使用约 113M 模型。图 2a 的辐条按各轴观测极值缩放，逐项引用取表 4/5。 |
| 表 5 与附录 A | 前者是主实验十域 PPL 算术均值，表 10 是另一数据切分的十一域等权 CE，含 Dolma Wiki。附录所报几何平均 PPL 改善 4.40% 按 CE 差换算；勿直接对表 5 的平均值取对数。 |
| 表 6 与表 7 的硬件 | 表 6 明列单 H20、batch 1。表 7 明确将 H20 / BF16 / batch 1 归于 128-token 各行与 4K 的两行纯 MoL，其余九行 4K fixed/Hybrid 标作图 2b 汇总计时，未单列硬件；996.6 ms 按该图表的口径引用。 |
| 最优消融与公开配置 | 表 2 第 (29) 项 CE 最低，启用上轮同位置深度读取。公开的 (26) 采用当前轮深度读取，可进行单遍生成。表 6 又另用截断反馈梯度训练的检查点。 |
| 「不改变预测」与「质量相近」 | 命题 2 的精确结论需保持编码器与可见 decoder KV；表 6 的 Hybrid 对固定两轮是经验比较。3B 下游表、Qwen CT 表均按固定末轮评测。 |

### C.3 调研支撑文件

- [机制与实现](MoLT-Mixture-of-Loops-Transformer/research/机制与实现-调研笔记.md)
- [实验证据](MoLT-Mixture-of-Loops-Transformer/research/实验证据-调研笔记.md)
- [技术谱系与影响](MoLT-Mixture-of-Loops-Transformer/research/技术谱系与影响-调研笔记.md)
- [图表预览](MoLT-Mixture-of-Loops-Transformer/assets/预览.html) · [Mermaid 源文件](MoLT-Mixture-of-Loops-Transformer/assets/mmd/)

[abs]: https://arxiv.org/abs/2611.34923v1
[paper]: https://arxiv.org/pdf/2611.34923v1
[related]: https://arxiv.org/pdf/2611.34923v1#page=5
[mechanism]: https://arxiv.org/pdf/2611.34923v1#page=7
[ablation]: https://arxiv.org/pdf/2611.34923v1#page=12
[quality]: https://arxiv.org/pdf/2611.34923v1#page=15
[decode]: https://arxiv.org/pdf/2611.34923v1#page=16
[timing]: https://arxiv.org/pdf/2611.34923v1#page=17
[adapt]: https://arxiv.org/pdf/2611.34923v1#page=18
[discussion]: https://arxiv.org/pdf/2611.34923v1#page=20
[cost]: https://arxiv.org/pdf/2611.34923v1#page=26
[proof]: https://arxiv.org/pdf/2611.34923v1#page=28
[cache]: https://arxiv.org/pdf/2611.34923v1#page=32
[repo]: https://github.com/hustvl/MoLT
[api]: https://api.github.com/repos/hustvl/MoLT
[tree]: https://github.com/hustvl/MoLT/tree/1313b83adf05f666726bf009014f5f50ae345b23
[code]: https://github.com/hustvl/MoLT/blob/1313b83adf05f666726bf009014f5f50ae345b23/language_tasks/BlaGPT/bla_gpt/u_molt.py
[config]: https://github.com/hustvl/MoLT/blob/1313b83adf05f666726bf009014f5f50ae345b23/language_tasks/BlaGPT/configs/umolt_s.json
[tests]: https://github.com/hustvl/MoLT/blob/1313b83adf05f666726bf009014f5f50ae345b23/language_tasks/BlaGPT/tests/test_mola_triton.py
[moda]: https://arxiv.org/abs/2603.15619
[yoco]: https://arxiv.org/abs/2405.05254
[hf]: https://huggingface.co/papers/2611.34923
[s2molt]: https://www.semanticscholar.org/paper/d3ccbd69cf0f1aea6e4d96fa55acc466d5015bf8
[s2moda]: https://www.semanticscholar.org/paper/b56e962d573de2dc8cb3c46c19423bb352a92d43
