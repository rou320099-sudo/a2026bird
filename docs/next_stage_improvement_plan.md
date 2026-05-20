# DLF 后续高增益改进计划书

## 1. 当前判断

当前实验说明，小型附加 loss、轻量 gate、局部 residual 对指标影响有限，容易出现“指标不升也不降”的原地踏步。F5b 动态主导模态路由是目前最有价值的证据：它证明结构级替换比小修小补更可能带来真实增益。

但 F5b 仍不适合作为唯一后续基线。两次完整训练平均结果为：

| Version | Acc_7 | Acc_5 | Acc_2 | F1 | Corr | MAE | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| B1 baseline | 53.60 | 55.18 | 85.88 | 85.76 | 76.23 | 53.67 | Official comparison baseline |
| F5b seed1111 | 54.02 | 55.42 | 85.97 | 85.95 | 76.63 | 53.34 | Positive |
| F5b seed2222 | 53.66 | 55.27 | 85.44 | 85.37 | 76.68 | 53.45 | Mixed |
| F5b average | 53.84 | 55.35 | 85.71 | 85.66 | 76.66 | 53.40 | Main candidate, not final baseline |

结论：

- B1 保留为官方对照基线。
- F5b 保留为当前主候选框架和论文创新雏形。
- 后续不再围绕 F5b 做小参数微调。
- 下一阶段应从“单模块补丁”升级到“核心框架块替换”，优先寻找能同时影响表示学习、跨模态交互和最终融合的路线。

## 2. 总体目标

目标不是每次试一个很小的技巧，而是按以下阶梯逐步扩大改造力度：

1. 模块级：替换单个融合/交互模块，快速判断是否有高增益信号。
2. 框架级：替换 DLF 的 LFA/fusion 核心流程，让模型学习方式发生实质变化。
3. 整体流程级：引入阶段训练、样本选择、鲁棒性评估和论文可解释实验，形成完整方法体系。

每条路线只做一次最有代表性的版本。如果快速实验不明显优于 B1/F5b，就立即换路线，不继续在同一方向小修。

## 3. 理论依据

### 3.1 动态主导模态与贡献建模

依据：KuDA、DMIC2、PaSE。

核心观点：

- DLF 默认语言是最强 anchor，但不同样本的主导模态可能不同。
- F5b 已初步验证动态主导模态路由能改善 Corr 和 MAE。
- PaSE 进一步提醒我们，问题不仅是注意力权重，还包括模态贡献、梯度竞争和优化平衡。

后续启发：

- 动态模态选择应从“最终融合层”前移到“交互层”。
- 不仅要给模态分配权重，还要控制每个模态对训练梯度和预测目标的贡献。

### 3.2 图结构与语义结构融合

依据：GSIFN、SSU、AMGIN。

核心观点：

- 现有 DLF 主要通过 Transformer 和拼接融合建模跨模态交互。
- 图结构方法把 text/audio/vision/common 看成节点，显式建边和更新。
- SSU 的结构-语义思想适合补强 DLF 中 shared/specific 表示的结构关系。

后续启发：

- 将 F5b 的动态路由扩展成动态模态图。
- 图边权来自模态可靠性、预测分歧、语义相似度，而不只是固定 attention。

### 3.3 非语言模态语义化

依据：DEVA、MEMMI、TCHFN。

核心观点：

- DLF 的 language focus 依赖 transcript BERT 表示。
- 视觉/音频原始特征与文本语义空间差距较大。
- DEVA 提出把音频/视觉转成情感语义描述，再进入文本中心融合。

后续启发：

- 不一定引入外部大模型；可以先做可学习的 affective semantic token。
- 目标是让 audio/vision 不只是数值特征，而是变成接近文本情感空间的补充表示。

### 3.4 噪声、缺失与模态补全

依据：TMDC、U-MoE、DFMU、Robust-MSA。

核心观点：

- MOSEI 中音频/视觉信号质量波动大。
- 现有实验中很多模块只影响 Corr/MAE 或只影响 Acc_2/F1，说明样本噪声和模态可靠性没有被系统处理。
- TMDC 的两阶段思想适合作为 DLF 的框架级扩展：先去噪，再互补。

后续启发：

- 先判断哪个模态不可靠，再用其他模态补偿它。
- 不直接做缺失模态任务，但可以用随机模态 dropout 构造鲁棒训练。

## 4. 路线优先级

### 第一优先级：F6 动态模态图融合

推荐先做。

原因：

- 与 F5b 连续，但不是微调 F5b。
- 可以把动态路由从“权重融合”升级为“图结构消息传递”。
- 理论来源清晰：GSIFN、SSU、DMIC2。
- 不需要外部数据，不增加复杂预处理。

设计：

- 节点：text high、audio high、vision high、common shared。
- 边权：由节点对的拼接、差值、乘积、unimodal logits disagreement 生成。
- 更新：1-2 层轻量 Graph Attention / Message Passing。
- 输出：图级 readout 替代原 final fusion。
- 开关：`use_dynamic_modality_graph_fusion`。

快速实验：

```powershell
conda run -n DLF python train_f6_dynamic_graph_fast.py
```

判断：

- 若快速结果不能明显超过 F5b fast 的 Acc_7/Acc_5/MAE，立即停止 F6。
- 若 Corr/MAE 继续提高但 Acc_2/F1 不低于 F0，则进入完整训练。

论文价值：

- 可以写成“从固定语言中心到样本自适应模态图结构”的框架升级。
- 可解释性强：边权、节点贡献、图 readout 都能可视化或统计。

### 第二优先级：F7 非语言情感语义 token

只有 F6 不行时启动。

原因：

- 比 gate/loss 更大，直接改变 audio/vision 的表示空间。
- 理论来源清楚：DEVA、MEMMI、TCHFN。
- 适合解释为“将非语言模态映射到文本可对齐的情感语义空间”。

设计：

- 给 audio/vision 各生成一个 learnable affective token。
- token 由原模态 high feature、common feature、unimodal logit 共同生成。
- 用这些 token 与 text feature 做 cross-attention。
- 不使用外部 LLM，避免依赖问题。

快速实验：

```powershell
conda run -n DLF python train_f7_affective_token_fast.py
```

判断：

- 若 Acc_7/Acc_5 有提升但 Acc_2/F1 大幅下降，停止。
- 若 Acc_5/Acc_7/Corr 至少两项明显高于 B1/F5b，进入完整训练。

论文价值：

- 能从“语言中心”拓展为“情感语义中心”。
- 适合写创新点：nonverbal affective semantic tokenization。

### 第三优先级：F8 两阶段去噪与互补

只有 F6/F7 都不够强时启动。

原因：

- 改动最大，风险也最高。
- 理论来源：TMDC、U-MoE、DFMU。
- 更像完整框架，而不是单模块。

设计：

- 阶段 1：模态质量估计与去噪，生成 denoised audio/vision/text。
- 阶段 2：跨模态补全，低质量模态从高质量模态读取补充信息。
- 阶段 3：使用 DLF/F5b 风格融合完成预测。

快速实验：

```powershell
conda run -n DLF python train_f8_denoise_complement_fast.py
```

判断：

- 如果快速训练时 loss 不稳定或 Acc_2/F1 明显下降，立即停止。
- 如果 MAE/Corr 显著提升，且分类指标不崩，进入完整训练。

论文价值：

- 适合作为完整方法框架，但实现成本较高。
- 若成功，论文基础最扎实。

## 5. 后续执行节奏

### 阶段 A：不再做小模块堆叠

停止以下方向：

- 单独加 loss。
- 单独改 dropout。
- 单独调门控 alpha。
- 在 F5b 上继续试 temperature/text_prior/dropout 的小网格。

这些方向已被前面的 F1-F5 证明收益太小或不稳定。

### 阶段 B：每条大路线只做一个最强版本

执行顺序：

1. F6 dynamic modality graph fusion。
2. 若 F6 快速失败，切 F7 affective semantic token。
3. 若 F7 快速失败，切 F8 denoise-complement framework。

每条路线只做：

- 一个 fast 脚本。
- 一个清晰开关。
- 一个实验日志条目。
- 若 fast 有明显增益，再做 full 脚本。

### 阶段 C：正式确认标准

一个方法要成为后续主线，必须满足：

- 快速实验优于 F0/F5b fast，不只是持平。
- 完整训练至少一组优于 B1 大多数指标。
- 第二 seed 不允许 Acc_2/F1 大幅低于 B1。
- 至少能解释一个明确问题：模态竞争、结构交互、语义鸿沟、噪声补全中的一个。

## 6. 推荐下一步

下一步建议直接实施 **F6 动态模态图融合**。

理由：

- 它继承 F5b 的有效发现：动态样本级模态关系有用。
- 它比 F5b 更大：不只是选 dominant modality，而是显式建模模态之间的图关系。
- 它不需要外部数据。
- 它有较强论文叙述空间：dynamic modality graph + semantic/structural interaction。

下一轮只做 F6 一组快速实验。如果 F6 不明显优于 F5b fast，就不要调 F6，直接换 F7。

## 7. 回溯与记录规则

当前推荐回溯点：

- B1 官方基线：`B1-strong-r4-standard`
- F5b 正向节点：`F5b-full-positive`
- F5b 第二种子判断节点：`77e7e84`

每完成一轮：

1. 把指标写入 `docs/experiment_log.md`。
2. 若代码值得保留，提交 git。
3. 若方法失败但有认知价值，只记录文档，不作为新基线。
4. 若方法明显失败，下一轮直接换路线，不在同一路线继续调参。
