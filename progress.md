# DLF (CG-MI-Fusion) 改进实验记录

## 目标

在 MOSEI 和 MOSI 数据集上，所有核心指标超越基线 1-2 个百分点。

### MOSEI 基线 (原始 DLF, AAAI 2025)

| 指标 | 基线值 | 目标值 | 说明 |
|---|---|---|---|
| acc_7 | 53.90 | ≥55.90 | 7分类准确率 |
| acc_5 | 55.70 | ≥57.70 | 5分类准确率 |
| acc_2 | 85.42 | ≥87.42 | 二分类准确率(非零) |
| F1 | 85.27 | ≥87.27 | 二分类F1 |
| Corr | 76.36 | ≥78.36 | Pearson相关系数 |
| MAE | 53.61 | ≤51.61 | 平均绝对误差(越低越好) |

### MOSI 基线

| 指标 | 基线值 | 目标值 | 说明 |
|---|---|---|---|
| acc_7 | 47.08 | ≥49.08 | 7分类准确率 |
| acc_5 | 52.33 | ≥54.33 | 5分类准确率 |
| acc_2 | 85.06 | ≥87.06 | 二分类准确率(非零) |
| F1 | 85.04 | ≥87.04 | 二分类F1 |
| Corr | 78.32 | ≥80.32 | Pearson相关系数 |
| MAE | 73.08 | ≤71.08 | 平均绝对误差(越低越好) |

---

## 实验记录

### Run 0 — 基线: CG-MI-Fusion 当前状态 (bed8e33)

- **日期**: 2026-05-09 ~ 2026-05-11 (commit bed8e33)
- **配置**: config.json 当前默认值
- **关键配置**:
  - use_cg_mi_fusion: true (MI约束 + Token对齐 + 因果门控 全开)
  - mi_loss_weight: 0.15, mi_estimator_dim: 128
  - token_align_heads: 5, gate_net_dim: 32
  - LabelSmoothing: 0.05 (MOSEI)
  - BERT差分学习率: 2e-5, 冻结前8层
  - Warmup+CosineDecay
- **结果**: (待补充 — 需要完整训练)
- **问题诊断**:
  1. MINE-based MI估计在小batch下方差大，sigmoid归一化后梯度可能消失
  2. TokenAlignment与LFA功能重叠(都做跨模态注意力)
  3. CausalGatedFusion的quality_net+gate_net是两个串联MLP，增加过拟合风险
  4. 辅助损失权重统一0.2，未针对不同损失项差异化
- **改进方向**:
  1. MI损失改用更稳定的估计器(JS散度/CLUB)或回退余弦正交
  2. 差异化辅助损失权重
  3. 简化因果融合模块
  4. 增加训练稳定性措施(R-Drop, EMA)

---

### Run 1 — 训练稳定性与架构精简 (2026-05-17)

**变更内容:**

**1. 补全评估指标** (`utils/metricsTop.py`)
- 添加 `Acc_5`(5分类准确率) 和 `Corr`(Pearson相关系数)
- 移除未使用的 `mult_a3` 3分类计算，精简代码

**2. 回退 MI 损失 → 余弦正交** (`trains/singleTask/DLF.py`)
- 移除 MINE-based MI 估计损失分支
- 统一使用余弦正交损失 `L_orth * 0.1` 作为解耦约束
- 原因: MINE在小batch(32)下方差大，sigmoid归一化后梯度不稳定
- 移除 `mi_loss` 追踪日志及模型输出字典中的 `mi_loss`, `gates` 字段

**3. 差异化辅助损失权重** (`trains/singleTask/DLF.py`)
- 原: `(L_s_sr + L_recon + L_sim*0.1 + L_disentangle) * 0.2` (均匀)
- 新: `0.2*L_recon + 0.1*(L_s_sr + L_sim + L_disentangle)` (差异化)
- 原因: L_recon 重建质量对解耦质量影响最大，权重加倍

**4. 简化 CausalGatedFusion** (`trains/singleTask/model/DLF.py`)
- 移除 `quality_net`(Linear→ReLU→Linear→Sigmoid) + `gate_net`(Linear→ReLU→Linear→Softmax)
- 替换为单层 `gate_proj`: Linear(embed_dim, 1) → Softmax
- 参数减少: ~350 → ~50，降低过拟合风险
- 移除配置项 `gate_net_dim`, `mi_loss_weight`, `mi_estimator_dim`

**5. 添加 EMA 权重平滑** (`trains/singleTask/DLF.py`)
- 训练中维护 EMA shadow (decay=0.999)
- 最佳模型保存时使用 EMA 权重
- 新增 `_swap_ema_weights`/`_restore_weights` 辅助方法

**6. 反事实批处理化 (速度优化)** (`trains/singleTask/model/DLF.py`)
- CausalGatedFusion 反事实循环: 4次串行 MHA → 1次批量 MHA `[batch*4, 4, dim]`
- 数学完全等价，结果不变，但 CUDA kernel launch 从 4→1
- 预计该模块加速 ~3x，整体训练加速 ~8-10%

**待训练验证** — 需要完整运行训练获取指标对比。

**预期影响:**
- 训练更稳定(MI → 余弦正交)
- 泛化更好(EMA + 简化融合模块降低过拟合)
- 收敛稍慢但更平滑(差异化损失权重)

---

### Run 2 — 第一轮: 实验可信度修复与损失回退 (2026-05-18)

**变更内容:**

**1. 验证/测试 Loss 去除标签平滑** (`trains/singleTask/DLF.py`)
- 训练阶段保留 `LabelSmoothingL1Loss`
- 验证/测试阶段强制 `criterion.eval()`，确保 `Loss` 是真实 L1
- 原因: 当前 `KeyEval=Loss`，若验证 loss 仍使用平滑标签，会影响 best checkpoint 选择

**2. 明确最佳模型保存与最终加载校验** (`trains/singleTask/DLF.py`, `run.py`)
- best checkpoint 更新时记录 `best_epoch`、选择指标、保存路径和当轮 test 指标
- 训练结束后最终测试标记为 `BEST-RELOAD TEST`
- 目的: 对比 best 更新时的 test 与最终 reload test，确认 checkpoint 保存/加载链路可信

**3. 回退 `loss_sim` 权重** (`trains/singleTask/DLF.py`, `config/config.json`)
- 新增显式权重:
  - `loss_recon_weight = 0.2`
  - `loss_s_sr_weight = 0.1`
  - `loss_sim_weight = 0.02`
  - `loss_orth_weight = 0.01`
- 原 Run 1 中 `loss_sim` 实际权重约为 `0.1`，较早期逻辑放大约 5 倍
- 本轮先回退到轻量约束，避免 triplet loss 压制主任务回归

**验证方式:**
- 先跑 MOSEI 单 seed `1111`
- 查看 `log/DLF-mosei.log` 中:
  1. `损失权重` 是否为 `recon=0.2, specific=0.1, sim=0.02, orth=0.01`
  2. `BEST checkpoint updated` 的 epoch 与指标
  3. `BEST-RELOAD TEST` 是否接近 best 更新时记录的 test
- 详细实验记录写入 `docs/experiment_log.md`

---

### Run 4 — 第三轮: 综合指标选模与 Top-k Checkpoint Averaging (2026-05-19)

**变更内容:**

**1. Composite 验证指标选模** (`trains/singleTask/DLF.py`, `config/config.json`)
- 新增 `Composite = Acc_7 + Acc_5 + Acc_2 + F1_score + Corr - MAE`
- 默认 `checkpoint_metric = "Composite"`，从只看 `Loss` 改为更贴近最终目标指标
- 原因: Run 2/3 中不同 epoch 的分类指标、Corr、MAE 有互补，仅按 Loss 选模可能错过更优综合指标

**2. Top-k Checkpoint Averaging** (`trains/singleTask/DLF.py`, `config/config.json`)
- 默认 `use_checkpoint_average = true`, `checkpoint_top_k = 3`
- 训练结束时对验证集 Composite 最优的 top-3 checkpoint 参数平均，保存为最终模型
- 原因: 降低单 epoch 波动，利用 epoch 6-10 指标互补现象

**3. 显式模块开关日志** (`trains/singleTask/DLF.py`)
- 训练开始打印 `use_cg_mi_fusion`, `use_mi_constraint`, `use_token_alignment`, `use_causal_gate_fusion`
- 用于确认后续消融开关真实生效

**三个模块处理策略:**
- MIConstraint: 继续关闭，不恢复 MINE
- TokenAlignment: 当前接入位置对最终 logits 无直接输入，暂不继续围绕当前实现优化；后续若保留需前移或作为 residual adapter 接入融合
- CausalGateFusion: 保留开关，不删除；后续若结构优化，优先改为 concat 主干上的 residual gate adapter

**验证方式:**
- 先跑 MOSEI 单 seed `1111`
- 查看 `log/DLF-mosei.log` 中 `checkpoint选择`, `Composite`, `Top-k checkpoint averaged`, `BEST-RELOAD TEST`
- 与 Run 2 的 `53.60/55.18/85.88/85.76/76.23/53.67` 对比

**实验结果与处理:**
- BEST-RELOAD TEST 约为 `53.83/55.51/84.98/84.99/76.60/53.62`
- Acc_7/Acc_5/Corr/MAE 有轻微改善，但 Acc_2/F1 明显下降
- 结论: 不满足目标导向，撤销 Composite 选模与 top-k checkpoint averaging
- 保留: 显式模块开关日志

---

### 下一阶段方向 — 结构创新模块试错

从 Run 3/4 看，继续做模型选择或当前 CG 分支开关收益有限。后续应转向可形成论文创新点的结构改进，优先选择低侵入、可解释、可消融的模块。

**优先候选:**
1. Reliability-aware Residual Fusion: 不替代原 concat 融合，只增加语言引导的模态可靠性 residual gate
2. TokenAlignment 前移: 将当前无直接 logits 贡献的 token 对齐移到 LFA 前，使其真正影响 A/V -> L 交互
3. Stable Disentanglement Contrastive Loss: 不恢复 MINE，用稳定对比/去相关约束增强 shared/specific 分解

**推荐下一步:**
- 先实现 Reliability-aware Residual Fusion
- 保持原 DLF 主干不变
- 新增开关、消融脚本和日志记录
- 与 Run 2 full 控制组对比

---

### Run 5 — Reliability Residual Fusion + LFA Pre-token Alignment (2026-05-19)

**保存点:**
- 分支: `codex-r5-reliability-token-prealign`
- commit: `71b687a`
- tag: `exp-r4-reverted-baseline`

**新增模块:**

**1. Reliability-aware Residual Fusion** (`trains/singleTask/model/DLF.py`)
- 开关: `use_reliability_residual_fusion`
- 参数: `reliability_hidden_dim`, `reliability_residual_alpha`
- 设计: 保留原 concat 融合主干，只加语言引导的 V/A/C reliability residual
- 目的: 形成“语言引导模态可靠性融合”的创新点，同时降低直接替换融合主干的风险

**2. LFA Pre-token Alignment** (`trains/singleTask/model/DLF.py`)
- 开关: `use_lfa_token_prealign`
- 参数: `token_align_alpha`, `token_align_heads`
- 设计: 将 TokenAlignment 前移到 LFA 前，使 aligned A/V 真正参与 `A/V -> L` cross attention
- 目的: 修复 Run 3 中 TokenAlignment 接入过晚、对 logits 无直接贡献的问题

**训练脚本:**
- `train_r5_reliability_only.py`
- `train_r5_prealign_only.py`
- `train_r5_reliability_prealign.py`

**推荐顺序:**
1. 先跑 reliability-only
2. 再跑 prealign-only
3. 最后跑 full 组合

**对比基线:**
- Run 2 full: `53.60/55.18/85.88/85.76/76.23/53.67`

### Run 5 结果与处理 (2026-05-19)

- R5-reliability-only: `53.70/55.31/85.44/85.34/76.53/53.50`
- R5-prealign-only: `53.66/55.12/85.17/84.92/75.68/53.94`
- 结论: 两组开关已真实生效，但 Acc_2/F1 均低于可信基线，不作为后续主线。
- 处理: R5 模块代码回退到 `exp-r4-reverted-baseline`；R5 仅保留失败实验记录。

### 快速筛选层 (2026-05-19)

- 新增 `train_fast_candidate.py`，用于在完整训练前低成本筛选候选模块。
- 默认策略: `train_sample_limit=0.25`, `early_stop=2`, `max_epochs=6`, `freeze_bert_layers=12`。
- 正式 `train.py` 不传这些参数，仍保持全量训练。
- 快速筛选只判断方向，不作为论文最终结果。

### B1 强基线标准版 (2026-05-19)

- 名称: `B1-strong-r4-standard`
- 训练脚本: `train_b1_strong_r4_standard.py`
- 保留模块: `use_cg_mi_fusion=True`, `use_token_alignment=True`, `use_causal_gate_fusion=True`
- 关闭模块: `use_mi_constraint=False`
- 作用: 作为后续所有创新模块的正式完整训练对比基线。
- 输出目录: `result/baseline/B1-strong-r4-standard/`
- 已完成结果: `53.60/55.18/85.88/85.76/76.23/53.67`，符合预期，作为正式强基线。

### F1 稳定解耦对比约束 (2026-05-19)

- 名称: `F1-sdc`
- 模块: training-only stable disentanglement contrastive loss
- 开关: `use_stable_disentangle_loss=True`
- 核心: shared 表征跨模态 InfoNCE 对齐 + specific/common 去相关。
- 快速筛选脚本: `train_f1_sdc_fast.py`
- 完整训练脚本: `train_f1_sdc_full.py`
- 策略: 先运行快速筛选；若相对 `F0-r4-fast-baseline` 不损伤 Acc_2/F1 且提升 Acc_7/Acc_5/Corr/MAE，再进入完整训练。
- 快筛结果: `42.69/43.16/80.90/80.58/62.30/67.37`，相对 F0 基线无明显增长点。
- 处理建议: 不进入完整训练；保留提交与标签作失败记录，后续新模块从 B1 基线继续。

### F2 情感强度感知校准损失 (2026-05-19)

- 名称: `F2-sia`
- 模块: training-only sentiment intensity-aware calibration loss
- 开关: `use_sentiment_intensity_loss=True`
- 核心: 对高强度情感标签加权回归误差，并对非中性样本加入轻量极性 margin。
- 快速筛选脚本: `train_f2_sia_fast.py`
- 完整训练脚本: `train_f2_sia_full.py`
- 策略: 先运行快速筛选；若无明显增长点，则不进入完整训练，下一步转向更大模块或框架改进。

