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

