# 会话进度日志

> **创建时间**: 2026年5月9日

---

## 会话1-10: (05-09至05-12)

> 见findings.md中的详细记录

---

## 会话11: 2026-05-12 CMDA-Net架构重构

### 设计决策：完全替换CG-MI-Fusion

**替代方案**: CMDA-Net (Cross-Modal Disentangled Alignment Network)

| CG-MI-Fusion模块 | 问题 | CMDA-Net替代 | 优势 |
|-------------------|------|-------------|------|
| 5×MINE MI估计器 | batch=16不稳定 | VICReg | 无需负样本，batch友好 |
| TokenAlignment | 解耦后修改无效 | RefinementLayer | s-c双向精炼 |
| CausalGatedFusion+4×反事实 | 4次MHA太重 | QualityGateFusion | 减参+去噪声 |
| HingeLoss | 需构造样本对 | OTAlignment | 直接优化分布距离 |

### CMDA-Net V3实验结果 (MOSI)

**最佳指标**: Test Corr=0.7275, MAE=0.8516, acc_2=0.8354

**关键问题**:
1. QualityGate完全冻结(16 epoch仅变化0.01-0.02)
2. VICReg贡献(2.21)接近task loss(2.46), 辅助损失主导训练
3. s_sr损失过高(5.47→3.89), 干扰主任务
4. OT冗余, 贡献<0.5%

---

## 会话12: 2026-05-12 IDR V2架构实现

### 设计决策：从8层精简到5层

**核心理念**: 先交互后分解, 结构性正交, 每层输出被下游消费

**5层数据流**:
```
L1: BERT + Conv1d → h_l, h_v, h_a
L2: 跨模态全交互 + Forget Gate → h_l', h_v', h_a'
L3: 三元残差分解 → s, c, p (级联: c→p→s)
L4: 迭代精炼 + 三元重分解 → s*, c*, p*
L5: 7路注意力池化融合 → output
```

**关键创新**:
- 三元子空间: c(3路共有) + p_{m,n}(对共享) + s_m(独有)
- Forget Gate: bias=+1.0, 初始保留~73%信息
- 结构性正交: 残差分解天然保证s⊥c, s⊥p
- 参数: ~0.59M (不含BERT)

### 验证通过

- ✅ 数据流完整, 梯度正常
- ✅ 特征健康度正常
- ✅ 正交性: s-c余弦~0.1, p-c余弦~0.05

---

## 会话13: 2026-05-12 旧架构代码清理

### 删除的文件 (7个)
- model/DLF.py, model/cmda_modules.py
- trains/singleTask/DLF.py
- distillnets/ 整个目录
- verify_v3.py, test_v2.py, test_cmda_net.py, test_quick.py
- config/config_optimized.json

### 修改的文件 (7个)
- model/__init__.py, singleTask/__init__.py, ATIO.py
- run.py, config.json, train.py, test.py

### 结果: 项目仅保留IDR V2一套架构

---

## 会话14: 2026-05-13 训练日志分析与改进方案

### CMDA-Net V3训练日志深度分析

**数据来源**: log/DLF-mosi.log 第1937-2027行 (16 epoch训练)

#### 性能瓶颈总结

| 瓶颈 | 严重度 | 证据 |
|------|--------|------|
| 辅助损失主导训练 | 🔴严重 | 辅助总贡献2.86 > task 2.46 |
| QualityGate冻结 | 🔴严重 | 16 epoch仅变化0.01 |
| s_sr损失过高 | 🟡中等 | 贡献0.55, 占task的20% |
| OT冗余 | 🟢轻微 | 贡献<0.5% |
| 过拟合 | 🟡中等 | Train-Test Corr差距0.05 |

#### 关键数值

| 指标 | CMDA-Net V3 | MOSI SOTA | 差距 |
|------|------------|----------|------|
| Corr | 0.7275 | >0.78 | -0.05+ |
| MAE | 0.8516 | <0.80 | +0.05 |
| acc_7 | 0.3761 | >0.45 | -0.07+ |
| acc_2 | 0.8354 | >0.82 | +0.01 |

### IDR V2改进方案

#### P0: 层次化子空间融合 (替代Flat拼接)

```
当前: [s_l,s_v,s_a,c,p_lv,p_la,p_va] → 7D concat → MLP → 1
改进:
  Level 1: s_l+s_v+s_a → s_fused (模态独有聚合)
  Level 2: p_lv+p_la+p_va → p_fused (对共享聚合)
  Level 3: [s_fused, p_fused, c] → gate → output (层次门控)
```

**理由**: 融合结构应镜像分解结构(s→p→c), 提供结构性归纳偏置

#### P0: 三阶段渐进式训练

```
Stage 1 (E1-3): 热身 — L1+L2+L5, 仅task loss, L3/L4冻结
Stage 2 (E4-8): 分解 — 解冻L3+L4, task+orth(渐进)
Stage 3 (E9+):  精炼 — 全部启用, task+orth+contrast(渐进)+辅助预测
```

**理由**: 避免L2未学好交互时L3就在噪声上做分解

#### P1: 分层差分学习率

```
L2(交互): 2e-4 (快速学习跨模态关系)
L3(分解): 5e-5 (精细gate调整)
L4(精炼): 1e-4 (中等)
L5(融合): 1e-4 (中等)
BERT:    1.5e-5 (慢速微调)
```

#### P1: 对比损失调整

- IDR V2的c由3路共同生成, 天然对齐
- 对比损失应用于h(混合信息)可能削弱独有表达
- 建议: 降权(0.05→0.02)或改为跨batch一致性约束

### 下一步

1. ⏳ 实现P0改进: 层次化融合 + 三阶段训练
2. ⏳ 运行IDR V2 + 改进的训练实验
3. ⏳ 对比CMDA-Net V3结果(Corr=0.7275)
