# 研究发现记录

> **创建时间**: 2026年5月9日

---

## 一、项目现状分析

### 1.1 DLF当前架构

**融合策略**（第307-313行）：
```python
last_h_l = torch.sigmoid(self.projector_l(hs_proj_l_high))
last_h_v = torch.sigmoid(self.projector_v(hs_proj_v_high))
last_h_a = torch.sigmoid(self.projector_a(hs_proj_a_high))
c_fusion = torch.sigmoid(self.projector_c(c_fusion))
last_hs = torch.cat([last_h_l, last_h_v, last_h_a, c_fusion], dim=1)
```

**问题**：
- 简单sigmoid + concat融合，无动态权重调整
- 模态质量差异未考虑
- 无因果约束消除虚假关联

### 1.2 实验结果差距

| 指标 | 论文原结果 | 当前结果 | 差距 |
|------|-----------|---------|------|
| Acc-2 | 85.06% | 82.93% | -2.13% |
| Corr | 78.14% | 76.37% | -1.77% |

---

## 二、知识库核心发现

### 2.1 高影响力论文核心思想

| 论文 | 期刊/年份 | 核心创新 | GitHub |
|------|----------|----------|--------|
| AtCAF | IF 2025 (IF=18) | 因果注意力+反事实推理 | TheShy-Dream/AtCAF |
| MSG | TMM 2024 | 动态模态切换门控 | RH-Lin/MSG-MBA |
| MIMRL | TAffC 2025 | MI解耦表示学习 | kiva12138/MIMRL |
| FMFN | ESWA 2025 | Token级细粒度对齐 | codemous/FMFN |

### 2.2 融合策略技术演进

```
早融合 → 晚融合 → 注意力融合 → 门控融合 → 因果融合 → Token级融合
```

**当前DLF位置**: 注意力融合阶段（Cross-Attention + concat）

---

## 三、方案设计发现

### 3.1 综合创新框架CG-MI-Fusion

**四层架构**：
1. MI解耦增强层
2. Token级对齐层
3. 因果门控融合层
4. 层次预测层

### 3.2 各模块技术细节

**MI约束损失**：
```python
# 最小化s与c的MI（确保解耦）
# 最大化c_l与c_v/c_a的MI（共享一致性）
mi_loss = mi_s_c - 0.1 * mi_c_cross
```

**Token级对齐**：
```python
# 计算Token相似度矩阵
sim = torch.bmm(s_l, s_v.transpose(1,2))
# 对齐加权
aligned = torch.bmm(F.softmax(sim, dim=-1), s_v)
```

**因果门控**：
```python
# MSG门控权重
gates = gate_network(concat_features)
# 反事实结果
cf_output = model(features, zero_modal='audio')
# 因果效应增强
output = gated_fusion + (output - cf_output)
```

---

## 四、预期改进点

| 改进点 | 原DLF | CG-MI-Fusion | 预期效果 |
|--------|-------|--------------|----------|
| 解耦约束 | 仅正交损失 | +MI约束 | 解耦更彻底 |
| 跨模态交互 | Cross-Attention | +Token级对齐 | 细粒度相关性 |
| 融合方式 | sigmoid+concat |因果门控 |自适应+鲁棒 |
| 损失函数 | 4种损失 | +MI+因果损失 | 约束更完备 |