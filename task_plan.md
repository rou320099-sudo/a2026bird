# 任务计划：多模态情感分析框架优化

> **更新时间**: 2026年5月13日
> **目标**: MOSI acc_2/F1 ≥ 87, Corr ≥ 0.80
> **当前最佳**: DLF原论文 acc_2=85.06, Corr=78.14 (167K参数)

---

## 🔴 最高优先级：提升模型各项评价指标

**当前差距**: acc_2=85.06 → 目标87.00 (差1.94%), F1=85.04 → 目标87.00 (差1.96%)

**行动项**:
1. ⏳ 确定技术路线: 回归V1优化 / IDR简化 / 转向新范式
2. ⏳ 实现选定方案并训练验证
3. ⏳ 对比DLF原论文基线, 确认指标提升

**详细改进日志**: 见 `progress_new.md`

---

## 历史回顾：CG-MI-Fusion框架（已废弃）

| 阶段 | 状态 | 描述 |
|------|------|------|
| 设计 | ✅ 完成 | CG-MI-Fusion: MI+Token+因果门控 |
| 实现 | ✅ 完成 | 5×MINE + 4×反事实 + HingeLoss |
| 实验 | ❌ 失败 | MI损失崩溃/被架空，Corr最高75.54% |

### 废弃原因

1. **MINE不适用**: batch=16下MI估计极不稳定
2. **减法损失无下界**: `mi_sc - α*mi_cc` 崩溃到-9.54
3. **参数量过大**: 112M参数 vs 1284样本
4. **反事实推理噪声**: 4次mask推理引入过多噪声

---

## 当前阶段：CMDA-Net框架

| 阶段 | 状态 | 描述 |
|------|------|------|
| 设计 | ✅ 完成 | VICReg + 交错精炼 + OT对齐 + QualityGate |
| 代码重构 | ✅ 完成 | 删除旧代码，纯CMDA-Net架构 |
| 模块验证 | ✅ 完成 | 23个Shape通过，导入链正确 |
| 超参数设定 | ✅ 完成 | 针对batch=16优化 |
| 端到端训练 | ⏳ 待执行 | 等待BERT加载问题解决 |
| 实验验证 | ⏳ 待执行 | 对比基线Corr=0.7544/0.7814 |
| 结果分析 | ⏳ 待执行 | 若肯定则更新文档 |

---

## CMDA-Net关键设计决策

| 决策 | 选择 | 理由 |
|------|------|------|
| 解耦约束 | VICReg替代MI | 无需负样本，batch=16友好 |
| 精炼策略 | 交错精炼(2层) | s-c双向精炼，不破坏解耦 |
| 分布对齐 | OT Sinkhorn | 直接优化分布距离，小batch友好 |
| 融合方式 | QualityGateFusion | 减参+去噪声，无反事实 |
| OT距离度量 | 余弦距离 | 高维特征数值稳定性 |
| 梯度裁剪 | clip_grad_norm_(5.0) | 更稳定的梯度范数控制 |

---

## 实验目标

| 指标 | DLF原论文 | IDR V2最佳 | 目标 | 差距(从V1) |
|------|----------|-----------|------|-----------|
| acc_2 | 85.06% | 82.16% | ≥87% | +1.94% |
| F1 | 85.04% | 82.21% | ≥87% | +1.96% |
| Corr | 0.7814 | 0.7416 | ≥0.80 | +0.02 |
| MAE | 0.73 | 0.81 | ≤0.73 | 0 |

---

## 超参数配置 (MOSI)

| 参数 | 值 | 说明 |
|------|-----|------|
| batch_size | 16 | MOSI 1284样本 |
| learning_rate | 1e-4 | 非BERT参数 |
| bert_learning_rate | 1.5e-5 | BERT参数 |
| freeze_bert_layers | 9 | 冻结前9层+embeddings |
| weight_decay | 0.01 | BERT标准值 |
| early_stop | 5 | 收紧早停 |
| c_encoder_layers | 2 | c编码器独立2层 |
| vicreg_lambda_var | 1.0 | 方差约束(防坍缩) |
| vicreg_lambda_cov | 0.1 | 协方差约束(去相关) |
| vicreg_lambda_inv | 1.0 | 不变性约束(对齐c) |
| vicreg_loss_weight | 0.05 | VICReg占总损失权重 |
| ot_epsilon | 1.0 | Sinkhorn正则化 |
| ot_niter | 3 | Sinkhorn迭代次数 |
| ot_loss_weight | 0.05 | OT占总损失权重 |
| num_refine_layers | 2 | 交错精炼层数 |
| refine_heads | 5 | 精炼层注意力头数 |
| refine_dropout | 0.1 | 精炼层dropout |
| gate_net_dim | 32 | 质量门控网络维度 |
| grad_clip | 5.0 | 梯度裁剪(norm) |
| output_dropout | 0.5 | 输出层dropout |
| Label Smoothing | 0.1 | MOSI用0.1 |

---

## 损失策略

```
combined_loss = L_task + 0.2 × (L_s_sr + L_recon + 0.05×L_ot + 0.05×L_vicreg)
```

其中:
- L_task = L1(主预测) + L1(c预测) + L1(l/v/a预测) (权重各1x)
- L_s_sr = MSE(s, s_r) 特有特征重构一致性
- L_recon = MSE(recon, origin) 重构损失
- L_ot = Sinkhorn OT距离 (余弦距离)
- L_vicreg = λ_var×Var + λ_cov×Cov + λ_inv×Inv

---

## 文件变更清单 (CMDA-Net)

| 文件 | 操作 | 说明 |
|------|------|------|
| `model/DLF.py` | 重写 | 636→443行，10层CMDA-Net流水线 |
| `model/cmda_modules.py` | 保留 | VICReg/RefinementLayer/OTAlignment/QualityGateFusion |
| `model/__init__.py` | 新增 | 包导出 |
| `trains/singleTask/DLF.py` | 重写 | 损失=task+0.2*(s_sr+recon+ot+vicreg) |
| `config/config.json` | 更新 | 删除旧CG-MI-Fusion配置 |
| `run.py` | 修复 | getattr(DLF,'DLF') → DLF() |
| `DLF_optimized.py` | 删除 | 旧框架文件 |
| `HingeLoss.py` | 删除 | 被OTAlignment替代 |
| `test_changes.py` | 删除 | 旧测试 |
| `test_cg_mi_fusion.py` | 删除 | 旧测试 |
| `test_cmda_net.py` | 更新 | 新框架验证脚本 |
| `docs/CMDA-Net-Framework.md` | 新增 | 数据流框架说明文档 |

---

## 实验后行动

若**新框架**实验结果**肯定**（acc_2≥85.06, Corr≥0.78）:
1. 更新 `progress_new.md` 记录实验数据
2. 更新记忆库记录新基线
3. 继续微调向acc_2≥87目标推进

若**新框架**实验结果**否定**:
1. 分析失败原因（参考 `progress_new.md` 和 `findings.md`）
2. 考虑回归V1架构做增量优化（最稳妥路径）
3. 或借鉴SOTA(TFN/Mult/UniMSE等)的融合策略转换技术路线
