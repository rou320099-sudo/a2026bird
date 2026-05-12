# CMDA-Net: Cross-Modal Disentangled Alignment Network

> **版本**: v1.0 | **日期**: 2026-05-12 | **基线**: DLF E6 (Corr=0.7544)

## 架构概述

CMDA-Net 在 DLF 基础上引入三大核心改进，替换原有不稳定的 MI 估计器和 HingeLoss：

| 模块 | 替代对象 | 理论依据 |
|------|----------|----------|
| **VICReg 解耦约束** | cosine正交损失 + MI估计器(5个MINE) | Bardes et al., ICLR 2022 — 无需负样本，batch友好 |
| **交错精炼层** | TokenAlignment + 单次解耦 | CMGA Forget Gate思想 — 过滤无效交互 |
| **OT分布对齐** | HingeLoss | Sinkhorn (MOC 2023) — 小batch友好N=16 |

## 10层数据流

```
输入: text[B,50,768] audio[B,50,5] video[B,50,20]
  │
  L1 特征提取(保持) → proj_x_l/v/a [46,B,50]
  │
  L2 粗粒度解耦(3个独立encoder_c) → s_l/v/a, c_l/v/a [46,B,50]
  │
  L3 VICReg解耦约束(★新) → vicreg_loss (方差+协方差+不变性)
  │
  L4 重构验证(保持) → decoder(s+c) → recon, s_r
  │
  L5 交错精炼(★新, 核心) → GatedCrossAttn → refine_gate → s', c'
  │
  L6 OT分布对齐(★新) → Sinkhorn(c'_l, c'_v, c'_a) → ot_loss
  │
  L7 c特征增强(保持) → align_c → self_attn → c_fusion[B,150] → logits_c
  │
  L8 LFA模态预测(用s') → trans_l_with_a/v + mem → logits_l/v/a_high
  │
  L9 质量门控融合(★新) → QualityGate(4路) → fused[B,200]
  │
  L10 预测头(保持) → proj1→proj2→LN→out_layer → output_logit[B,1]
```

## 输出字典 (与训练循环完全兼容)

```python
{
    # 任务预测 (5个)
    'output_logit', 'logits_l_hetero', 'logits_v_hetero', 
    'logits_a_hetero', 'logits_c',
    # 解耦特征 (9个)
    's_l/v/a', 'c_l/v/a', 's_l/v/a_r',
    # 重构 (6个)  
    'recon_l/v/a', 'origin_l/v/a',
    # 对齐兼容 (3个)
    'c_l/v/a_sim',
    # 新增损失 (2个)
    'vicreg_loss', 'ot_loss',
    # 门控 (1个)
    'gates'
}
```

## 关键设计决策

| 决策 | 选择 | 理由 |
|------|------|------|
| encoder_c | 3个独立(layers=2) | 768/5/20→50 信息密度差异大 |
| MI估计器 | 全部删除 | batch=16下MINE估计不稳定 |
| Token对齐 | 融入RefinementLayer | 避免解耦后无效修改 |
| CausalGate反事实 | 简化为QualityGate | 减参+去噪声 |
| grad_clip | 保持clip_grad_value_(0.6) | 符合铁律norm≥5.0 |

## 超参数配置

```json
{
  "use_cmda_net": true,
  "vicreg_lambda_var": 25.0,
  "vicreg_lambda_cov": 1.0,
  "vicreg_lambda_inv": 1.0,
  "ot_epsilon": 1.0,
  "ot_niter": 3,
  "num_refine_layers": 2,
  "gate_dim": 32
}
```

## 文件变更清单

| 文件 | 操作 | 说明 |
|------|------|------|
| `trains/singleTask/model/cmda_modules.py` | 新建 | VICReg/GatedCrossAttn/RefinementLayer/OTAlignment/QualityGateFusion |
| `trains/singleTask/model/DLF.py` | 重写 | forward()重构为10层交错精炼架构 |
| `trains/singleTask/DLF.py` | 修改 | 损失函数替换为VICReg+OT |
| `config/config.json` | 修改 | 新增CMDA-Net配置项 |
