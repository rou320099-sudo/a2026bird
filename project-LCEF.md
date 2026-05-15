# LCEF: Language-Centric Enhancement Fusion

基于DLF (AAAI 2025) 语言中心解耦范式 + CMGA Forget Gate噪声过滤，替代IDR V6残差分解框架。

## 总任务目标

**相比DLF V1原版各项指标优化2个百分点:**

| 指标 | DLF V1 基线 | 目标值 | 当前最佳 | 差距 |
|------|-----------|--------|---------|------|
| acc_7 | 47.08 | ≥49.08 | 42.42 (v2 E34 TEST) | -4.66 |
| acc_2 | 85.06 | ≥87.06 | 84.15 (v1.0 E16 TEST) | -2.91 |
| Corr | 78.14 | ≥80.14 | 77.13 (v2 E10 TEST, no SWA) | -1.01 |

## 项目框架流程 (v2)

```
L1 特征提取              BERT(冻结前9层) + Conv1d投影
    text[768]→[50]  audio[5]→[50]  video[20]→[50]
                         ↓
L2 语言引导交互 (×2层)   l-self + v←l(ForgetGate) + a←l(ForgetGate) + 共享FFN
    CMGA Forget Gate: g = σ(W·[h, attn_out] + 1.0)  初始保留~73%交互
    层间 residual: h = h + layer(h)  (梯度稳定, 2层~103K)
    [Modality Dropout p=0.15]  独立随机丢弃A/V
    [Broken Mixup α=0]  关闭 (v2诊断确认过强正则)
                         ↓
L3 特征解耦 (FDM)        投影分离 Relevant(语言相关) + Irrelevant(无关噪声)
    rel_m = LayerNorm(W_rel·h_m)   eye init → rel≈h 初始成立
    irr_m = W_irr·h_m              near-zero init → irr≈0 初始
    约束: orth=|cos(rel,irr)|→0, recon=MSE(rel+irr,h)→0
                         ↓
L4 语言中心增强 (×2层)    文本自增强 + V/A被语言单向引导 + ForgetGate + 共享FFN
    l_enh = SelfAttn(l_rel) + FFN
    v_enh = CrossAttn(Q=v_rel, KV=l_rel) + ForgetGate + FFN
    a_enh = CrossAttn(Q=a_rel, KV=l_rel) + ForgetGate + FFN
    层间 residual (与L2对称, 2层~103K)
                         ↓
L5 跨注意力融合 (v2)      Cross-Attention Pooling → 标量门控 → 4路拼接 → MLP→output
    s_l_p = CrossAttn(Q=s_l, KV=concat(s_v,s_a)) + pool  语言查视觉+音频
    s_v_p = CrossAttn(Q=s_v, KV=s_l) + pool              视觉查语言
    s_a_p = CrossAttn(Q=s_a, KV=s_l) + pool              音频查语言
    s_c_p = CrossAttn(Q=s_mean, KV=concat(s_l,s_v,s_a)) + pool  共享查全模态
    s_enh = s_pool + gate·s_c_p  (标量门控,4路, ~72K)
    fused = [s_l || s_v || s_a || s_c] → MLP → output
    aux   = [s_l || s_v || s_a || s_c] → MLP → aux_output
                         ↓
    损失 = 2.5*L_main + 0.3*L_aux + orth_weight*L_orth + 0.3*L_recon
    Scheduler: ReduceLROnPlateau (Val Corr 3epoch不提升→lr×0.5)
    SWA: E15起始 等权平均, Label Smoothing: 0.05
```

## 与IDR V6的关键区别

| 方面 | IDR V6 | LCEF |
|------|--------|------|
| 分解范式 | `s = h - gate*c` (残差) | `rel/irr = W*h` (可学习投影) |
| Gate | 标量gate (3参数,冻结) | CMGA Forget Gate (element-wise) |
| 无关成分 | s必须保留用于预测 | irr主动丢弃 |
| 增强方向 | s↔c双向门控 | 语言→非语言单向引导 |
| 预测头 | 6个(main+c_aux+s_aux+l+v+a) | 2个(main+aux) |
| 参数量 | ~298K | ~492K (v2) |

## 核心创新点

1. **投影解耦替代残差分解**: 解决s=h-gate*c中c增强→s衰减(-24.1%)的结构性缺陷
2. **CMGA Forget Gate (bias=+1.0)**: 初始gate≈0.73,避免IDR标量gate冻结(0.011变化)
3. **语言中心单向增强**: 以文本为情感锚点,V/A向语言对齐
4. **移除逐模态监督**: V6教训—specific_loss≈3×main导致回退
5. **初始状态对齐**: eye init + near-zero init使rel+irr≈h天然成立

## 文件结构

```
trains/singleTask/model/idr_modules.py   # 5个LCEF模块 + 2个损失函数
trains/singleTask/model/DLF_idr.py       # LCEF顶层模型(5层组装)
trains/singleTask/model/__init__.py      # 模块导出
trains/singleTask/DLF_idr.py             # 训练循环
config/config.json                        # 配置参数 (DLF_IDR section)
test_idr.py                              # 验证脚本
```

## 实验记录

详见 `progress-LCEF.md`
