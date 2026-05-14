# DLF_IDR 项目技术文档

> **最后更新**: 2026-05-13
> **当前版本**: IDR V3 (Interact-Decompose-Refuse), 最新实验V3.1
> **基于**: AAAI 2025 DLF 框架

---

## 1. 项目概述

DLF_IDR 是一个多模态情感分析（Multimodal Sentiment Analysis, MSA）项目，任务是对视频片段中的情感强度进行回归预测。输入为文本（text）、音频（audio）、视觉（video）三种模态的序列特征，输出为 [-3, 3] 范围内的情感分数。

当前版本（IDR V3）采用 **Interact-Decompose-Fuse** 三阶段架构：先让模态间充分交互，再将交互后的表示分解为"模态特有"和"模态共享"两部分，最后通过双向交叉注意力融合进行预测。

**当前最佳结果（MOSI 数据集，SWA）**:

| 版本 | acc_7 | acc_5 | acc_2 | F1 | Corr | MAE |
|------|-------|-------|-------|-----|------|-----|
| V3 (broken Mixup, ls=0.1) | **43.00** | **49.27** | 82.77 | 82.79 | 76.35 | **80.28** |
| V3.1 (recon+ls=0.05+dropout=0.3) | 38.78 | 43.15 | **84.45** | **84.46** | **77.10** | 81.56 |

> V3 在 acc_7/acc_5 上最优，V3.1 在 acc_2/F1/Corr 上最优。两者存在正则强度权衡。

**对比基线（DLF 原论文 V1）**:

| acc_7 | acc_5 | acc_2 | F1 | Corr | MAE |
|-------|-------|-------|-----|------|-----|
| 47.08 | 52.33 | 85.06 | 85.04 | 78.14 | 73.08 |

### 改进方案规范

**提出任何改进方案时，必须同时报告各评价指标的预期提升幅度**，格式如下：

| 改进项 | acc_7 | acc_5 | acc_2 | F1 | Corr | MAE | 理由 |
|--------|-------|-------|-------|-----|------|-----|------|
| 改进A | +X | +Y | +Z | ... | ... | ... | 简要理由 |

预期应基于历史实验数据、模块参数变化量、或已知瓶颈的修复程度进行估算。实施后与实际结果对比，累积预测校准经验。

### 项目目标

**相比 DLF 原版 V1 各项指标提升 2 个百分点**（MAE 降低 2 个百分点）:

| 指标 | DLF 原版 V1 | 目标值 | V3 SWA (acc_7最优) | V3.1 SWA (Corr最优) | 差距(V3) |
|------|------------|--------|-------------------|-------------------|---------|
| acc_7 | 47.08 | **49.08** | 43.00 | 38.78 | -6.08 |
| acc_5 | 52.33 | **54.33** | 49.27 | 43.15 | -5.06 |
| acc_2 | 85.06 | **87.06** | 82.77 | 84.45 | -4.29 |
| F1 | 85.04 | **87.04** | 82.79 | 84.46 | -4.25 |
| Corr | 78.14 | **80.14** | 76.35 | 77.10 | -3.79 |
| MAE | 73.08 | **71.08** | 80.28 | 81.56 | +9.20 (需降) |

---

## 2. 项目结构

```
DLF/
├── train.py                          # 训练入口
├── test.py                           # 测试入口
├── run.py                            # 主运行逻辑（配置加载、种子循环、结果保存）
├── config.py                         # 配置读取与合并
├── data_loader.py                    # 数据加载（pickle → DataLoader）
├── config/
│   └── config.json                   # 全局配置（数据集参数 + 模型参数）
├── trains/
│   ├── ATIO.py                       # 训练器注册表（model_name → Trainer）
│   ├── singleTask/
│   │   ├── DLF_idr.py                # 训练循环（损失、优化器、SWA、early stop）
│   │   └── model/
│   │       ├── DLF_idr.py            # 主模型类（DLF_IDR, 前向传播编排）
│   │       ├── idr_modules.py        # 核心模块（5个类 + 1个函数）
│   │       └── __init__.py           # 导出
│   ├── subNets/
│   │   ├── BertTextEncoder.py        # BERT 文本编码器封装
│   │   ├── AlignNets.py              # 对齐子网络
│   │   └── transformers_encoder/     # 自定义 Transformer 编码器
│   └── utils/
│       ├── metricsTop.py             # 评估指标（acc_7/5/3/2, F1, Corr, MAE）
│       └── functions.py              # 工具函数
├── dataset/                          # 数据集目录
├── pt/                               # 模型权重保存
├── result/                           # 结果CSV
├── log/                              # 训练日志
└── progress_new.md                   # 实验记录
```

---

## 3. 框架架构

### 3.1 整体数据流

```
输入: text[B,50,768]  audio[B,50,5]  video[B,50,20]
        │                  │                │
        ▼                  ▼                ▼
┌─────────────────── L1: 特征提取 ───────────────────┐
│  BERT(text) + Conv1d投影 → [S,B,D]×3              │
│  text: 768→50  audio: 5→50  video: 20→50           │
└─────────────────────┬─────────────────────────────┘
                      │ h_l, h_v, h_a [50,B,50]
                      ▼
┌─────────────────── L2: 跨模态交互 ─────────────────┐
│  全交叉注意力 (1层): 3模态拼接 → MHA → 残差+LN     │
│  + 独立FFN(每模态) + 残差+LN                       │
└─────────────────────┬─────────────────────────────┘
                      │ h_l', h_v', h_a' [50,B,50]
                      ▼
┌───────────── Mixup 正则 (仅训练) ─────────────────┐
│  Broken Mixup: λ·h_i + (1-λ)·h_j (不混标签)       │
└─────────────────────┬─────────────────────────────┘
                      │ h_l'', h_v'', h_a''
                      ▼
┌─────────────────── L3: 残差分解 ───────────────────┐
│  SharedExtractor: 跨模态注意力提取 c               │
│  分离投影Gate: σ(W_h·h + W_c·c + bias) → gate     │
│  s = h - gate ⊙ c (残差 = 原始 - 共享)            │
│  bias=-1.0 → sigmoid≈0.27, 初始偏向"特有"         │
└────┬────────────┬────────────┬────────────────────┘
     │ s_l        │ s_v        │ s_a        │ c
     ▼            ▼            ▼            ▼
┌────────── L4: 迭代精炼 (V3: 默认跳过) ─────────────┐
│  num_iters=0, 直接跳过                             │
└────┬────────────┬────────────┬────────────────────┘
     │ s_l        │ s_v        │ s_a        │ c
     ▼            ▼            ▼            ▼
┌─────────────────── L5: 交叉注意力融合 ──────────────┐
│  1. 注意力池化: [S,B,D] → [B,D]×4                  │
│  2. s→c 交叉注意力: s_m 从 c 获取共享上下文 (3路)  │
│  3. c→s 交叉注意力: c 从 s 获取特有细节 (1路)      │
│  4. cat(s_enh×3, c_enh) → MLP → output [B,1]      │
│  5. 辅助预测: c→logits_c, s→logits_s              │
└────────────────────────────────────────────────────┘
```

### 3.2 各层详解

#### L1: 特征提取

| 模态 | 原始维度 | 投影方式 | 输出维度 |
|------|---------|---------|---------|
| Text | 768 | BERT微调 + Dropout(0.3) + Conv1d(k=5) | 50 |
| Audio | 5 | Conv1d(k=5, bias=False) | 50 |
| Video | 20 | Conv1d(k=5, bias=False) | 50 |

**设计理由**:
- BERT 微调（冻结前9层 + embeddings，微调后3层）: 保留预训练语义的同时允许任务适应
- Conv1d 投影: 将异构维度统一到 D=50，kernel_size=5 覆盖约5个时间步的局部上下文
- Audio/Video 的 Conv1d 不设 bias: 后续有 LayerNorm，bias 冗余

#### L2: 跨模态交互（CrossModalInteraction）

```
h_l, h_v, h_a [S,B,D]
        │
  cat([h_l, h_v, h_a], dim=0) → [3S, B, D]
        │
  MultiheadAttention(Q=K=V=combined) → [3S, B, D]
        │
  拆分 + 残差连接 + LayerNorm → h_l', h_v', h_a'
        │
  每模态独立FFN(D→2D→D, GELU) + 残差 + LayerNorm
```

**设计理由**:
- 全交叉注意力（3模态拼接后 self-attention）: 每个时间步可 attend 到所有模态的所有 token，实现充分的信息交换
- 1层交互: V2 用2层时严重过拟合，减为1层后过拟合缓解；参数量从588K降至330K
- 独立 FFN: 各模态交互后需要独立处理各自的信息，共享 FFN 会导致表达能力下降（V4 实验已验证）

#### Mixup 正则（仅训练时启用）

```
λ ~ Beta(0.2, 0.2), perm = random permutation
h_m = λ·h_m + (1-λ)·h_m[perm]  (3路特征分别混合)
```

**设计理由**:
- Broken Mixup（不混合标签）: 实验证明比标准 Mixup 效果更好（acc_7: 43.00 vs 36.59）
- 等价于对抗训练: 模型必须从被扰动的特征中预测正确标签，强迫学习更鲁棒的表示
- 放在 L2 之后、L3 之前: 交互后的特征已有跨模态信息，对此做扰动正则化效果更直接
- 副作用: 训练指标系统性偏低（混合预测 vs 原始标签），但 eval 时 Mixup 关闭，不影响评估

#### L3: 残差分解（ResidualDecomposition）

**Step A — 提取共享表示 c**:
```
shared_query = (h_l + h_v + h_a) / 3  →  Linear投影
KV = cat([h_l, h_v, h_a])             →  跨模态注意力
c = MHA(Q=shared_query, KV=combined)  →  残差+LN → FFN+LN
```

**Step B — 分离投影 Gate 分解**:
```
gate_m = σ(W_h_m · h_m + W_c_m · c + bias_m)   (bias初始化=-1.0)
s_m = LayerNorm(h_m - gate_m ⊙ c)
```

**设计理由**:
- 共享提取器用"3路均值作 Query": 简单高效，避免引入额外参数
- 分离投影 Gate（`W_h·h + W_c·c + bias`）: V2 用 `Linear(cat([h,c]))` 导致 Gate 梯度信号弱而卡死；分离投影让 h 和 c 各有独立梯度路径，Gate 值稳定不再卡死
- bias=-1.0: sigmoid(-1.0)≈0.27，初始偏向"特有"（gate 小 → 减去的 c 少 → 保留更多独有信息），防止训练初期 s 被过度抽取
- 残差分解天然正交: `s = h - gate·c`，s 是 h 中未被 c 解释的部分，结构性保证 s 和 c 不重叠
- 每模态独立 bias: 允许不同模态有不同的共享-特有平衡

#### L4: 迭代精炼（IterativeRefinement，V3 默认禁用）

num_iters=0，整层跳过。设计上支持 s 特征的语言引导增强 + c 自注意力增强 + 重新分解，但 V3 实验发现增加迭代层会加剧过拟合且不带来指标提升。

#### L5: 交叉注意力融合（CrossAttentionFusion）

```
1. 注意力池化: [S,B,D] → [B,D]  (4路独立: s_l, s_v, s_a, c)
   scores = Linear(x), weights = softmax(scores, dim=0)
   pooled = Σ(weights × x)

2. s→c 交叉注意力 (3路 MHA, heads=5):
   Q = s_m_pooled [1,B,D],  KV = c_pooled [1,B,D]
   s_m_enhanced = LN(s_m + MHA(Q=s_m, KV=c))

3. c→s 交叉注意力 (1路 MHA, heads=5):
   Q = c_pooled [1,B,D],  KV = cat([s_l, s_v, s_a]) [3,B,D]
   c_enhanced = LN(c + MHA(Q=c, KV=s))

4. 主预测: cat(s_enh_l, s_enh_v, s_enh_a, c_enh) [B,4D]
   → Linear(4D→2D) → GELU → Dropout(0.5) → LN → Linear(2D→1) → output

5. c辅助: c_enh → Linear(D→D) → GELU → Linear(D→1) → logits_c
6. s辅助: cat(s_enh×3) → Linear(3D→D) → GELU → Linear(D→1) → logits_s
```

**设计理由**:
- 注意力池化（非均值池化）: 不同时间步对情感贡献不同，让模型学习时间步重要性
- s→c 和 c→s 双向交叉注意力:
  - s→c: 特有信息需要共享上下文补充（如某模态缺失时，可从 c 获取跨模态信息）
  - c→s: 共享信息需要特有细节补充（共享信息过于抽象，需要特有信息丰富预测）
- 辅助预测: 对 c 和 s 分别做回归监督，防止某路特征在梯度传播中被忽略

---

## 4. 训练策略

### 4.1 损失函数

```
L_total = L_task + orth_weight × L_orth + recon_weight × L_recon

L_task = 2.0 × L1(output, labels) + 0.5 × L1(logits_c, labels) + 0.3 × L1(logits_s, labels)

L_orth = (|cos(s_l, c)| + |cos(s_v, c)| + |cos(s_a, c)|) / 3

L_recon = (MSE(gate_l·c + s_l, h_l) + MSE(gate_v·c + s_v, h_v) + MSE(gate_a·c + s_a, h_a)) / 3
```

- **Label Smoothing L1 Loss**: 回归版标签平滑，`target = target × (1 - smoothing)`
  - V3 (acc_7最优): smoothing=0.1
  - V3.1 (Corr最优): smoothing=0.05
- **正交正则渐进式**: 前3个 epoch 不使用（`orth_weight=0`），之后线性增长到0.1
- **|cos| 替代 cos²**: cos² 无法区分正相关和负相关，|cos| 正确惩罚所有方向的相关
- **重建约束(recon_loss)**: gate·c + s ≈ h，防止LayerNorm破坏分解可逆性。V3.1新增，weight=0.3，但实验表明约束力不足(recon_loss≈0.01)

### 4.2 优化器与学习率

| 参数组 | 学习率 | weight_decay |
|--------|--------|-------------|
| 其他参数 | 1e-4 | 0.05 |
| Gate 参数 (gate_h_, gate_c_, gate_bias) | 3e-5 | 0.05 |
| BERT 微调参数 | 1.5e-5 | 0.01 |

**差分学习率理由**: Gate 控制分解强度，需要更小的学习率做精细调整，防止剧烈振荡导致分解不稳定。

**调度器**: Warmup(3 epoch) + CosineDecay

### 4.3 正则化手段

| 手段 | 参数 | 作用 |
|------|------|------|
| Dropout (text) | 0.3 | BERT 输出随机丢弃 |
| Dropout (attn) | 0.3 | 注意力权重随机丢弃 |
| Dropout (output) | 0.5 (V3) / 0.3 (V3.1) | 融合层输出随机丢弃 |
| Broken Mixup | α=0.2 | 对抗训练式特征扰动 |
| Label Smoothing | 0.1 (V3) / 0.05 (V3.1) | 回归目标平滑 |
| 正交正则 | weight=0.1(渐进) | 约束 s⊥c |
| 重建约束 | weight=0.3 (V3.1新增) | gate·c + s ≈ h |
| Weight Decay | 0.05 (V3) / 0.01 (V3.1) | L2 正则 |
| Gradient Clip | 5.0 | 梯度范数裁剪 |
| BERT 冻结 | 前9层+embeddings | 防止过度微调 |

### 4.4 SWA（随机权重平均）

- 从 epoch 10 开始，对后续每个 epoch 的模型权重做指数移动平均
- `swa_p = (1 - 1/n) × swa_p + (1/n) × model_p`
- 训练结束时用 SWA 模型做最终测试

**理由**: SWA 等效于对多个 check-point 做集成，平滑了训练后期在 sharp/flat minima 间的波动，对 VAL-TEST 分布偏差更鲁棒。实验证明 SWA 一致优于单模型（V3: acc_7 43.00 vs 38.92; V3.1: acc_7 38.78 vs 36.30）。

> 注: V3.1 SWA 仅累积12个epoch权重（E10~E21），V3 累积29个（E10~E38）。SWA 效果与累积量正相关。

### 4.5 Early Stopping

- 指标: **Loss（MAE）**，越小越好
- Patience: 8 个 epoch
- min_delta: 1e-4
- 训练结束时三步测试: ①当前模型 ②加载 best 模型 ③SWA 模型

---

## 5. 核心模块选择理由

### 5.1 为什么用"残差分解"而非"独立编码器"？

| 方案 | 原理 | 优劣 |
|------|------|------|
| **独立编码器** (V1/DLF原版) | 为 c 和 s 各设独立网络，分别从原始输入提取 | 优点: 各编码器可自由学习; 缺点: s 和 c 可能不对齐，需要额外对比损失 |
| **残差分解** (V3) | 先提取 c，s = h - gate·c | 优点: 结构性正交（无需对比损失），参数更少; 缺点: s 的信息量受 gate 控制，可能衰减 |

选择残差分解的核心原因: V2 实验中独立编码器+VICReg 对比损失导致辅助损失主导训练（VICReg 贡献 2.21 ≈ task loss 2.46），模型在满足约束而非优化任务。残差分解通过结构性保证正交，不需要额外损失约束。

### 5.2 为什么用"全交叉注意力"交互？

三种主流交互方案:

| 方案 | 做法 | 参数量 | 信息量 |
|------|------|--------|--------|
| **全交叉注意力** | 3模态拼接后 self-attention | 中等 | 最高（每token可见所有模态） |
| 双向交叉注意力 | 两两交叉(3对×2方向=6路MHA) | 最多 | 高 |
| 语言引导 | 只做 v→l, a→l | 最少 | 中等（缺少非语言交互） |

选择全交叉注意力: 参数适中、信息最充分。1层足以（2层会过拟合）。

### 5.3 为什么用"s-c 双向交叉注意力"融合？

| 方案 | 做法 | 实验结果 |
|------|------|---------|
| 拼接+MLP (V2) | cat(s_l,s_v,s_a,c) → MLP | acc_7=40.96 |
| c 调制 s (V2) | s_enh = s + sigmoid(Linear(c))·s | acc_7=40.96 |
| **s-c 双向交叉注意力** (V3) | s→c 和 c→s 双向 MHA | acc_7=43.00 |
| LFA 语言引导 (V4) | v→l, a→l 单向 + c自注意力 | acc_7=37.03 (回退) |

V4 的 LFA 虽然引入了"语言主导"的归纳偏置，但增加了模型复杂度导致泛化变差。s-c 双向交叉注意力信息流更均衡，在当前参数量下是最优选择。

### 5.4 为什么用 Broken Mixup 而非标准 Mixup？

| 方案 | 训练 acc_7 | SWA acc_7 | 分析 |
|------|-----------|-----------|------|
| **Broken Mixup** (不混标签) | 27% | **43.00** | 等价对抗训练，强正则 |
| 标准 Mixup (混标签) | 38% | 36.59 | 训练拟合好但泛化差 |

Broken Mixup 数学上"不正确"（特征混合但标签不混合），但等价于对抗训练: 模型必须从被扰动的输入中恢复正确标签，提供了比标准 Mixup 更强的正则化。代价是训练指标系统性偏低（混合预测 vs 原始标签不匹配）。

---

## 6. 评估指标

MOSI 回归任务指标:

| 指标 | 含义 | 范围 |
|------|------|------|
| acc_7 | 7类准确率 (pred和true在[-3,-2,-1,0,1,2,3]区间四舍五入后一致) | 0~100% |
| acc_5 | 5类准确率 ([-2,-1,0,1,2]) | 0~100% |
| acc_2 | 2类准确率 (非零样本正负分类) | 0~100% |
| F1 | 2类加权F1 | 0~100% |
| Corr | Pearson相关系数 | -1~1 |
| MAE | 平均绝对误差 | 0~∞ |
| Loss | 验证集L1 Loss | 0~∞ |

---

## 7. 已知的不足与问题

### 7.1 架构层面

**1. s 特征范数持续衰减**

现象: s_norm 从 E1 的 7.95 持续降至 E26 的 6.72（-15.5%）。
原因: `s = h - gate·c`，gate≈0.27，随训练 c 逐渐增强→s 逐渐缩小。
后果: L5 融合时 s 信号弱于 c，预测过度依赖共享信息，acc_7/acc_5 偏低。
尝试: V4 添加了 `L_norm = |‖s‖ - ‖h‖|` 正则，衰减从 15.5% 减缓至 7.8%，但未转化为指标提升，且整体性能回退。

**2. 跨模态交互仅1层，信息交换不够充分**

现象: V3 为防过拟合将交互从2层减至1层，但 Train Corr 在 E1 仅 0.08，收敛慢。
尝试: V4 恢复2层交互，VAL Corr 提升但 TEST 反而回退（泛化差）。
困境: 1层交互不够深，2层交互过拟合——在当前模型规模和数据量下找不到平衡点。

**3. Gate 值过于稳定，无模态差异**

现象: 3个模态的 gate 几乎相同（l≈v≈a≈0.27），未学到模态特异性。
原因: gate 投影 D→D 参数量大（6×D²=15K），gate_lr 仅 0.3×base，学习信号不足。
尝试: V4 降维 D→D//4→D，gate 值与 V3 相近，无明显改善。

**4. 迭代精炼层无法启用**

V2 中迭代精炼会导致过拟合加剧；V3 禁用后反而更好。说明分解后的 s/c 表示不够鲁棒，经不起再次精炼的扰动。

### 7.2 训练策略层面

**5. 训练指标无法真实反映学习进度**

Broken Mixup 导致训练指标系统性偏低（混合特征预测 vs 原始标签），难以判断模型是否在正常学习。只能靠 VAL/TEST 指标判断。

**6. 正则手段堆叠的交互效应不可控**

当前同时使用了: Broken Mixup + Label Smoothing + Dropout(0.5) + 正交正则 + Weight Decay。这些正则之间可能有冲突或冗余，但无法精确量化各自的贡献。V3 的 "broken Mixup + ls=0.1" 组合效果好，但 "fixed Mixup + ls=0" 组合就差很多，说明正则的边际效应高度依赖组合。

**7. Early Stop 的 Best 权重选择不可靠**

VAL 集 MOSI 仅 229 样本，指标波动大。用 Corr 选 best 时，VAL-Corr 最高点的 TEST 表现不一定最好。已改为用 Loss 选 best，但本次实验中两者选到同一个 epoch（E30），尚未验证改进效果。

### 7.3 性能层面

**8. 全面未超过 DLF 原版 V1**

| 指标 | V1 (原版) | V3 SWA (acc_7最优) | V3.1 SWA (Corr最优) | V3差距 |
|------|----------|-------------------|-------------------|---------|
| acc_7 | **47.08** | 43.00 | 38.78 | -4.08 |
| acc_2 | **85.06** | 82.77 | 84.45 | -2.29 |
| Corr | **78.14** | 76.35 | 77.10 | -1.79 |
| MAE | **73.08** | 80.28 | 81.56 | +7.20 |

IDR 架构的核心假设——"分解为特有+共享再融合能提升性能"——在实验中尚未得到验证。分解本身引入的 s 衰减问题抵消了正交性带来的收益。

**8.1 acc_7 与 Corr/acc_2 的正则强度权衡**

V3.1实验揭示了一个深层矛盾：
- **更强正则** (V3: dropout=0.5, ls=0.1) → acc_7=43.00 (离散化鲁棒), Corr=76.35 (连续预测保守)
- **更弱正则** (V3.1: dropout=0.3, ls=0.05) → acc_7=38.78 (离散化差), Corr=77.10 (连续预测更准)

降低正则让模型学到更准确的"情感方向"(Corr↑, acc_2↑)，但预测值的细粒度强度更差(acc_7↓, acc_5↓)。这说明 broken Mixup + 强正则不仅防过拟合，还迫使模型学到更鲁棒的离散化决策边界。

**8.2 recon_loss 约束力不足**

gate≈0.27 时，gate·c + s ≈ LayerNorm(h - 0.27·c + 0.27·c) ≈ LayerNorm(h) ≈ h，recon_loss天然就很小(≈0.01)。重建约束在当前gate值范围内几乎是恒等式，无法提供有效的额外梯度信号。

**9. 参数量偏多**

V3 非BERT参数约 330K，V1 仅 167K，但性能不如 V1。多出的参数主要来自 CrossModalInteraction 的独立 FFN 和 CrossAttentionFusion 的 4 路 MHA，这些增加的容量并未转化为性能。

### 7.4 工程层面

**10. 仅在 MOSI 单数据集验证**

所有实验仅在 MOSI（1284训练样本）上进行，未在 MOSEI（16326样本）上验证。MOSI 样本量小，结论可能不适用于更大规模数据集。

**11. 单种子实验**

大部分实验仅用种子 1111 运行一次，未做多种子平均。结果可能受随机性影响较大。

**12. 训练代码中 update_epochs 混淆**

`update_epochs=1` 在配置中设置，但训练循环中 `left_epochs = self.args.update_epochs` 的逻辑是"累积 N 个 batch 才更新一次"（梯度累积）。当前设为1即每个 batch 更新，但变量命名容易误导。

---

## 8. 从历史迭代中学到的教训

### CMDA-Net V3 → IDR V2 → IDR V3 → IDR V4 → 回滚到 V3 → V3.1

| 迭代 | 核心思路 | 结果 | 关键教训 |
|------|---------|------|---------|
| CMDA-Net | 10层流水线+VICReg+OT+QualityGate | acc_2=83.54, Corr=72.75 | 辅助损失不能主导任务损失；8层太深信息衰减 |
| IDR V2 | 三元子空间(c+p+s)+残差分解 | acc_2=82.16, Corr=74.16 | Gate 会卡死；融合策略比分解策略更重要 |
| IDR V3 | 精简+分离投影Gate+双向交叉融合 | acc_2=82.77, Corr=76.35 | Gate 修复生效；s 范数衰减是新瓶颈 |
| IDR V4 | LFA语言引导+2层交互+norm保持 | acc_2=81.10, Corr=73.96 | 增加模型复杂度不等于提升泛化；VAL 好不代表 TEST 好 |
| IDR V3.1 | recon_loss+ls=0.05+dropout=0.3 | acc_2=84.45, Corr=77.10 | acc_7与Corr/acc_2存在正则强度权衡；降低正则→acc_7大跌 |

**核心教训汇总**:
1. 辅助损失总和不能超过 task loss，否则优化方向偏离任务
2. 增加模型复杂度不等于提升泛化能力——在 MOSI 这种小数据集上尤其如此
3. Gate/融合模块需要足够的梯度信号，否则会卡死不动
4. 结构性正交（残差分解）比损失约束正交（VICReg/OT）更稳定，但正交性不直接等于性能
5. VAL 指标提升不等于 TEST 指标提升，小验证集上的选择不可靠
6. Broken Mixup 等对抗训练式正则比标准 Mixup 更适合小数据集场景
7. **acc_7 与 Corr/acc_2 存在正则强度权衡**：更强正则→更鲁棒离散化→acc_7↑但Corr↓，更弱正则反之
8. **recon_loss 在当前架构下约束力不足**：gate≈0.27时 gate·c + s ≈ h 近似成立，recon_loss≈0.01，几乎无贡献

---

## 9. 配置参数速查

### DLF_IDR MOSI 配置

```json
{
  "dst_feature_dim_nheads": [50, 10],
  "batch_size": 16,
  "learning_rate": 0.0001,
  "bert_learning_rate": 1.5e-05,
  "freeze_bert_layers": 9,
  "conv1d_kernel_size": 5,
  "text_dropout": 0.3,
  "attn_dropout": 0.3,
  "output_dropout": 0.5,
  "grad_clip": 5.0,
  "weight_decay": 0.05,
  "early_stop": 8,
  "idr_num_interaction_layers": 1,
  "idr_num_refine_iters": 0,
  "idr_orth_weight": 0.1,
  "idr_orth_warmup": 3,
  "idr_gate_bias": -1.0,
  "idr_mixup_alpha": 0.2,
  "idr_label_smoothing": 0.1,
  "idr_use_swa": true,
  "idr_swa_start": 10,
  "idr_recon_weight": 0.3
}
```

> 注: 以上为V3 (acc_7最优) 配置。V3.1 (Corr最优) 改动: label_smoothing=0.05, output_dropout=0.3, weight_decay=0.01。

---

## 10. 运行说明

```bash
# 训练
conda activate DLF
python train.py

# 测试（需先有训练好的权重）
python test.py

# 直接调用
python run.py --model DLF_IDR --dataset mosi --mode train
```

**注意**: 代码设置了 `TRANSFORMERS_OFFLINE=1`，需确保本地有 BERT 缓存。
