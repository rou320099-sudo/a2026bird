# DLF_IDR 项目技术文档

> **最后更新**: 2026-05-14
> **当前版本**: IDR V6 (逐模态监督, 已训练验证)
> **最新结果**: V6 SWA acc_7=40.09, acc_2=81.71, Corr=76.23 — 单模型峰值不如V5 E32

---

## 1. 项目概述

DLF_IDR 是一个多模态情感分析（Multimodal Sentiment Analysis, MSA）项目，任务是对视频片段中的情感强度进行回归预测。输入为文本（text）、音频（audio）、视觉（video）三种模态的序列特征，输出为 [-3, 3] 范围内的情感分数。

当前版本（IDR V3）采用 **Interact-Decompose-Fuse** 三阶段架构：先让模态间充分交互，再将交互后的表示分解为"模态特有"和"模态共享"两部分，最后通过双向交叉注意力融合进行预测。

**当前最佳结果（MOSI 数据集）**:

| 版本 | acc_7 | acc_5 | acc_2 | F1 | Corr | MAE | 说明 |
|------|-------|-------|-------|-----|------|-----|------|
| V3 SWA (broken Mixup, ls=0.1) | **43.00** | **49.27** | 82.77 | 82.79 | 76.35 | **80.28** | IDR旧最佳SWA |
| V3.1 SWA (recon+ls=0.05) | 38.78 | 43.15 | 84.45 | 84.46 | 77.10 | 81.56 | Corr旧最佳SWA |
| **V5 E32 (单模型)** | **43.29** | **49.27** | **84.30** | **84.34** | **77.62** | **80.21** | **IDR历史最优单epoch** |
| V5 SWA (等权修复后) | 37.61 | 43.15 | 83.54 | 83.58 | 76.37 | 84.82 | 从E5起含差epoch |
| **V6 SWA** | **40.09** | **46.79** | 81.71 | 81.75 | 76.23 | 84.04 | SWA修复(E10起), 逐模态监督回退 |
| V6 E22 (最佳单epoch) | 40.52 | — | 84.76 | — | 76.18 | 79.69 | acc_2略胜V5, 但acc_7/Corr不及 |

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

### 3.1 整体数据流 (V6)

```
输入: text[B,50,768]  audio[B,50,5]  video[B,50,20]
        │                  │                │
        ▼                  ▼                ▼
┌─────────────────── L1: 特征提取 ───────────────────┐
│  BERT(text) + Conv1d投影 → [S,B,D]×3              │
│  text: 768→50  audio: 5→50  video: 20→50           │
└─────────────────────┬─────────────────────────────┘
                      │ h_l, h_v, h_a [46,B,50]
                      ▼
┌─────────────── L2: 语言引导交互 ──────────────────┐
│  l-self + v←l + a←l + 共享FFN (1层)               │
│  归纳偏置: 语言是情感分析的主导模态                │
└─────────────────────┬─────────────────────────────┘
                      │ h_l', h_v', h_a'
                      ▼
┌─────── V6: Modality Dropout (仅训练) ────────────┐
│  随机丢弃 A/V (p=0.1), L(文本)始终保留            │
└─────────────────────┬─────────────────────────────┘
                      ▼
┌─────── Mixup 正则 (仅训练) ──────────────────────┐
│  Broken Mixup: λ·h_i + (1-λ)·h_j (不混标签)       │
└─────────────────────┬─────────────────────────────┘
                      │
                      ▼
┌─────────────── L3: 残差分解 ─────────────────────┐
│  SharedExtractor: 跨模态注意力提取 c               │
│  标量Gate: σ(gate_raw) → gate (≈0.27)            │
│  s = h - gate·c (无LayerNorm, 等权恒等)           │
└────┬────────────┬────────────┬───────────────────┘
     │ s_l        │ s_v        │ s_a        │ c
     ▼            ▼            ▼            ▼
┌───────── L4: 迭代精炼 (默认跳过) ─────────────────┐
└────┬────────────┬────────────┬───────────────────┘
     │            │            │            │
     ▼            ▼            ▼            ▼
┌────────────────── L5: 门控融合 (V6) ─────────────┐
│  1. 注意力池化: [S,B,D] → [B,D]×4                │
│  2. s↔c 标量门控信息交换                         │
│  3. 融合: cat(s_enriched×3, c_enriched) → MLP→output│
│  4. c辅助: c_enriched → logits_c                 │
│  5. s辅助: s_cat → logits_s                      │
│  6. V6新增: s_l→logits_l, s_v→logits_v, s_a→logits_a│
│     ↑ 逐模态特有预测 — 每个s流独立梯度信号        │
└──────────────────────────────────────────────────┘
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

#### L2: 语言引导交互（LanguageGuidedInteraction, V5 B2）

```
h_l, h_v, h_a [S,B,D]
        │
  1. l-self: MHA(l, l, l) + 残差+LN        ← 语言自精炼
  2. v←l: MHA(v, l, l) + 残差+LN           ← 视觉被语言引导
  3. a←l: MHA(a, l, l) + 残差+LN           ← 音频被语言引导
  4. 共享FFN(D→2D→D, GELU) + 残差+LN (3路共用)
```

**设计理由**:
- 语言主导情感的归纳偏置: l-self精炼 + 非语言模态被语言引导，编码"语言是情感分析主导模态"
- 共享FFN: 3模态共用1个FFN，减少~20K参数，增强泛化
- 1层交互: 2层会过拟合（V4已验证）
- vs V3全交叉注意力: 参数更少 + 更强归纳偏置 → Corr +0.8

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

#### L3: 残差分解（ResidualDecomposition, V5 B1 标量gate）

**Step A — 提取共享表示 c**:
```
shared_query = (h_l + h_v + h_a) / 3  →  Linear投影
KV = cat([h_l, h_v, h_a])             →  跨模态注意力
c = MHA(Q=shared_query, KV=combined)  →  残差+LN → FFN+LN
```

**Step B — 标量Gate分解 (V5→V6保持不变)**:
```
gate_m = σ(gate_raw_m)    (gate_raw_m 初始=-1.0 → gate≈0.27)
s_m = h_m - gate_m · c    (无LayerNorm, 保留等权恒等)
```

**设计理由**:
- 标量Gate: 3个可学习Parameter替代V3的15K参数逐元素gate，梯度路径更直接
- 无LayerNorm: `gate·c + s = gate·c + (h - gate·c) = h` 恒等式天然成立，无需recon_loss
- bias=-1.0: sigmoid(-1.0)≈0.27，初始偏向"特有"
- **V6关键补充**: 逐模态预测头给每个s流直接任务梯度，防止"gate几乎不动+s衰减"

#### L4: 迭代精炼（IterativeRefinement，V3 默认禁用）

num_iters=0，整层跳过。设计上支持 s 特征的语言引导增强 + c 自注意力增强 + 重新分解，但 V3 实验发现增加迭代层会加剧过拟合且不带来指标提升。

#### L5: 门控融合（GatedFusion, V5 B3 + V6 逐模态预测）

```
1. 注意力池化: [S,B,D] → [B,D]  (4路独立: s_l, s_v, s_a, c)
   scores = Linear(x), weights = softmax(scores, dim=0)
   pooled = Σ(weights × x)

2. s↔c 标量门控信息交换 (4个标量gate, ~31K → 无MHA):
   s_m_enriched = s_m + σ(Linear(cat(s_m, c))) ⊙ c    (3路)
   c_enriched = c + σ(Linear(cat(c, mean(s)))) ⊙ mean(s)

3. 主预测: cat(s_enriched×3, c_enriched) [B,4D]
   → Linear(4D→2D) → GELU → Dropout(0.5) → LN → Linear(2D→1) → output

4. c辅助: c_enriched → D→D → GELU → D→1 → logits_c
5. s辅助: cat(s_enriched×3) → 3D→D → GELU → D→1 → logits_s
6. V6逐模态特有预测:
   s_l_enriched → D→D/2→GELU→D/2→1 → logits_l  (文本特有)
   s_v_enriched → D→D/2→GELU→D/2→1 → logits_v  (视觉特有)
   s_a_enriched → D→D/2→GELU→D/2→1 → logits_a  (音频特有)
```

**设计理由**:
- 标量门控替代MHA: 4个MHA(71K)→4个标量gate(31K)，减少56%参数，泛化更好
- V6逐模态预测头: 每个s流有独立的 `D→D/2→1` 预测路径，直接L1监督
  - 防止s衰减: 每个s必须保留任务相关信息才能预测正确
  - 轻量: 3个预测头仅增3.9K参数
  - 与c_aux/s_aux互补: c和s辅助预测保留宏观约束

---

## 4. 训练策略

### 4.1 损失函数

```
L_total = L_task + orth_weight × L_orth

L_task = 2.0 × L1(output, labels)
       + 0.3 × L1(logits_c, labels) + 0.2 × L1(logits_s, labels)
       + 0.3 × (L1(logits_l, labels) + L1(logits_v, labels) + L1(logits_a, labels))

L_orth = (|cos(s_l, c)| + |cos(s_v, c)| + |cos(s_a, c)|) / 3
```

- **Label Smoothing L1 Loss**: `target = target × (1 - smoothing)`, smoothing=0.1
- **正交正则渐进式**: 前3个 epoch 不使用，之后线性增长到0.1
- **|cos| 替代 cos²**: 正确惩罚所有方向的相关
- **V6 逐模态特有损失**: 每个s流独立L1监督，权重0.3（与c_aux同级），防止s衰减
- **recon_loss 已移除 (V5起)**: 标量gate+无LayerNorm后gate·c+s≡h恒成立，无需约束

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

- 从 E10 开始，对后续每个 epoch 的模型权重做**等权平均**
- `swa_p = (swa_p × (n-1) + model_p) / n`
- 训练结束时用 SWA 模型做**唯一**最终测试

**理由**: 
- 等权平均（非EMA）: EMA decay=0.99实验证明权重和仅~0.245未归一化，导致SWA崩溃至acc_7=20.12
- E10起始: E5-E9模型质量太差，包含它们会拖累SWA平均
- 单一SWA-TEST输出: 匹配原始DLF的简洁设计

### 4.5 Early Stopping

- 指标: **Corr (Pearson)**，越大越好
- Patience: 8 个 epoch
- min_delta: 1e-4
- 训练结束时仅做 SWA-TEST 一次测试

**理由**: 与原始DLF一致，单KeyEval追踪，简洁可靠。验证集仅229样本，VAL-Corr噪声大但SWA天然平滑此噪声。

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

**1. 残差分解范式可能根本上不适用于MOSI**

V2→V6六轮迭代，gate始终冻结(0.269→0.280仅变化0.011, 32epoch)。V6的逐模态监督直接给s流梯度信号仍未能驱动gate学习。
根因: MOSI数据集上跨模态相关性极高(h_l≈h_v≈h_a), s和c没有足够的差异信号让gate学习有意义的分解。
→ **V7应考虑放弃分解范式，回归V1 LFA融合路径**。

**2. s特征范数持续衰减 -23.9% (V6末)**

s = h - 0.28×c, gate固定后c随训练增强→s范数自然缩小。V6的逐模态预测头未能逆转这一趋势。
这是残差分解的结构性后果，无法通过增加监督解决。

**3. Gate值几乎不动 (0.278→0.280, 32epoch), 无模态差异**

3个gate值完全相同(l=v=a≈0.28)，模型未学到模态特异性。逐模态监督未能驱动gate分化。

**4. 迭代精炼层仍无法启用**

V2/V4中精炼导致过拟合，V5/V6仍默认禁用(num_iters=0)。

### 7.2 训练策略层面

**4. 训练指标无法真实反映学习进度**

Broken Mixup 导致训练acc_7系统性偏低(混合特征 vs 原始标签)，只能靠VAL/TEST判断学习状况。

**5. VAL-TEST相关性弱**

MOSI验证集仅229样本，E24 VAL-Corr最优(0.7897)但TEST-Corr仅0.7594，E32 VAL稍低(0.7888)但TEST更好(0.7762)。SWA对此有天然平滑作用。

### 7.3 性能层面

**6. 全面未超过 DLF 原版 V1**

| 指标 | V1 (原版) | V5 E32 (最佳单模型) | V6 SWA | 最佳vs V1 |
|------|----------|-------------------|--------|----------|
| acc_7 | **47.08** | 43.29 | 40.09 | -3.79 |
| acc_2 | **85.06** | 84.30 | 81.71 | -0.76 |
| Corr | **78.14** | 77.62 | 76.23 | -0.52 |
| MAE | **73.08** | 80.21 | 84.04 | +7.13 |

V6验证: 逐模态监督+ModDrop+SWA E10修复未带来整体提升。需从根本上反思IDR架构路径。

### 7.4 工程层面

**7. 仅在 MOSI 单数据集验证**: 所有实验仅在 MOSI (1284训练样本)，未在 MOSEI (16326样本) 验证。

**8. 单种子实验**: 多数实验仅用种子1111运行一次，未做多种子平均。

---

## 8. 从历史迭代中学到的教训

### 完整迭代历程 (CMDA-Net → V2 → V3 → V4 → V3.1 → V5 → V6)

| 迭代 | 核心思路 | 结果 | 关键教训 |
|------|---------|------|---------|
| CMDA-Net | 10层+VICReg+OT+QualityGate | acc_2=83.54, Corr=72.75 | 辅助损失不能主导任务 |
| IDR V2 | 三元子空间(c+p+s) | acc_2=82.16, Corr=74.16 | Gate会卡死；融合>分解 |
| IDR V3 | 精简+分离投影Gate+双向融合 | acc_2=82.77, Corr=76.35 | Gate修复；s衰减是新瓶颈 |
| IDR V4 | LFA语言引导+2层交互 | acc_2=81.10, Corr=73.96 | 复杂度↑≠泛化↑ |
| IDR V3.1 | recon_loss+弱正则 | acc_2=84.45, Corr=77.10 | acc_7与Corr正则权衡 |
| **IDR V5** | **标量gate+语言引导交互+门控融合** | **E32: acc_2=84.30, Corr=77.62** | **架构精简有效；SWA-EMA崩溃** |
| **IDR V6** | **+逐模态预测+ModDrop+SWA修复** | **SWA: acc_7=40.09, Corr=76.23** | **SWA提升但逐模态监督回退；gate仍冻结** |

**核心教训汇总**:
1. 辅助损失不能超过 task loss，否则优化方向偏离
2. 增加模型复杂度≠提升泛化——MOSI小数据集尤其如此
3. Gate/融合模块需要足够的梯度信号，否则卡死
4. 结构性正交（残差分解）比损失约束正交（VICReg/OT）更稳定
5. VAL指标提升≠TEST指标提升，小验证集选择不可靠
6. Broken Mixup等对抗训练式正则比标准Mixup更适合小数据集
7. **s特征必须有直接的任务梯度** — orth_loss/合并logits_s不够，需逐模态预测头
8. **标量gate参数少但梯度信号弱** — gate几乎不动(0.269→0.280)，需更强驱动
9. **SWA-EMA(decay=0.99)是灾难** — 需等权平均+合适起始epoch
10. **架构精简>架构膨胀** — V5减36K参数反而提升Corr+1.27

---

## 9. 配置参数速查

### DLF_IDR MOSI 配置 (V6)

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
  "idr_modality_dropout": 0.1
}
```

> V6新增: `idr_modality_dropout: 0.1` (训练时A/V丢弃概率)
> V6移除: `idr_swa_decay` (EMA) → 等权平均, `idr_recon_weight` → recon_loss恒为0已移除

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
