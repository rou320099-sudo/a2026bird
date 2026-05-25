# DLF 项目框架结构分析文档

## 1. 项目概述

**DLF (Disentangled-Language-Focused)** 是 AAAI 2025 论文的实现，用于多模态情感分析（Multimodal Sentiment Analysis, MSA）。该框架通过**解耦（Disentanglement）、增强（Enhancement）、融合（Fusion）**三个核心阶段处理文本、音频、视频三种模态，最终实现情感极性回归预测。

- **论文**：[Arxiv](https://arxiv.org/abs/2412.12225)
- **支持数据集**：MOSI、MOSEI
- **运行环境**：Python 3.9.13 / PyTorch 1.13.0 + CUDA 11.7 / transformers 4.33.1

---

## 2. 项目目录结构

```
DLF/
├── train.py                              # 训练入口脚本
├── test.py                               # 测试入口脚本
├── run.py                                # 核心运行逻辑 (DLF_run函数)
├── config.py                             # 配置加载器
├── data_loader.py                        # 多模态数据加载器
├── config/
│   └── config.json                       # 模型与数据集超参数配置
├── trains/
│   ├── __init__.py
│   ├── ATIO.py                           # 训练器工厂类
│   ├── singleTask/
│   │   ├── __init__.py
│   │   ├── DLF.py                        # 训练/测试流程 + 损失函数计算
│   │   ├── HingeLoss.py                  # 三元组边界损失函数
│   │   └── model/
│   │       └── DLF.py                    # ★ 核心模型架构
│   ├── subNets/
│   │   ├── BertTextEncoder.py            # BERT文本编码器
│   │   ├── AlignNets.py                  # 模态对齐网络(CTC/AvgPool/Conv1d)
│   │   └── transformers_encoder/
│   │       ├── transformer.py            # Transformer编码器
│   │       ├── multihead_attention.py    # 多头注意力机制
│   │       └── position_embedding.py     # 正弦位置编码
│   └── utils/
│       ├── functions.py                  # 工具函数
│       └── metricsTop.py                 # 评估指标计算
├── dataset/                              # 数据存放目录
├── pt/                                   # 模型保存目录
├── result/                               # 结果保存目录
└── log/                                  # 日志目录
```

---

## 3. 主要模块详解

### 3.1 数据加载模块 (`data_loader.py`)

| 组件 | 功能 |
|------|------|
| `MMDataset` | 多模态数据集类，支持 MOSI/MOSEI，加载 pickle 格式的对齐/非对齐特征 |
| `MMDataLoader` | 数据加载器工厂，创建 train/valid/test 三个 DataLoader |

**数据格式**：
- **文本**：`text_bert` (BERT编码后, 768维) 或 `text` (原始, 可变维)
- **音频**：MOSI 5维 / MOSEI 74维
- **视频**：MOSI 20维 / MOSEI 35维
- **标签**：回归标签 `regression_labels`，范围 [-3, 3]
- 每个样本包含 `raw_text`（原始文本）、`id`、以及三模态特征张量

### 3.2 文本编码模块 (`trains/subNets/BertTextEncoder.py`)

| 组件 | 功能 |
|------|------|
| `BertTextEncoder` | 基于 HuggingFace Transformers 的文本编码器，支持 BERT 和 RoBERTa |

**工作方式**：
- 输入：`(batch_size, 3, seq_len)` — 包含 `input_ids`、`attention_mask`、`token_type_ids`
- 输出：BERT 最后一层隐状态 `(batch_size, seq_len, 768)`
- 支持 `use_finetune` 开关：微调时梯度回传，否则 `torch.no_grad()` 冻结

### 3.3 模态对齐模块 (`trains/subNets/AlignNets.py`)

| 组件 | 功能 |
|------|------|
| `CTCModule` | 基于 CTC 的序列对齐，用 LSTM 预测位置映射 |
| `AlignSubNet` | 模态对齐工厂，支持 `avg_pool`/`ctc`/`conv1d` 三种对齐方式 |

> 注：DLF 模型默认使用已对齐数据 (`need_data_aligned=true`)，此模块为扩展保留。

### 3.4 Transformer 编码器 (`trains/subNets/transformers_encoder/`)

| 组件 | 功能 |
|------|------|
| `TransformerEncoder` | 多层 Transformer 编码器，支持自注意力和交叉注意力 |
| `TransformerEncoderLayer` | 单层 Transformer：多头注意力 + FFN + 残差连接 + LayerNorm |
| `MultiheadAttention` | 多头注意力实现，支持注意力掩码 |
| `SinusoidalPositionalEmbedding` | 正弦位置编码 |

**关键特性**：
- 支持 Q/K/V 独立输入的交叉注意力（用于跨模态交互）
- 采用 Pre-LN（tensor2tensor 风格）的 LayerNorm 策略
- FFN 扩展比 2x，使用 GELU 激活函数

### 3.5 核心模型架构 (`trains/singleTask/model/DLF.py`)

这是项目的**最核心模块**，包含完整的 DLF 模型。主要由以下子模块组成：

#### 3.5.1 Token 对齐模块 (`TokenAlignmentModule`)

| 参数 | 说明 |
|------|------|
| 输入 | `s_l, s_v, s_a` — 解耦后的模态特异性特征 `[seq_len, batch, embed_dim]` |
| 输出 | `aligned_v, aligned_a` — 对齐后的视觉和音频特征 |
| 功能 | 以语言为 Query，对视觉/音频 Token 做交叉注意力对齐 |

#### 3.5.2 核心语言引导交互模块 (`CoreLanguageGuidedInteractionModule`)

这是 LFA (Language-Focused Attractor) 的升级版本，用更精细的语言引导交互替代原始 LFA。

| 组件 | 功能 |
|------|------|
| `language_self_attn` | 语言自注意力，生成语言锚点 |
| `text_to_audio` | 语言→音频交叉注意力 |
| `text_to_vision` | 语言→视觉交叉注意力 |
| `text_to_nonverbal` | 语言→非言语记忆交叉注意力 |
| `relevance_gate` | 相关性门控（2个）：决定非言语信息对语言分支的增强程度 |
| `text_gate` | 文本门控：决定非言语记忆对语言分支的增强程度 |
| `branch_ffn` | FFN 分支精炼（3个）：对交互后的特征做前馈精炼 |

**工作流程**：
1. 语言自注意力 → 语言锚点 `l_anchor`
2. 计算语言-音频/视觉的相关性门控 `a_gate, v_gate`
3. 语言 Query 交叉注意力到音频/视觉 → 得到 `a_context, v_context`
4. 门控融合：`a_branch = l_anchor + nonverbal_alpha * a_gate * a_context`
5. 拼接音频+视觉上下文为非言语记忆
6. 计算 `l_gate`，语言 Query 交叉注意力到非言语记忆 → `l_branch`
7. 输出三个增强后的分支表征 + 门控值 + 注意力权重

#### 3.5.3 DLF 主模型 (`DLF`)

DLF 主模型是整个框架的核心，包含 8 大子模块：

| 序号 | 子模块 | 功能说明 |
|------|--------|----------|
| 1 | 时序卷积层 (`proj_l/a/v`) | Conv1d 将原始特征维度投影到统一维度 (dst_feature_dim=50) |
| 2 | 模态特异性编码器 (`encoder_s_l/a/v`) | Transformer 编码器，提取各模态的特异性特征 s_l/s_v/s_a |
| 3 | 模态共享编码器 (`encoder_c`) | **共享参数**的 Transformer，提取各模态的共享特征 c_l/c_v/c_a |
| 4 | 解码器 (`decoder_l/a/v`) | Conv1d 解码器，从 [s;c] 拼接重建原始特征 |
| 5 | 跨模态注意力 (`trans_l_with_a/v`, `trans_*_mem`) | LFA 模块：语言→音频、语言→视觉的交叉注意力增强 |
| 6 | 低层预测头 (`proj/out_layer_*_low`) | 模态共享特征 c_l/c_v/c_a 的独立预测 |
| 7 | 高层预测头 (`proj/out_layer_*_high`) | 模态特异性增强特征的独立预测 |
| 8 | 融合预测头 (`proj1/2`, `out_layer`) | 最终的多模态融合预测 |

### 3.6 训练逻辑模块 (`trains/singleTask/DLF.py`)

| 组件 | 功能 |
|------|------|
| `DLF` (训练器类) | 管理训练/测试流程，计算所有损失函数 |
| `LabelSmoothingL1Loss` | 带 Label Smoothing 的 L1 损失（MOSI: 0.1, MOSEI: 0.05） |
| `MSE` | 均方误差损失 |
| `HingeLoss` | 三元组边界损失（详见损失函数章节） |
| `_build_optimizer` | 差分学习率优化器（BERT 低学习率 + 部分冻结） |
| `_build_scheduler` | Warmup + CosineDecay 学习率调度器 |

### 3.7 评估指标模块 (`trains/utils/metricsTop.py`)

| 指标 | 说明 |
|------|------|
| `MAE` | 平均绝对误差 |
| `Corr` | 皮尔逊相关系数 |
| `Acc_7` | 7类准确率（[-3,3] 分7档） |
| `Acc_5` | 5类准确率（[-2,2] 分5档） |
| `Acc_2` | 二分类准确率（正/负，排除0） |
| `F1_score` | 加权 F1 分数 |

---

## 4. 数据流传播路径

下面详细描述一个样本在 DLF 模型中的前向传播过程：

```
┌─────────────────────────────────────────────────────────────────────┐
│                          输 入 阶 段                                │
│  text [batch×3×50]    audio [batch×50×5/74]   vision [batch×50×20/35]│
└───────┬──────────────────────┬─────────────────────────┬────────────┘
        │                      │                         │
        ▼                      ▼                         ▼
┌─────────────────────────────────────────────────────────────────────┐
│                   阶段1: 特征提取                                    │
│  BertTextEncoder(768维)   Conv1d proj_a(→50维)   Conv1d proj_v(→50维)│
│  Conv1d proj_l(768→50)                                               │
│  输出: proj_x_l/a/v [seq×batch×50]                                   │
└───────┬──────────────────────┬─────────────────────────┬────────────┘
        │                      │                         │
        ▼                      ▼                         ▼
┌─────────────────────────────────────────────────────────────────────┐
│                   阶段2: 解耦 Disentanglement                        │
│                                                                      │
│  ┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐  │
│  │ encoder_s_l     │    │ encoder_s_v     │    │ encoder_s_a     │  │
│  │ (特异性编码器)   │    │ (特异性编码器)   │    │ (特异性编码器)   │  │
│  │ → s_l           │    │ → s_v           │    │ → s_a           │  │
│  └─────────────────┘    └─────────────────┘    └─────────────────┘  │
│                                                                      │
│  ┌─────────────────────────────────────────────────────────────┐    │
│  │ encoder_c (共享编码器，三模态共享参数)                         │    │
│  │ → c_l, c_v, c_a                                              │    │
│  └─────────────────────────────────────────────────────────────┘    │
│                                                                      │
│  ┌─────────────────────────────────────────────────────────────┐    │
│  │ 重建路径: [s; c] → decoder_l/a/v → recon_l/v/a               │    │
│  │ 自重建验证: recon → encoder_s → s_l_r/s_v_r/s_a_r            │    │
│  └─────────────────────────────────────────────────────────────┘    │
└───────┬──────────────────────┬─────────────────────────┬────────────┘
        │                      │                         │
        ▼                      ▼                         ▼
┌─────────────────────────────────────────────────────────────────────┐
│                   阶段3: 增强 Enhancement                             │
│                                                                      │
│  ┌───────────────────────────────────────────────────────────────┐  │
│  │ LFA / CoreLFA (语言引导跨模态注意力)                           │  │
│  │ 1. 语言自注意力 → 语言锚点 l_anchor                            │  │
│  │ 2. 并行交叉注意力: l→audio, l→vision                          │  │
│  │ 3. 相关性门控融合 → a_branch, v_branch                         │  │
│  │ 4. 非言语记忆 → 语言分支 l_branch                              │  │
│  │ 输出: last_h_l, last_h_v, last_h_a                             │  │
│  └───────────────────────────────────────────────────────────────┘  │
│                                                                      │
│  ┌───────────────────────────────────────────────────────────────┐  │
│  │ 共享特征自注意力: self_attentions_c_l/v/a                     │  │
│  │ 输出: c_l_att, c_v_att, c_a_att                                │  │
│  └───────────────────────────────────────────────────────────────┘  │
│                                                                      │
│  ┌───────────────────────────────────────────────────────────────┐  │
│  │ Token对齐: s_l为Query对齐s_v/s_a                               │  │
│  │ 输出: aligned_v, aligned_a → 加权融合回原始特征                  │  │
│  └───────────────────────────────────────────────────────────────┘  │
└───────┬──────────────────────┬─────────────────────────┬────────────┘
        │                      │                         │
        ▼                      ▼                         ▼
┌─────────────────────────────────────────────────────────────────────┐
│                   阶段4: 融合 Fusion                                 │
│                                                                      │
│  1. projector + LayerNorm 投影归一化各模态特征                        │
│  2. 拼接 [last_h_l, last_h_v, last_h_a, c_fusion]                    │
│  3. FFN + 残差连接 + LayerNorm → 最终融合表征                        │
└───────────────────────────────┬─────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────────┐
│                   阶段5: 层次化预测                                    │
│                                                                      │
│  预融合预测(共享特征):                                                │
│    c_l → out_layer_l_low → logits_l_low                              │
│    c_v → out_layer_v_low → logits_v_low                              │
│    c_a → out_layer_a_low → logits_a_low                              │
│    [c_l_att; c_v_att; c_a_att] → out_layer_c → logits_c             │
│                                                                      │
│  后融合预测(增强特异性特征):                                           │
│    last_h_l → out_layer_l_high → logits_l_hetero                     │
│    last_h_v → out_layer_v_high → logits_v_hetero                     │
│    last_h_a → out_layer_a_high → logits_a_hetero                     │
│                                                                      │
│  最终预测:                                                            │
│    融合表征 → out_layer → output_logit (范围 [-3, 3])                 │
└─────────────────────────────────────────────────────────────────────┘
```

### 数据传播详细步骤

**阶段 1：特征提取**
1. 文本通过 `BertTextEncoder` 编码为 768 维隐状态
2. 三种模态分别通过 Conv1d 投影到统一维度 `d=50`
3. 转换为 `(seq_len, batch, dim)` 格式供 Transformer 使用

**阶段 2：解耦 (Disentanglement)**
4. 各模态分别通过独立的**特异性编码器** `encoder_s_*` 得到 `s_l, s_v, s_a`（模态特异性特征）
5. 各模态通过**共享参数的编码器** `encoder_c` 得到 `c_l, c_v, c_a`（模态共享特征）
6. 将 `[s; c]` 拼接后通过解码器重建原始特征 `recon_l/v/a`
7. 将重建特征再通过特异性编码器得到 `s_l_r, s_v_r, s_a_r`（自重建验证）

**阶段 3：增强 (Enhancement)**
8. **LFA 路径**（两种模式）：
   - **原始 LFA**：`s_l` 自注意力 → `s_l` 交叉注意力到 `s_a` → `s_l` 交叉注意力到 `s_v`
   - **CoreLFA 升级**：语言自注意力 → 并行交叉注意力到音频/视觉 → 门控融合 → 非言语记忆反哺语言
9. **共享特征增强**：`c_l/v/a` 分别通过自注意力 → 取最后一个时间步 → 拼接
10. **Token 对齐**：以 `s_l` 为 Query 对齐 `s_v, s_a`，加权融合回原始特征

**阶段 4：融合 (Fusion)**
11. 特异性增强特征通过 `projector + LayerNorm` 投影归一化
12. 共享融合特征通过 `projector + LayerNorm` 投影归一化
13. 拼接 `[last_h_l, last_h_v, last_h_a, c_fusion]`，维度为 `(d_l + d_a + d_v) + 3*d_l`
14. 通过 FFN + 残差连接 + LayerNorm 得到最终融合表征

**阶段 5：层次化预测**
15. **预融合预测**：从共享特征 `c_l/v/a` 独立预测 → `logits_l/v/a_low`
16. **共享融合预测**：从拼接的共享注意力特征预测 → `logits_c`
17. **后融合预测**：从 LFA 增强后的特异性特征预测 → `logits_l/v/a_high`
18. **最终预测**：从融合表征预测 → `output_logit`

---

## 5. 损失函数详解

DLF 共使用 **5 种损失函数**，总损失公式为：

$$\mathcal{L}_{DLF} = \mathcal{L}_{MSA} + \lambda_r \cdot \mathcal{L}_r + \lambda_s \cdot \mathcal{L}_s + \lambda_m \cdot \mathcal{L}_m + \lambda_o \cdot \mathcal{L}_o$$

其中默认权重为：`λ_r=0.2, λ_s=0.1, λ_m=0.02, λ_o=0.01`

### 5.1 主任务损失 L_MSA

| 项目 | 说明 |
|------|------|
| **定义** | `loss_task = loss_task_all + loss_task_c + loss_task_l_hetero + loss_task_v_hetero + loss_task_a_hetero` |
| **基础损失** | `LabelSmoothingL1Loss`（带标签平滑的 L1 Loss） |
| **标签平滑** | MOSI: 0.1, MOSEI: 0.05（训练时 target 向 0 收缩，防止过拟合） |
| **功能** | 层次化预测：5 个预测头各自计算 L1 损失，等权求和 |
| **目的** | 确保所有层次的预测都逼近真实情感值 |

5 个预测头的含义：
- `loss_task_all`：最终融合预测 `output_logit`
- `loss_task_c`：共享特征融合预测 `logits_c`
- `loss_task_l_hetero`：语言特异性预测 `logits_l_hetero`
- `loss_task_v_hetero`：视觉特异性预测 `logits_v_hetero`
- `loss_task_a_hetero`：音频特异性预测 `logits_a_hetero`

### 5.2 重建损失 L_r (Reconstruction Loss)

| 项目 | 说明 |
|------|------|
| **定义** | `loss_recon = MSE(recon_l, origin_l) + MSE(recon_v, origin_v) + MSE(recon_a, origin_a)` |
| **损失函数** | MSE (均方误差) |
| **权重** | `λ_r = 0.2` |
| **功能** | 确保从解耦特征 `[s; c]` 重建的 `recon_*` 能还原原始投影特征 `proj_x_*` |
| **目的** | 验证解耦的完整性：s（特异性）+ c（共享）应能无损重建原始特征 |

### 5.3 特异性自重建损失 L_s (Specific Self-Reconstruction Loss)

| 项目 | 说明 |
|------|------|
| **定义** | `loss_s_sr = MSE(s_l, s_l_r) + MSE(s_v, s_v_r) + MSE(s_a, s_a_r)` |
| **损失函数** | MSE (均方误差) |
| **权重** | `λ_s = 0.1` |
| **功能** | 确保特异性特征经过「解耦→重建→再编码」后的稳定性 |
| **目的** | 验证解耦的稳定性：s 经重建-再编码后应与原始 s 一致，防止信息在重建过程中丢失 |

数据流：`s → [s;c] → decoder → recon → encoder_s → s_r`，要求 `s ≈ s_r`

### 5.4 三元组边界损失 L_m (Triplet Margin / Similarity Loss)

| 项目 | 说明 |
|------|------|
| **定义** | `loss_sim = HingeLoss(ids, feats)` |
| **损失函数** | `HingeLoss`（自定义三元组边界损失） |
| **权重** | `λ_m = 0.02` |
| **输入** | 标签 `ids`（情感值）和共享特征 `c_l_sim, c_v_sim, c_a_sim` |
| **功能** | 相似情感标签的共享特征应更近，不同情感标签的应更远 |
| **目的** | 增强模态共享特征的**判别性**：同情感跨模态特征应相似，不同情感应区分 |

**HingeLoss 计算逻辑**：
1. 计算所有样本对的余弦相似度
2. 按标签分为相似对（`sim_mask`）和不相似对
3. 边界 `margin = 0.15 * |label_i - label_j|`（情感差距越大，边界越大）
4. `loss = max(0, margin - sim_cos + dif_cos)` — 相似对余弦高 + 不相似对余弦低

### 5.5 正交解耦损失 L_o (Orthogonal Disentanglement Loss)

| 项目 | 说明 |
|------|------|
| **定义** | `loss_ort = CosineEmbeddingLoss(s_l, c_l) + CosineEmbeddingLoss(s_v, c_v) + CosineEmbeddingLoss(s_a, c_a)` |
| **损失函数** | `CosineEmbeddingLoss`（余弦嵌入损失，目标标签为 -1） |
| **权重** | `λ_o = 0.01` |
| **num参数** | MOSI: 50, MOSEI: 10（reshape 时的分段数） |
| **功能** | 强制特异性特征 s 和共享特征 c 的余弦相似度趋近 -1（方向相反） |
| **目的** | 确保解耦的有效性：s 和 c 应该是**正交**的（不包含相同信息），实现信息的有效分离 |

### 损失函数汇总表

| 损失 | 符号 | 函数 | 权重 | 监督目标 | 核心作用 |
|------|------|------|------|----------|----------|
| 主任务损失 | L_MSA | LabelSmoothingL1 | 1.0 | 情感值预测精度 | 保证预测质量 |
| 重建损失 | L_r | MSE | 0.2 | recon ≈ origin | 验证解耦完整性 |
| 特异性自重建损失 | L_s | MSE | 0.1 | s ≈ s_r | 验证解耦稳定性 |
| 三元组边界损失 | L_m | HingeLoss | 0.02 | 同标签共享特征相近 | 增强判别性 |
| 正交解耦损失 | L_o | CosineEmbeddingLoss | 0.01 | s ⊥ c | 保证解耦正交性 |

---

## 6. 训练策略

### 6.1 差分学习率
- **非 BERT 参数**：`lr = 0.0001`
- **BERT 参数**：`lr = 1.5e-5 ~ 2e-5`
- **BERT 冻结策略**：冻结前 8~9 层 + embeddings

### 6.2 学习率调度
- **Warmup + CosineDecay**：MOSI warmup 3 epochs, MOSEI warmup 2 epochs
- 余弦衰减到 0.01

### 6.3 其他训练技巧
- **EMA 权重平滑**：`decay = 0.999`
- **梯度裁剪**：`clip_value = 0.5 ~ 0.6`
- **累积更新**：`update_epochs = 5`（5 个 batch 累积梯度后更新）
- **早停**：`patience = 5 ~ 7`
- **权重衰减**：`weight_decay = 0.01`

---

## 7. 关键设计理念

1. **解耦 (Disentanglement)**：将每个模态的特征分解为特异性（s）和共享（c）两部分，通过正交损失确保信息不冗余
2. **语言聚焦 (Language-Focused)**：以语言模态为主导，通过 LFA/CoreLFA 让音频和视觉信息增强语言表征
3. **层次化预测 (Hierarchical Predictions)**：利用预融合（共享特征）和后融合（增强特征）的多个预测头，多尺度监督
4. **重建验证 (Reconstruction)**：通过重建损失和自重建损失确保解耦过程无信息丢失
5. **判别性增强 (Discriminative)**：通过三元组损失确保共享特征具有情感判别力
