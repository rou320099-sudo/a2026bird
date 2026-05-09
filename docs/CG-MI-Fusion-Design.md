# CG-MI-Fusion 融合框架设计文档

> **设计日期**: 2026年5月9日
> **目标**: 使DLF项目实验结果显著提升（Acc-2 ≥87%, Corr ≥80%）
> **状态**: 已审批，待实现

---

## 一、设计概述

### 1.1 核心创新

CG-MI-Fusion (Causal-Gated-MI Fusion) 综合借鉴4篇高影响力论文的核心思想：

| 创新点 | 来源论文 | 期刊/年份 |
|--------|----------|-----------|
| MI解耦增强 | MIMRL | IEEE TAffC 2025 |
| Token级对齐 | FMFN | ESWA 2025 |
| 动态门控 | MSG | IEEE TMM 2024 |
| 因果注意力 | AtCAF | Information Fusion 2025 (IF=18) |

### 1.2 预期效果

| 指标 | DLF原结果 | 目标值 | 提升幅度 |
|------|-----------|--------|----------|
| Acc-2 | 85.06% | ≥87% | +2% |
| Corr | 78.14% | ≥80% | +2% |
| Acc-7 | 47.08% | ≥49% | +2% |

---

## 二、整体架构

### 2.1 四层架构图

```
┌──────────────────────────────────────────────────────────────┐
│                    CG-MI-Fusion 整体架构                      │
├──────────────────────────────────────────────────────────────┤
│                                                              │
│  输入: 预提取特征 (text_bert, audio, vision)                  │
│                                                              │
│  ┌────────────────────────────────────────────────────┐    │
│  │  Stage 0: 特征投影 (保留DLF原有)                    │    │
│  │  Conv1d投影 → 统一维度 (embed_dim=50)              │    │
│  └────────────────────────────────────────────────────┘    │
│                          ↓                                   │
│  ┌────────────────────────────────────────────────────┐    │
│  │  Stage 1: 解耦增强层                               │    │
│  │  双编码器(s+c) + [MI约束模块]                       │    │
│  └────────────────────────────────────────────────────┘    │
│                          ↓                                   │
│  ┌────────────────────────────────────────────────────┐    │
│  │  Stage 2: Token级对齐层                            │    │
│  │  TokenAlignment(s_l, s_v, s_a)                     │    │
│  └────────────────────────────────────────────────────┘    │
│                          ↓                                   │
│  ┌────────────────────────────────────────────────────┐    │
│  │  Stage 3: 因果门控融合层                           │    │
│  │  MSG门控 + 因果注意力 + 反事实推理                  │    │
│  └────────────────────────────────────────────────────┘    │
│                          ↓                                   │
│  ┌────────────────────────────────────────────────────┐    │
│  │  Stage 4: 层次预测 (保留DLF原有)                    │    │
│  │  多层预测结果加权输出                               │    │
│  └────────────────────────────────────────────────────┘    │
│                                                              │
│  输出: 情感预测 + 中间特征                                    │
│                                                              │
└──────────────────────────────────────────────────────────────┘
```

### 2.2 与DLF对比

| 组件 | DLF原版 | CG-MI-Fusion |
|------|---------|--------------|
| 解耦约束 | 正交损失 | MI约束(更强) |
| 跨模态交互 | Cross-Attention | +Token级对齐 |
| 融合方式 | sigmoid+concat | 因果门控融合 |
| 损失数量 | 5种 | 5种(精简) |

---

## 三、模块详细设计

### 3.1 模块1：MI解耦增强模块

**来源**: MIMRL (IEEE TAffC 2025)

**目的**: 强化模态特异特征与模态共享特征(c)的分离

**实现**:

```python
class MIConstraintModule(nn.Module):
    def __init__(self, embed_dim, estimator_dim=128):
        super().__init__()
        self.mi_estimator_sc = MIEstimator(embed_dim, estimator_dim)
        self.mi_estimator_cc = MIEstimator(embed_dim, estimator_dim)
    
    def forward(self, s_l, s_v, s_a, c_l, c_v, c_a):
        # 最小化s-c互信息
        mi_sc = self.mi_estimator_sc(s_l, c_l) + \
                self.mi_estimator_sc(s_v, c_v) + \
                self.mi_estimator_sc(s_a, c_a)
        # 最大化c-c互信息
        mi_cc = self.mi_estimator_cc(c_l, c_v) + \
                self.mi_estimator_cc(c_l, c_a)
        return mi_sc - 0.1 * mi_cc

class MIEstimator(nn.Module):
    def __init__(self, embed_dim, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(self, x1, x2):
        joint = torch.cat([x1, x2], dim=-1)
        marginal = torch.cat([x1, shuffle(x2)], dim=-1)
        return torch.mean(self.net(joint)) - torch.log(torch.mean(torch.exp(self.net(marginal))))
```

---

### 3.2 模块2：Token级对齐模块

**来源**: FMFN (ESWA 2025)

**目的**: Token级别跨模态细粒度对齐

**实现**:

```python
class TokenAlignmentModule(nn.Module):
    def __init__(self, embed_dim, num_heads=5):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.proj_q = nn.Linear(embed_dim, embed_dim)
        self.proj_k = nn.Linear(embed_dim, embed_dim)
        self.proj_v = nn.Linear(embed_dim, embed_dim)
        self.proj_out = nn.Linear(embed_dim, embed_dim)
    
    def forward(self, s_l, s_v, s_a):
        # 语言→视觉Token对齐
        q = self.proj_q(s_l)
        k_v, v_v = self.proj_k(s_v), self.proj_v(s_v)
        attn_v = F.softmax(torch.bmm(q, k_v.transpose(1,2)) / self.head_dim**0.5, dim=-1)
        aligned_v = self.proj_out(torch.bmm(attn_v, v_v))
        
        # 语言→音频Token对齐
        k_a, v_a = self.proj_k(s_a), self.proj_v(s_a)
        attn_a = F.softmax(torch.bmm(q, k_a.transpose(1,2)) / self.head_dim**0.5, dim=-1)
        aligned_a = self.proj_out(torch.bmm(attn_a, v_a))
        
        return aligned_v, aligned_a
```

---

### 3.3 模块3：因果门控融合模块

**来源**: AtCAF (IF 2025) + MSG (TMM 2024)

**目的**: 自适应权重调整 + 消除虚假关联

**实现**:

```python
class CausalGatedFusionModule(nn.Module):
    def __init__(self, embed_dim, gate_dim=32):
        super().__init__()
        # MSG门控网络
        self.gate_net = nn.Sequential(
            nn.Linear(4, gate_dim),
            nn.ReLU(),
            nn.Linear(gate_dim, 4),
            nn.Softmax(dim=-1)
        )
        # 因果注意力
        self.causal_attn = nn.MultiheadAttention(embed_dim, 5, batch_first=True)
        # 融合输出
        self.fusion_proj = nn.Linear(embed_dim * 4, embed_dim * 2)
    
    def forward(self, f_l, f_v, f_a, f_c):
        features = [f_l, f_v, f_a, f_c]
        
        # MSG: 质量评估 +门控权重
        quality = [torch.var(f, dim=-1).unsqueeze(-1) for f in features]
        gates = self.gate_net(torch.cat(quality, dim=-1))
        gated = [g * f for g, f in zip(gates.unbind(-1), features)]
        
        # AtCAF: 因果注意力
        seq = torch.stack(gated, dim=1)
        output_real, _ = self.causal_attn(seq, seq, seq)
        
        # 反事实推理
        cf_seq = torch.stack([f_l, torch.zeros_like(f_v), f_a, f_c], dim=1)
        output_cf, _ = self.causal_attn(cf_seq, cf_seq, cf_seq)
        
        # 因果增强
        causal_effect = output_real.mean(1) - output_cf.mean(1)
        fused = self.fusion_proj(torch.cat(gated, dim=-1)) + causal_effect
        
        return fused, gates
```

---

## 四、损失函数设计

### 4.1 精简方案（5种损失）

用更强的`loss_mi`替代原`loss_ort`：

| 损失 | 类型 | 权重 |
|------|------|------|
| loss_task | L1 | 1.0 |
| loss_recon | MSE | 0.1 |
| loss_s_sr | MSE | 0.1 |
| loss_mi | MI估计 | 0.05 |
| loss_sim | Hinge | 0.01 |

### 4.2 总损失公式

```python
total_loss = loss_task + (loss_recon + loss_s_sr + loss_mi + loss_sim * 0.1) * 0.1
```

---

## 五、配置参数

### 5.1 新增配置项

```json
{
  "use_cg_mi_fusion": true,
  "use_mi_constraint": true,
  "mi_loss_weight": 0.05,
  "mi_estimator_dim": 128,
  "use_token_alignment": true,
  "token_align_heads": 5,
  "use_causal_gate_fusion": true,
  "gate_net_dim": 32
}
```

### 5.2 消融实验开关

| 实验 | mi | token | causal |
|------|:--:|:-----:|:------:|
| Baseline | ❌ | ❌ | ❌ |
| MI only | ✅ | ❌ | ❌ |
| Token only | ❌ | ✅ | ❌ |
| Causal only | ❌ | ❌ | ✅ |
| MI+Token | ✅ | ✅ | ❌ |
| MI+Causal | ✅ | ❌ | ✅ |
| Token+Causal | ❌ | ✅ | ✅ |
| Full | ✅ | ✅ | ✅ |

---

## 六、实现计划

### 6.1 改动文件

| 文件 | 改动 | 行数 |
|------|------|------|
| `trains/singleTask/model/DLF.py` | 新增3模块+修改forward | ~150 |
| `trains/singleTask/DLF.py` | 修改损失计算 | ~20 |
| `config/config.json` | 新增配置 | ~10 |

### 6.2 实现顺序

```
Step1: 更新config.json
Step2: 定义MIConstraintModule
Step3: 定义TokenAlignmentModule
Step4: 定义CausalGatedFusionModule
Step5: 修改DLF.__init__初始化新模块
Step6: 修改DLF.forward调用新模块
Step7: 修改损失计算
Step8: 运行train.py验证
```

---

## 七、参考文献

| 编号 | 论文 | 期刊 | GitHub |
|------|------|------|--------|
| 1 | MIMRL | TAffC 2025 | kiva12138/MIMRL |
| 2 | FMFN | ESWA 2025 | codemous/FMFN |
| 3 | MSG | TMM 2024 | RH-Lin/MSG-MBA |
| 4 | AtCAF | IF 2025 | TheShy-Dream/AtCAF |

---

> **文档状态**: 已审批
> **下一步**: 代码实现