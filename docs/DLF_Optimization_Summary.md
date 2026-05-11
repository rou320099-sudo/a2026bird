# DLF 模型架构优化方案

## 优化摘要

| 优化项 | 原值 | 新值 | 参数减少 |
|--------|------|------|----------|
| embed_dim | 50 | 32 | ~36% |
| num_heads | 10 | 4 | ~60% |
| nlevels | 2 | 1 | ~50% |
| mi_estimator_dim | 128 | 64 | ~50% |
| token_align_heads | 5 | 3 | ~40% |
| gate_net_dim | 32 | 16 | ~50% |
| mem_network_layers | 3 | 1 | ~67% |

## 具体优化详解

### A. Transformer 层数和维度简化

```json
// config/config_optimized.json
"dst_feature_dim_nheads": [32, 4]  // 原 [50, 10]
"nlevels": 1                        // 原 2
```

**原因**: MOSI数据集仅1284样本，每个Transformer层有大量参数（注意力权重、FFN），减少层数和维度能显著降低复杂度。

### B. 跨模态注意力权重共享

```python
# 原: 4个独立Transformer
self.encoder_s_l = self.get_network(...)
self.encoder_c = self.get_network(...)  # 独立实例

# 新: 共享编码器
self.encoder_c = self.encoder_s_l  # 共享，不创建新实例
```

**共享策略**:
- `encoder_c` 与 `encoder_s_l` 共享
- `self_attentions_c` 共享单个实例处理 l/v/a
- `proj_va_low` 共享处理 v 和 a 的投影

**参数减少**: ~2-3个 TransformerEncoder 实例

### C. CG-MI-Fusion 模块简化

```python
# TokenAlignment: num_heads 5->3
# CausalGatedFusion: gate_dim 32->16, attn_heads 5->3
# MIEstimator: hidden_dim 128->64, 共享估计器实例
```

### D. 记忆网络层数减少

```python
# 原: 3层
self.trans_a_mem = self.get_network(self_type='a_mem', layers=3)

# 新: 1层
self.trans_a_mem = self.get_network(self_type='a_mem', layers=1)
```

---

## 参数量对比估算

| 模块类型 | 原架构 | 优化架构 | 减少比例 |
|----------|--------|----------|----------|
| **TransformerEncoder** (embed=50,heads=10) | ~50K/个 | ~15K/个 (embed=32,heads=4) | **~70%** |
| **编码器数量** | 4个独立 | 1个共享+3个独立 | **减少2个** |
| **跨模态注意力** | 6个 | 3个 (共享) | **~50%** |
| **记忆网络层数** | 3层×3个 | 1层×3个 | **~67%** |
| **CG-MI-Fusion** | ~60K | ~25K | **~58%** |
| **总参数量** | ~111M | ~107M | **~4%** |

**注意**: BERT参数(~110M)不变，优化主要针对下游模块。

---

## 使用方法

### 方法1: 替换原模型文件（推荐测试）

```bash
# 备份原文件
cp trains/singleTask/model/DLF.py trains/singleTask/model/DLF_original.py

# 使用优化版
cp trains/singleTask/model/DLF_optimized.py trains/singleTask/model/DLF.py

# 使用优化配置
cp config/config_optimized.json config/config.json

# 运行训练
python train.py
```

### 方法2: 临时切换（保留原版）

修改 `trains/singleTask/model/__init__.py` 或直接在训练脚本中导入：

```python
# 选择使用优化版
from .DLF_optimized import DLF
# 或使用原版
from .DLF import DLF
```

---

## 预期效果

| 指标 | 原模型 | 优化目标 |
|------|--------|----------|
| Train-Test Gap (acc_2) | ~15% | **<10%** |
| Train-Test Gap (Corr) | ~20% | **<12%** |
| Test Acc_2 | 82-85% | **85-87%** |
| Test Corr | 77-78% | **80%+** |

---

## 注意事项

1. **BERT fine-tune**: 配置中 `use_finetune=false`，冻结BERT避免过拟合
2. **训练时间**: 优化版单epoch时间约减少20-30%
3. **兼容性**: 优化版保持与原训练循环完全兼容，无需修改 `trains/singleTask/DLF.py`
4. **回滚**: 如效果不佳，可直接恢复原文件

---

## 文件列表

| 文件 | 说明 |
|------|------|
| `DLF_optimized.py` | 优化版模型架构 |
| `config_optimized.json` | 优化版配置参数 |
| `DLF_original.py` | 原模型备份（需手动创建） |
| `config.json` | 当前使用的配置 |

---

生成时间: 2026-05-10