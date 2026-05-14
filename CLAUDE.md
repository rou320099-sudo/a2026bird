# DLF → IDR: 多模态情感分析项目

基于AAAI 2025 DLF框架，重构为IDR（Interact-Decompose-Fuse）架构。当前版本: IDR V6。

## 项目概述

IDR通过5层数据流水线处理文本/音频/视频三种模态，核心创新在于标量门控残差分解、语言引导交互、门控融合和逐模态特有预测。

**技术文档**: `project_IDR_V6.md`
**实验记录**: `progress_new_IDR_V6.md`

## 环境要求

- Python 3.9.13
- PyTorch 1.13.0 + CUDA 11.7
- transformers 4.33.1 (BERT文本编码)

## 运行

```bash
conda activate DLF
python run.py --model DLF_IDR --dataset mosi --mode train    # 训练
python run.py --model DLF_IDR --dataset mosi --mode test     # 测试
```

**BERT离线**: 代码已设置 `TRANSFORMERS_OFFLINE=1`，确保本地有缓存。

## 项目结构

```
DLF/
├── train.py / test.py              # 入口
├── run.py                          # 主逻辑
├── config/config.json              # 配置
├── trains/
│   ├── singleTask/
│   │   ├── DLF_idr.py              # IDR训练/测试流程
│   │   ├── model/
│   │   │   ├── DLF_idr.py          # IDR核心模型(5层流水线)
│   │   │   └── idr_modules.py      # 交互/分解/融合模块
│   ├── subNets/                    # BERT/Transformer等子网络
│   └── utils/
├── dataset/ pt/ result/ log/
├── progress_new_IDR_V6.md          # 实验记录
├── project_IDR_V6.md               # 技术文档
└── CLAUDE.md
```

## IDR V6 5层流水线

| 层 | 名称 | 关键操作 |
|---|---|---|
| L1 | 特征提取 | BERT + Conv1d |
| L2 | 语言引导交互 | l-self + v←l + a←l + 共享FFN (1层) |
| L3 | 残差分解 | SharedExtractor→c, 标量gate, s = h - gate·c |
| L4 | 迭代精炼 | GatedCrossAttn(默认禁用) |
| L5 | 门控融合 | s↔c标量门控 + 逐模态预测(logits_l/v/a) |

**总损失**: `2.0*main + 0.3*c_aux + 0.2*s_aux + 0.3*(L_l+L_v+L_a) + orth_weight*L_orth`

**当前最佳**: V5 E32单模型: acc_7=43.29, acc_2=84.30, Corr=77.62 (V1基线: 47.08/85.06/78.14)

## 代码修改注意事项

1. 模型: `trains/singleTask/model/DLF_idr.py`
2. 模块: `trains/singleTask/model/idr_modules.py`
3. 训练逻辑: `trains/singleTask/DLF_idr.py`
4. 配置: `config/config.json`
5. 验证脚本: `test_idr.py`
6. 文档更新: `progress_new_IDR_V6.md` 和 `project_IDR_V6.md`
