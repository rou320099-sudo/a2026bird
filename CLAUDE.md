# DLF → LCEF: 多模态情感分析项目

基于AAAI 2025 DLF框架，重构为LCEF（Language-Centric Enhancement Fusion）架构。当前版本: LCEF v1.0。

## 项目概述

LCEF通过5层数据流水线处理文本/音频/视频三种模态，核心创新在于DLF-style投影解耦(rel/irr)、CMGA Forget Gate噪声过滤、语言中心单向增强。

**技术文档**: `project-LCEF.md`
**实验记录**: `progress-LCEF.md`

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
│   │   ├── DLF_idr.py              # LCEF训练/测试流程
│   │   ├── model/
│   │   │   ├── DLF_idr.py          # LCEF核心模型(5层流水线)
│   │   │   ├── idr_modules.py      # LCEF模块(交互/解耦/增强/融合)
│   │   │   └── __init__.py         # 模块导出
│   ├── subNets/                    # BERT/Transformer等子网络
│   └── utils/
├── dataset/ pt/ result/ log/
├── test_idr.py                     # LCEF验证脚本
├── LCEF_framework.html             # 框架可视化
├── progress-LCEF.md                # 实验记录 (新)
├── project-LCEF.md                 # 技术文档 (新)
└── CLAUDE.md
```

## LCEF 5层流水线

| 层 | 名称 | 关键操作 |
|---|---|---|
| L1 | 特征提取 | BERT + Conv1d |
| L2 | 语言引导交互 | l-self + v←l(ForgetGate) + a←l(ForgetGate) + 共享FFN |
| L3 | 特征解耦 (FDM) | 投影分离 Relevant(rel) + Irrelevant(irr), 约束: orth + recon |
| L4 | 语言中心增强 | 文本自增强 + V/A被语言单向引导 + ForgetGate |
| L5 | 门控融合 | 注意力池化 → 标量门控 → 4路拼接 → MLP → output + aux |

**总损失**: `2.0*main + 0.3*aux + orth_weight*L_orth + recon_weight*L_recon`

**当前最佳**: Run 1 E16 TEST: acc_7=41.55, Corr=75.65 (目标: acc_7≥49.08, Corr≥80.14)

## 代码修改注意事项

1. 模型架构: `trains/singleTask/model/DLF_idr.py`
2. 功能模块: `trains/singleTask/model/idr_modules.py`
3. 训练逻辑: `trains/singleTask/DLF_idr.py`
4. 配置: `config/config.json` (DLF_IDR section)
5. 验证: `test_idr.py`
6. 可视化: `LCEF_framework.html`

## 实验记录规则

每次修改得到实验数据后, 必须写入 `progress-LCEF.md`:
1. 记录 Run 编号、日期、配置变更
2. 提取关键指标: TRAIN acc_7/Corr/MAE, VAL acc_7/Corr, TEST各指标
3. 提取诊断指标: rel_norm, irr_norm, rel-irr_cos, 梯度状态
4. 分析: 正向信号 + 问题诊断 + 改进方向
5. 若测试指标突破历史最佳, 更新 `project-LCEF.md` 中的"当前最佳"
6. 对比基线 (DLF V1) 和目标值, 计算差距
