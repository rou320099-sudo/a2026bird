# DLF → CMDA-Net: 多模态情感分析项目

基于AAAI 2025 DLF框架，重构为CMDA-Net（Cross-Modal Disentangled Alignment Network）架构。

## 项目概述

CMDA-Net 通过10层数据流水线处理文本/音频/视频三种模态，核心创新在于VICReg解耦约束、交错精炼、OT分布对齐和质量门控融合。

**数据流框架文档**: `docs/CMDA-Net-DataFlow.md`

## 环境要求

- Python 3.9.13
- PyTorch 1.13.0 + CUDA 11.7
- transformers 4.33.1 (BERT文本编码)

## 运行

```bash
conda run -n DLF python train.py    # 训练
conda run -n DLF python test.py     # 测试
```

**BERT离线**: 代码已设置 `TRANSFORMERS_OFFLINE=1`，确保本地有缓存。

## 项目结构

```
DLF/
├── train.py / test.py           # 入口
├── run.py                       # 主逻辑
├── config/config.json           # 配置
├── trains/
│   ├── singleTask/
│   │   ├── DLF.py               # 训练/测试流程
│   │   ├── model/
│   │   │   ├── DLF.py           # CMDA-Net核心模型(10层流水线)
│   │   │   └── cmda_modules.py  # VICReg/Refinement/OT/QualityGate模块
│   │   └── distillnets/
│   ├── subNets/                 # BERT/Transformer等子网络
│   └── utils/
├── docs/
│   └── CMDA-Net-DataFlow.md     # 数据流框架说明
├── dataset/ pt/ result/ log/
├── progress.md / task_plan.md / findings.md  # 进程文档
└── CLAUDE.md
```

## CMDA-Net 10层流水线

| 层 | 名称 | 关键操作 |
|---|---|---|
| L1 | 特征提取 | BERT + Conv1d |
| L2 | 粗粒度解耦 | 独立s/c编码器(c=2层) |
| L3 | VICReg约束 | 方差+协方差+不变性 |
| L4 | 重构验证 | s+c→decoder→再编码 |
| L5 | 交错精炼 | GatedCrossAttn+门控(2层) |
| L6 | OT分布对齐 | Sinkhorn最优传输 |
| L7 | c特征增强 | align+self_att→c_fusion |
| L8 | LFA跨模态 | 语言引导的跨模态注意力 |
| L9 | 质量门控融合 | QualityGateFusion |
| L10 | 最终预测 | proj+残差+LN→output |

**总损失**: `task + 0.2*(s_sr + recon + 0.05*ot + 0.05*vicreg)`

## 代码修改注意事项

1. 模型: `trains/singleTask/model/DLF.py` (类名仍为DLF)
2. 模块: `trains/singleTask/model/cmda_modules.py`
3. 训练逻辑: `trains/singleTask/DLF.py`
4. 配置: `config/config.json`
5. 框架更新后同步更新 `docs/CMDA-Net-DataFlow.md`
