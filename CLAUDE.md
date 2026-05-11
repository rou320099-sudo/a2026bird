# DLF: Disentangled-Language-Focused Multimodal Sentiment Analysis

AAAI 2025 论文实现，用于多模态情感分析（Multimodal Sentiment Analysis, MSA）。

## 项目概述

DLF 框架通过解耦（Disentanglement）、增强（Enhancement）、融合（Fusion）三个阶段处理文本、音频、视频三种模态，实现情感分析任务。

## 环境要求

- Python 3.9.13
- PyTorch 1.13.0 + CUDA 11.7
- transformers 4.33.1 (用于 BERT 文本编码)

## 运行环境配置

### Conda 虚拟环境
项目使用 conda 虚拟环境 `DLF`，运行命令时需指定环境：

```bash
# 在终端中运行训练/测试
conda run -n DLF python train.py
conda run -n DLF python test.py

# 快速测试模型初始化
conda run -n DLF python test_quick.py
```

### 常见问题：HuggingFace 网络超时
如果训练卡住不动，通常是 BERT 模型加载时 HuggingFace 网络连接超时导致。

**解决方案**：
1. 设置离线模式（代码中已设置 `TRANSFORMERS_OFFLINE=1`）
2. 确保 BERT 模型已缓存到本地：
   ```bash
   # 检查缓存目录
   conda run -n DLF python -c "from transformers import BertModel; BertModel.from_pretrained('bert-base-uncased')"
   ```
3. 如果首次运行需要下载，请确保网络畅通或使用镜像源

## 项目结构

```
DLF/
├── train.py              # 训练入口
├── test.py               # 测试入口
├── run.py                # 主训练/测试逻辑 (DLF_run函数)
├── config.py             # 配置加载
├── data_loader.py        # 数据加载器 (MOSI/MOSEI)
├── config/
│   └ config.json         # 模型和数据集配置参数
├── trains/
│   ├── ATIO.py           # 训练器工厂类
│   ├── singleTask/
│   │   ├── DLF.py        # 训练/测试流程实现
│   │   ├── HingeLoss.py  # 三元组损失函数
│   │   ├── model/
│   │   │   └ DLF.py      # 核心模型架构实现
│   │   └── distillnets/  # 蒸馏模块
│   ├── subNets/
│   │   ├── BertTextEncoder.py  # BERT文本编码器
│   │   ├── AlignNets.py        # 模态对齐网络
│   │   └ transformers_encoder/ # Transformer编码器
│   └ utils/
│       ├── functions.py        # 工具函数
│       └ metricsTop.py         # 评估指标
├── dataset/              # 数据存放目录 (需下载)
├── pt/                   # 模型保存目录
├── result/               # 结果保存目录
└── log/                  # 日志目录
```

## 数据集

支持 MOSI 和 MOSEI 数据集。需从 [Google Drive](https://drive.google.com/drive/folders/1BBadVSptOe4h8TWchkhWZRLJw8YG_aEi) 下载处理后数据，放入 `./dataset` 目录。

配置路径在 `config/config.json` 中设置：
- `dataset_root_dir`: 数据根目录
- `featurePath`: 各数据集的特征文件路径

## 使用方法

### 训练
```bash
python train.py
```
修改 `train.py` 中的 `dataset_name` 参数切换数据集 (`mosi` 或 `mosei`)。

### 测试
```bash
python test.py
```
修改 `test.py` 中的 `dataset_name` 参数。

## 核心模型架构 (trains/singleTask/model/DLF.py)

模型处理流程：
1. **特征提取**: BERT编码文本 + Conv1d处理音频/视频
2. **解耦**: 将特征分解为模态特异性(s_l/s_v/s_a)和模态共享(c_l/c_v/c_a)两部分
3. **重建**: 从解耦特征重建原始特征，验证解耦质量
4. **增强 (LFA)**: 通过跨模态注意力机制增强语言模态
5. **融合**: 合并所有模态的增强特征
6. **预测**: 层次化预测（预融合特征 + 后融合特征）

### 关键损失函数
- `loss_task`: 主任务损失 (L1 Loss)
- `loss_recon`: 重建损失 (MSE)
- `loss_s_sr`: 特异性特征自重建损失
- `loss_ort`: 解耦正交损失 (Cosine Similarity)
- `loss_sim`: 三元组边界损失 (Hinge Loss)

## 配置参数 (config/config.json)

各数据集的关键参数：
- `feature_dims`: [文本维度, 音频维度, 视频维度]
- `batch_size`: 16
- `learning_rate`: 0.0001
- `dst_feature_dim_nheads`: [50, 10] (特征维度, 注意力头数)
- `nlevels`: 2 (Transformer层数)
- `early_stop`: 10 (早停轮数)

## 代码修改注意事项

1. 模型文件位置: `trains/singleTask/model/DLF.py`
2. 训练逻辑位置: `trains/singleTask/DLF.py`
3. 配置修改位置: `config/config.json`
4. 添加新数据集需在 `data_loader.py` 的 `DATASET_MAP` 中添加初始化函数
5. 模型保存路径硬编码在代码中 (`./pt/DLF{dataset_name}.pth`)