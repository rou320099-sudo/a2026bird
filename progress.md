# 会话进度日志

> **创建时间**: 2026年5月9日

---

## 会话1: 2026-05-09

### 16:00 - 项目初始化与GitHub上传
- 创建`.gitignore`完善排除规则
- 初始化Git仓库并提交初始版本
- 推送到GitHub: https://github.com/rou320099-sudo/-DLF-1.git
- 记录Git版本控制使用方法

### 16:30 - 尝试优化方案一（FFN优化）
- 修改transformer.py: FFN扩展4x→2x + ReLU→GELU
- 提交到GitHub (commit 76476da)
- 用户反馈效果一般，决定回滚

### 17:00 - 回滚操作
- 执行`git reset --hard 39c995c`回滚本地
- 解释GitHub版本记录保留机制
- 用户选择不回滚GitHub（保留历史）

### 17:30 - 知识库构建
- 读取用户收集的论文资料（`C:\Users\roujie\Desktop\情感分析\`）
- 分析22篇顶刊论文（2023-2025）
- 生成`MSA_Knowledge_Base.md`知识库文档
- 重点梳理融合策略技术演进

### 18:00 - 融合框架头脑风暴
- 使用brainstorming技能进行方案设计
- 提出三个方案：门控融合、因果融合、多层次融合
- 用户选择框架级更新方案

### 18:30 - 综合创新方案设计
- 结合4篇论文核心思想设计CG-MI-Fusion
- 用户认可方案，要求呈现设计文档
- 创建规划文件（task_plan.md, findings.md, progress.md）
- **当前**: 编写详细设计文档

---

## 关键决策时间线

| 时间 | 决策 | 结果 |
|------|------|------|
| 16:30 | FFN优化尝试 | 效果一般，回滚 |
| 18:00 | 选择框架级更新 | 采用综合创新方案 |
| 18:30 | 采用CG-MI-Fusion | 4篇论文核心思想组合 |

---

## 下一步

1. ✅ 创建规划文件
2. ✅ 详细设计文档（已完成审批）
3. ✅ 保存设计文档到项目目录
4. ✅ 代码实现（已完成验证）
5. ⏳ 实验验证（运行train.py）

---

## 代码实现详情 (2026-05-09)

### 新增文件
- `docs/CG-MI-Fusion-Design.md` - 设计文档
- `test_cg_mi_fusion.py` - 验证脚本

### 修改文件
- `config/config.json` - 新增CG-MI-Fusion配置参数
- `trains/singleTask/model/DLF.py` - 新增3个模块类 + 修改__init__/forward
- `trains/singleTask/DLF.py` - 修改损失计算（MI替代正交）

### 新增模块
- `MIConstraintModule` - MI解耦增强 (借鉴MIMRL)
- `TokenAlignmentModule` - Token级对齐 (借鉴FMFN)
- `CausalGatedFusionModule` - 因果门控融合 (借鉴AtCAF+MSG)

### 验证结果
- 模块导入: ✅ 成功
- 模型实例化: ✅ 成功
- 参数数量: 112,502,754
- 开关状态: 全部正确开启

---

## 会话2: 2026-05-09 (续)

### 修复维度错误
- **错误1**: `RuntimeError: stack expects each tensor to be equal size` (c_proj 150 vs 其他 50)
  - 解决: 添加 `projector_c_aligned = nn.Linear(d_l*3, d_l)` 投影150→50

- **错误2**: `IndexError: Dimension out of range` at CausalGatedFusionModule
  - 原因: `gates[:, i:i+1]` 产生额外维度 [batch, 1, embed_dim]
  - 解决: 改为 `gates[:, i].unsqueeze(1)` 保持正确维度

- **错误3**: `RuntimeError: tensor size (100) must match (50)` at causal_effect
  - 原因: fusion_proj输出100，causal_effect只有50
  - 解决: 添加 `causal_proj = nn.Linear(embed_dim, embed_dim*2)` 投影

### 训练验证结果
| Epoch | Train Acc-2 | Train Corr | Val Acc-2 | Val Corr |
|-------|-------------|------------|-----------|----------|
| 1 | 50.69% | 0.046 | 57.41% | 28.73% |
| 2 | 61.09% | 52.34% | **87.50%** | **74.47%** |

✅ Epoch 2 验证集 Acc-2 已达到 87.50%，超过目标 87%
✅ 代码完全正常运行