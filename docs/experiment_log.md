# DLF Optimization Experiment Log

## 使用方式

`progress.md` 记录目标值和阶段结论；本文件记录每次实验的配置、命令、best checkpoint、验证/测试结果和下一步。

每次实验固定填写：

- **Run ID**: 例如 `R2-G1-no-token-mosei-s1111`
- **日期 / Commit**: 训练开始日期和代码提交哈希
- **数据集 / Seed**: `mosei` 或 `mosi`，以及随机种子
- **启动命令**: 完整命令，确保可复现
- **改动摘要**: 只写影响指标的代码或配置变化
- **关键配置**: 学习率、BERT冻结层、loss权重、模块开关、早停设置
- **Best checkpoint**: best epoch、选择指标、checkpoint路径
- **验证集结果**: Loss、Acc_7、Acc_5、Acc_2、F1、Corr、MAE
- **测试集结果**: Loss、Acc_7、Acc_5、Acc_2、F1、Corr、MAE
- **结论**: 有效 / 无效 / 待复验，并写下一步

## 目标值

| Dataset | Acc_7 | Acc_5 | Acc_2 | F1 | Corr | MAE |
|---|---:|---:|---:|---:|---:|---:|
| MOSEI | >=55.90 | >=57.70 | >=87.42 | >=87.27 | >=78.36 | <=51.61 |
| MOSI | >=49.08 | >=54.33 | >=87.06 | >=87.04 | >=80.32 | <=71.08 |

## Run 2 - 第一轮可信度修复与损失回退

- **Run ID**: `R2-G0-full-mosei-s1111`
- **日期 / Commit**: 2026-05-18 / `abccf5f` + working tree 第一轮改动
- **数据集 / Seed**: `mosei`, seed `1111`
- **改动摘要**:
  - 验证/测试阶段关闭 label smoothing，确保 `Loss` 是真实 L1。
  - best checkpoint 更新时记录 best epoch、选择指标、路径和当轮 test 指标。
  - 训练结束 final test 标记为 `BEST-RELOAD TEST`，用于核对保存/加载一致性。
  - `loss_sim_weight` 从实际 `0.1` 回退到 `0.02`。
- **关键配置**:
  - `use_cg_mi_fusion=true`
  - `use_mi_constraint=false`
  - `use_token_alignment=true`
  - `use_causal_gate_fusion=true`
  - `loss_recon_weight=0.2`
  - `loss_s_sr_weight=0.1`
  - `loss_sim_weight=0.02`
  - `loss_orth_weight=0.01`
- **Best checkpoint**:
  - best epoch: `6`
  - best valid Loss: `0.5196`
  - checkpoint: `pt\DLF-mosei.pth`
- **验证集结果(best epoch)**:
  - Acc_7 `53.77`, Acc_5 `55.00`, Acc_2 `85.88`, F1 `85.81`, Corr `74.01`, MAE `51.80`, Loss `51.96`
- **测试集结果(best / final reload)**:
  - best epoch test: Acc_7 `53.60`, Acc_5 `55.18`, Acc_2 `85.88`, F1 `85.76`, Corr `76.23`, MAE `53.67`, Loss `53.64`
  - `BEST-RELOAD TEST`: Acc_7 `53.60`, Acc_5 `55.18`, Acc_2 `85.88`, F1 `85.76`, Corr `76.23`, MAE `53.67`, Loss `53.68`
- **结论**:
  - 保存/加载链路已可信，final reload 与 best 记录接近。
  - 指标恢复到基线附近，但尚未达到目标值；下一步进入模块消融。

## Run 3 - 第二轮模块消融方案

### 实验矩阵

第二轮只在 MOSEI、seed `1111` 上做单 seed 消融。Run 2 的 `R2-G0-full` 作为控制组，不需要重复训练。其余 3 组用于拆分 TokenAlignment 和 CausalGateFusion 的贡献。

| Group | 目的 | use_cg_mi_fusion | use_token_alignment | use_causal_gate_fusion | 是否需要新跑 |
|---|---|---:|---:|---:|---|
| R2-G0-full | 控制组，第一轮已完成 | true | true | true | 否 |
| R3-G1-no-token | 检查 TokenAlignment 当前是否有效或拖累 | true | false | true | 是 |
| R3-G2-no-causal | 检查 CausalGateFusion 是否优于原 concat 融合 | true | true | false | 是 |
| R3-G3-no-cg | 检查 CG 分支整体是否优于当前 DLF 主干 | false | false | false | 是 |

### 启动命令

在项目根目录 `E:\备份1\DLF` 依次运行。每组写入独立的 `pt/log/result` 子目录，避免覆盖控制组。

**R3-G1-no-token**

```powershell
conda run -n DLF python train_ablation_no_token.py
```

**R3-G2-no-causal**

```powershell
conda run -n DLF python train_ablation_no_causal.py
```

**R3-G3-no-cg**

```powershell
conda run -n DLF python train_ablation_no_cg.py
```

### 每组完成后查看

将 `{GROUP}` 替换为实际组名，例如 `R3-G1-no-token`。

```powershell
Get-Content ".\log\ablation\{GROUP}\DLF-mosei.log" -Tail 120
Get-Content ".\result\ablation\{GROUP}\normal\mosei.csv"
```

重点核对：

- 日志中是否出现该组预期的模块开关。
- `BEST checkpoint updated` 的 best epoch、valid Loss、test 指标。
- `BEST-RELOAD TEST` 是否与 best epoch test 接近。
- CSV 中最终指标是否与 `BEST-RELOAD TEST` 一致。

### 每组记录模板

```markdown
### R3-GX-name

- **日期 / Commit**:
- **数据集 / Seed**:
- **启动命令**:
- **模块开关**:
- **Best checkpoint**:
- **验证集结果(best epoch)**:
- **测试集结果(BEST-RELOAD TEST)**:
- **相对 R2-G0-full 变化**:
- **结论**:
```

### 判定规则

- 若 `R3-G1-no-token` 优于控制组，说明 TokenAlignment 当前实现大概率在拖累，应优先关闭或重写。
- 若 `R3-G2-no-causal` 优于控制组，说明 CausalGateFusion 替换原 concat 的收益不足，应考虑改成 residual adapter。
- 若 `R3-G3-no-cg` 优于控制组，说明 CG 分支整体不稳定，第三轮应回到 DLF 主干做损失/训练策略优化。
- 若控制组仍最好，第三轮继续在 CG 全开基础上优化：优先调 `loss_sim_weight`、语言分支权重和 checkpoint averaging。

## Run 3 - 第二轮消融结果

### 结果汇总

| Group | Acc_7 | Acc_5 | Acc_2 | F1 | Corr | MAE | 相对 R2-G0-full |
|---|---:|---:|---:|---:|---:|---:|---|
| R2-G0-full | 53.60 | 55.18 | 85.88 | 85.76 | 76.23 | 53.67 | 控制组 |
| R3-G1-no-token | 53.49 | 55.16 | 85.09 | 84.94 | 76.42 | 53.80 | 接近，二分类略降 |
| R3-G2-no-causal | 53.40 | 54.86 | 85.33 | 85.12 | 75.73 | 53.89 | 接近，整体略降 |
| R3-G3-no-cg | 53.32 | 54.93 | 85.09 | 85.05 | 76.35 | 53.98 | 接近，整体略降 |

### 开关确认

- `R3-G1-no-token`: `use_token_alignment=False`，TokenAlignment 参数不创建；日志中非 BERT 参数数从控制组约 `438` 降到 `430`。
- `R3-G2-no-causal`: `use_causal_gate_fusion=False`，走 concat fallback；非 BERT 参数数约 `422`。
- `R3-G3-no-cg`: `use_cg_mi_fusion=False`，CG 分支整体不初始化；非 BERT 参数数约 `414`。
- 当前 TokenAlignment 的输出在 `model/DLF.py` 中更新的是 `s_v/s_a`，但最终预测分支使用的是此前已经计算完成的 `hs_proj_*` 特征，因此 TokenAlignment 对最终 logits 没有直接输入，只会通过返回的 `s_v/s_a` 影响辅助损失。

### 结论与计划调整

- 三组消融结果都在单 seed 波动范围内，说明当前 CG-MI-Fusion 分支对指标的直接贡献较弱。
- 控制组仍略好，但优势不足以继续大规模围绕当前 CG 结构消融。
- 下一轮不再优先做模块开关消融，改为训练目标与模型选择优化：
  1. 增加显式模块开关日志，避免后续再靠参数数量间接判断。
  2. 先修正或关闭 TokenAlignment：若保留，应移到 LFA 前或作为 residual adapter 输入最终融合。
  3. 引入 validation composite score，用目标指标共同选 checkpoint，而不是只用 Loss。
  4. 做 checkpoint averaging 或 top-k averaging，优先利用 epoch 6-10 指标互补现象。
  5. 再做语言分支/辅助损失权重小网格搜索。

## Run 4 - 第三轮模型选择优化方案

### 本轮改动

- `trains/singleTask/DLF.py`
  - 验证/测试结果新增 `Composite = Acc_7 + Acc_5 + Acc_2 + F1_score + Corr - MAE`。
  - checkpoint 默认用 `Composite` 最大化选择，而不是只用 `Loss` 最小化选择。
  - 训练结束时对 top-3 checkpoint 做参数平均，并保存到最终 `model_save_path`。
  - 每次训练启动时显式记录模块开关，避免依赖参数数量推断消融是否生效。
- `config/config.json`
  - `checkpoint_metric = "Composite"`
  - `use_checkpoint_average = true`
  - `checkpoint_top_k = 3`

### 三个模块的处理策略

- **MIConstraint**: 继续关闭。MINE 在小 batch 下不稳定，当前不再恢复，除非后续改成 CLUB/InfoNCE 这类更稳定估计器。
- **TokenAlignment**: 暂不继续作为有效模块看待。当前实现位置过晚，对最终 logits 没有直接输入；下一步若保留，需要前移到 LFA 前或作为 residual adapter 进入最终融合。
- **CausalGateFusion**: 暂时保留开关，但不再继续做直接替换式消融。若后续结构优化，优先改成 `concat fusion + small residual gate adapter`，避免直接替代原 DLF 融合主干。

### 建议启动命令

先跑 MOSEI 控制组，确认 composite + top-k averaging 是否比 Run 2 稳。

```powershell
conda run -n DLF python train.py
```

完成后查看：

```powershell
Get-Content ".\log\DLF-mosei.log" -Tail 160
Get-Content ".\result\normal\mosei.csv"
```

重点记录：

- `模块开关`
- `checkpoint选择`
- 每轮 `VAL` 中的 `Composite`
- `BEST checkpoint updated`
- `Top-k checkpoint averaged`
- `BEST-RELOAD TEST`

### 判定规则

- 若 `BEST-RELOAD TEST` 的 Acc_7/Acc_5/Corr 提升，且 MAE 不明显变差，保留 composite + top-k averaging。
- 若二分类 Acc_2/F1 明显下降，下一轮将 composite 加权调整为更偏二分类。
- 若 averaged checkpoint 明显差于 best single checkpoint，关闭 averaging，只保留 composite selection。

### Run 4 结果与撤销记录

- **结果**: `BEST-RELOAD TEST` 约为 Acc_7 `53.83`, Acc_5 `55.51`, Acc_2 `84.98`, F1 `84.99`, Corr `76.60`, MAE `53.62`。
- **判断**: Acc_7/Acc_5/Corr/MAE 有轻微改善，但 Acc_2/F1 明显低于 Run 2；整体不符合目标导向。
- **处理**: 已撤销 `Composite` 选模和 top-k checkpoint averaging，恢复为 `KeyEval=Loss` 选择单一 best checkpoint。
- **保留**: 显式模块开关日志保留，便于后续结构试错确认配置生效。

## 后续创新试错方向

后续目标从“模型选择技巧”转向“可写成论文创新点的结构模块”。建议优先尝试 1-2 个能解释、能消融、能和 DLF 主干自然结合的模块：

1. **Reliability-aware Residual Fusion**
   - 用文本主导的模态可靠性评分，对音频/视频增强特征做小幅 residual gate。
   - 不替代原 DLF concat 融合，只在融合特征上加残差，风险低、容易消融。
   - 论文表述方向: language-guided reliability estimation for robust multimodal fusion。

2. **TokenAlignment 前移为 LFA 前置适配器**
   - 当前 TokenAlignment 接入太晚，对最终 logits 没有直接贡献。
   - 若重做，应放在 LFA 前，让 aligned audio/video 真正参与 `trans_l_with_a/v`。
   - 论文表述方向: language-query token calibration before language-focused attraction。

3. **Disentanglement Contrastive Stabilizer**
   - 替代 MINE，不做不稳定互信息估计。
   - 对 shared 特征做跨模态一致性，对 specific/shared 做轻量正交或 decorrelation。
   - 论文表述方向: stable contrastive disentanglement without high-variance MI estimation。

推荐先做第 1 个：最小侵入、最容易解释、也最符合消融结果里 CausalGate 直接替换风险偏大的结论。

## Run 5 - Reliability Residual Fusion + LFA Pre-token Alignment

### 保存点

- **基线分支**: `codex-r5-reliability-token-prealign`
- **基线 commit**: `71b687a`
- **基线 tag**: `exp-r4-reverted-baseline`
- 该保存点包含 Run 2/3 代码、结果记录、Run 4 撤销记录，以及 R5 修改前的可回溯状态。

### 新增模块

**1. Reliability-aware Residual Fusion**

- 文件: `trains/singleTask/model/DLF.py`
- 开关: `use_reliability_residual_fusion`
- 参数:
  - `reliability_hidden_dim`
  - `reliability_residual_alpha`
- 设计: 保留原始 `last_h_l + last_h_v + last_h_a + c_fusion` concat 主干，仅对 V/A/C 加语言引导的 reliability residual。
- 动机: 避免 CausalGateFusion 直接替换 concat 主干导致训练不稳，同时提供可解释的模态可靠性建模。

**2. LFA Pre-token Alignment**

- 文件: `trains/singleTask/model/DLF.py`
- 开关: `use_lfa_token_prealign`
- 参数:
  - `token_align_alpha`
  - `token_align_heads`
- 设计: 将原先无直接 logits 贡献的 TokenAlignment 前移到 LFA 之前，使 aligned A/V 参与 `A/V -> L` cross attention。
- 动机: 修复 Run 3 发现的 TokenAlignment 接入过晚问题。

### 实验脚本

**R5-full: 两个模块一起开**

```powershell
conda run -n DLF python train_r5_reliability_prealign.py
```

**R5-reliability-only: 只开 reliability residual**

```powershell
conda run -n DLF python train_r5_reliability_only.py
```

**R5-prealign-only: 只开 LFA pre-token alignment**

```powershell
conda run -n DLF python train_r5_prealign_only.py
```

### 查看结果

将 `{GROUP}` 替换为：

- `R5-full-reliability-prealign`
- `R5-reliability-only`
- `R5-prealign-only`

```powershell
Get-Content ".\log\r5\{GROUP}\DLF-mosei.log" -Tail 160
Get-Content ".\result\r5\{GROUP}\normal\mosei.csv"
```

### 推荐运行顺序

1. 先跑 `train_r5_reliability_only.py`
2. 再跑 `train_r5_prealign_only.py`
3. 最后跑 `train_r5_reliability_prealign.py`

这样可以判断两个模块分别是否有效，再看组合是否互补。

### 判定规则

- 如果 `R5-reliability-only` 提升 Acc_2/F1 或 MAE，保留 reliability residual 作为主创新模块。
- 如果 `R5-prealign-only` 提升 Acc_7/Acc_5/Corr，说明 TokenAlignment 前移有效。
- 如果 full 不如单模块，后续只保留表现更好的单模块。
- 如果三组都没有提升，下一轮转向 stable disentanglement contrastive loss。

## Run 5 Result - R5 modules rejected

### Completed groups

| Group | Acc_7 | Acc_5 | Acc_2 | F1 | Corr | MAE | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| R5-reliability-only | 53.70 | 55.31 | 85.44 | 85.34 | 76.53 | 53.50 | Reject as mainline |
| R5-prealign-only | 53.66 | 55.12 | 85.17 | 84.92 | 75.68 | 53.94 | Reject as mainline |

### Conclusion

- The R5 switches were active in the logs, so this was a real module test rather than a configuration miss.
- Neither completed group improved the target-critical Acc_2/F1 metrics over the trusted R2/R4 records.
- Reliability residual showed a small Corr/MAE direction, but the Acc_2/F1 cost makes it unsuitable as the next baseline.
- R5 module code is rolled back to `exp-r4-reverted-baseline`; these results are kept only as a failed-trial record.

## Fast Screening Protocol

### Purpose

Use `train_fast_candidate.py` to screen candidate modules before spending 4-5 hours on a full MOSEI run.

### Command

```powershell
conda run -n DLF python train_fast_candidate.py
```

### Output paths

- Log: `log/fast/F0-r4-fast-baseline/DLF-mosei.log`
- Result: `result/fast/F0-r4-fast-baseline/normal/mosei.csv`
- Checkpoints: `pt/fast/F0-r4-fast-baseline/`

### Screening defaults

- `train_sample_limit = 0.25`
- full validation/test sets by default
- `early_stop = 2`
- `max_epochs = 6`
- `freeze_bert_layers = 12`

### Decision rule

- If Acc_2/F1 are clearly worse than the R4/R2 reference trend, reject the module.
- If Acc_7/Acc_5/Corr/MAE improve without damaging Acc_2/F1, promote the candidate to a full training script.
- If only Corr/MAE improve while Acc_2/F1 drop, do not promote to full training yet.

## Baseline B1 - strong R4 standard

### Definition

B1 is the unified full-training baseline for all later innovation trials.

Enabled:
- `use_cg_mi_fusion = True`
- `use_token_alignment = True`
- `use_causal_gate_fusion = True`

Disabled:
- `use_mi_constraint = False`

### Rationale

- R3 ablations show that removing TokenAlignment, CausalGateFusion, or CG-MI Fusion does not improve the target-critical Acc_2/F1 metrics.
- The MI constraint remains disabled because it is high-variance and was not part of the trusted best record.
- Later innovation modules should be compared against B1, not against the weaker ablation variants.

### Full training command

```powershell
conda run -n DLF python train_b1_strong_r4_standard.py
```

### Output paths

- Log: `log/baseline/B1-strong-r4-standard/DLF-mosei.log`
- Result: `result/baseline/B1-strong-r4-standard/normal/mosei.csv`
- Checkpoints: `pt/baseline/B1-strong-r4-standard/`

### Result reading commands

```powershell
Get-Content ".\log\baseline\B1-strong-r4-standard\DLF-mosei.log" -Tail 160
Get-Content ".\result\baseline\B1-strong-r4-standard\normal\mosei.csv"
```

### Completed B1 result

| Group | Acc_7 | Acc_5 | Acc_2 | F1 | Corr | MAE | Loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B1-strong-r4-standard | 53.60 | 55.18 | 85.88 | 85.76 | 76.23 | 53.67 | 53.68 |

Conclusion: B1 reproduced the trusted R2 result and is accepted as the formal baseline for later innovation trials.

## F1 - Stable Disentanglement Contrastive Loss

### Idea

F1 adds a training-only regularizer on top of B1. It does not change the inference architecture.

- Shared alignment: use symmetric InfoNCE over `c_l_sim`, `c_v_sim`, and `c_a_sim`.
- Specific/common separation: use a stable decorrelation loss between each modality's `s_*` and `c_*` representations.
- Goal: replace high-variance MI-style constraints with a lower-variance contrastive disentanglement objective.

### Switches

- `use_stable_disentangle_loss = True`
- `loss_sdc_weight = 0.02`
- `sdc_shared_weight = 1.0`
- `sdc_specific_weight = 0.5`
- `sdc_temperature = 0.2`

### Fast screening command

```powershell
conda run -n DLF python train_f1_sdc_fast.py
```

Read:

```powershell
Get-Content ".\log\fast\F1-sdc-fast\DLF-mosei.log" -Tail 160
Get-Content ".\result\fast\F1-sdc-fast\normal\mosei.csv"
```

Compare against fast baseline `F0-r4-fast-baseline`: `42.82 / 43.29 / 80.90 / 80.56 / 62.35 / 67.39`.

### Full training command

Run only if fast screening is promising.

```powershell
conda run -n DLF python train_f1_sdc_full.py
```

Read:

```powershell
Get-Content ".\log\innovation\F1-sdc-full\DLF-mosei.log" -Tail 160
Get-Content ".\result\innovation\F1-sdc-full\normal\mosei.csv"
```

### Fast screening result

| Group | Acc_7 | Acc_5 | Acc_2 | F1 | Corr | MAE | Loss | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| F0-r4-fast-baseline | 42.82 | 43.29 | 80.90 | 80.56 | 62.35 | 67.39 | 67.43 | Reference |
| F1-sdc-fast | 42.69 | 43.16 | 80.90 | 80.58 | 62.30 | 67.37 | 67.40 | Reject full run |

Conclusion: F1 does not show a meaningful fast-screening gain. Acc_2 is unchanged, F1/MAE improve only by noise-level margins, and Acc_7/Acc_5/Corr are slightly worse. Do not run `train_f1_sdc_full.py` as the next expensive full experiment.

## F2 - Sentiment Intensity-Aware Calibration Loss

### Idea

F2 adds a training-only output calibration loss on top of B1. It is more direct than F1 because it acts on the final regression logit.

- Intensity weighting: samples with larger absolute sentiment labels receive slightly larger regression penalty.
- Polarity margin: non-neutral positive/negative labels receive a light sign-consistency margin.
- Inference architecture is unchanged.

### Switches

- `use_sentiment_intensity_loss = True`
- `loss_sia_weight = 0.05`
- `sia_intensity_alpha = 0.5`
- `sia_polarity_weight = 0.5`
- `sia_polarity_margin = 0.1`
- `sia_polarity_threshold = 0.1`

### Fast screening command

```powershell
conda run -n DLF python train_f2_sia_fast.py
```

Read:

```powershell
Get-Content ".\log\fast\F2-sia-fast\DLF-mosei.log" -Tail 160
Get-Content ".\result\fast\F2-sia-fast\normal\mosei.csv"
```

Compare against fast baseline `F0-r4-fast-baseline`: `42.82 / 43.29 / 80.90 / 80.56 / 62.35 / 67.39`.

### Full training command

Run only if fast screening is promising.

```powershell
conda run -n DLF python train_f2_sia_full.py
```

Read:

```powershell
Get-Content ".\log\innovation\F2-sia-full\DLF-mosei.log" -Tail 160
Get-Content ".\result\innovation\F2-sia-full\normal\mosei.csv"
```

Decision rule: promote to full training only if F2 keeps Acc_2/F1 at least stable and improves at least two of Acc_7, Acc_5, Corr, and MAE over the fast baseline.

### Fast screening result

| Group | Acc_7 | Acc_5 | Acc_2 | F1 | Corr | MAE | Loss | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| F0-r4-fast-baseline | 42.82 | 43.29 | 80.90 | 80.56 | 62.35 | 67.39 | 67.43 | Reference |
| F2-sia-fast | 42.67 | 43.14 | 81.01 | 80.71 | 62.43 | 67.25 | 67.29 | Archive as weak positive; do not run full yet |

Conclusion: F2 is active and gives a weak positive fast-screening signal on Acc_2, F1, Corr, MAE, and Loss, while Acc_7/Acc_5 drop slightly. This is useful as an auxiliary idea, but the gain is too small to justify an expensive full run now. Keep the result as an exploratory record and move the main line toward a larger architecture-level module.

Next direction: prioritize a larger module that can change representation/fusion behavior, not another small training-only loss. Candidate families are dynamic uncertainty-aware fusion, modality quality estimation with adaptive gating, or a retrieval/knowledge-assisted sentiment prior if external knowledge is introduced.

## F3 - Dynamic Quality Fusion

### Idea

F3 uses the project knowledge base to move from small training-only losses to an architecture-level fusion module.

Knowledge base links:

- KuDA and DMIC2 suggest sample-level dynamic modality importance rather than fixed text dominance.
- DFMU and U-MoE suggest uncertainty-aware weighting for noisy or unreliable modality signals.
- PaSE frames modality imbalance as a contribution calibration problem.

F3 adds a sample-level modality quality estimator over language, vision, audio, and common shared features. It keeps B1's token alignment and keeps MI constraint disabled, but replaces the final fusion representation when `use_dynamic_quality_fusion=True`.

### Switches

- `use_dynamic_quality_fusion = True`
- `dqf_use_logit_disagreement = True`
- `dqf_disagreement_scale = 0.5`
- `dqf_text_prior = 0.1`
- `dqf_modality_dropout = False/True`
- `use_quality_uncertainty_loss = False/True`

### Fast screening commands

```powershell
conda run -n DLF python train_f3_dqf_fast.py
conda run -n DLF python train_f3_dqf_dropout_fast.py
conda run -n DLF python train_f3_dqf_uncertainty_fast.py
```

Read:

```powershell
Get-Content ".\result\fast\F3a-dqf-fast\normal\mosei.csv"
Get-Content ".\result\fast\F3b-dqf-dropout-fast\normal\mosei.csv"
Get-Content ".\result\fast\F3c-dqf-uncertainty-fast\normal\mosei.csv"
```

Decision rule: compare against fast baseline `F0-r4-fast-baseline`: `42.82 / 43.29 / 80.90 / 80.56 / 62.35 / 67.39`. Promote only if Acc_2/F1 stay stable and at least two of Acc_7, Acc_5, Corr, and MAE improve.

### Fast screening result

| Group | Acc_7 | Acc_5 | Acc_2 | F1 | Corr | MAE | Loss | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| F0-r4-fast-baseline | 42.82 | 43.29 | 80.90 | 80.56 | 62.35 | 67.39 | 67.43 | Reference |
| F3a-dqf-fast | 43.79 | 44.26 | 80.88 | 80.70 | 61.69 | 67.08 | 67.11 | Promising, but Corr drops |
| F3b-dqf-dropout-fast | 43.40 | 43.89 | 81.10 | 81.03 | 61.82 | 67.16 | 67.19 | Best balanced candidate |
| F3c-dqf-uncertainty-fast | 43.98 | 44.45 | 80.90 | 80.72 | 61.69 | 67.09 | 67.12 | Best Acc_7/Acc_5, but Corr drops |

Conclusion: F3 is effective enough to keep. All three variants improve Acc_7/Acc_5 and MAE/Loss over F0, and F3b also improves Acc_2/F1. However, all three reduce Corr, so this should not be treated as a final full-training candidate without one more stabilizing step. Do not roll back F3 code. Keep F3b as the primary branch because it has the best balance between classification stability and regression error.

Next step: run a focused F3d variant that keeps F3b's modality dropout but weakens the replacement behavior by adding a residual blend with the original B1/CG fusion output. The goal is to preserve F3's Acc_7/Acc_5/MAE gains while recovering Corr. If F3d still keeps Corr below F0, move to F4 modality-pair aware disentanglement rather than tuning F3 weights repeatedly.

## F3d - Residual Dynamic Quality Fusion

### Idea

F3d keeps F3b's useful dynamic quality signal, but blends it with the original B1/CG fusion output instead of fully replacing the fusion representation.

Formula:

```text
final_fusion = alpha * dynamic_quality_fusion + (1 - alpha) * original_causal_gate_fusion
```

The purpose is to recover Corr while keeping the Acc_7/Acc_5 and MAE gains seen in F3a/F3b/F3c.

### Fast screening commands

```powershell
conda run -n DLF python train_f3_dqf_residual_fast.py
conda run -n DLF python train_f3_dqf_residual_a05_fast.py
```

Read:

```powershell
Get-Content ".\result\fast\F3d-dqf-residual-a03-fast\normal\mosei.csv"
Get-Content ".\result\fast\F3d-dqf-residual-a05-fast\normal\mosei.csv"
```

Confirm switches:

```powershell
Select-String ".\log\fast\F3d-dqf-residual-a03-fast\DLF-mosei.log" -Pattern "Dynamic quality fusion|residual_alpha|use_causal_gate_fusion|BEST-RELOAD"
Select-String ".\log\fast\F3d-dqf-residual-a05-fast\DLF-mosei.log" -Pattern "Dynamic quality fusion|residual_alpha|use_causal_gate_fusion|BEST-RELOAD"
```

Decision rule: prefer the alpha that recovers Corr closest to F0 while preserving at least part of F3's Acc_7/Acc_5/MAE gain. If both fail to recover Corr, stop F3 tuning and move to F4.

### Fast screening result

| Group | Acc_7 | Acc_5 | Acc_2 | F1 | Corr | MAE | Loss | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| F0-r4-fast-baseline | 42.82 | 43.29 | 80.90 | 80.56 | 62.35 | 67.39 | 67.43 | Reference |
| F3b-dqf-dropout-fast | 43.40 | 43.89 | 81.10 | 81.03 | 61.82 | 67.16 | 67.19 | Best F3 candidate, but Corr drops |
| F3d-dqf-residual-a03-fast | 42.15 | 42.63 | 80.46 | 80.17 | 61.71 | 67.86 | 67.85 | Reject |
| F3d-dqf-residual-a05-fast | 43.79 | 44.00 | 79.22 | 79.39 | 59.95 | 68.61 | 68.59 | Reject |

Conclusion: F3d does not solve the Corr regression. The residual blend with B1/CG fusion hurts either the classification metrics or the regression metrics, and `alpha=0.5` is clearly unstable. Keep the F3 code as an exploratory module because F3b showed useful Acc_2/F1 and MAE movement, but do not run F3d or F3 full training now.

Next step: move to F4 modality-pair aware disentanglement. F4 should start from B1 switches and keep F3 disabled by default. The design should focus on different text-audio and text-vision relations instead of further tuning dynamic quality fusion.

## F4 - Modality-Pair Aware Disentanglement

### Idea

F4 starts from B1 and keeps F3 disabled. It follows the knowledge-base signal from MDF, TPIN, and CMDAF: text-audio and text-vision should not be handled by the same generic shared/specific rule.

- F4a: text-audio homogeneity alignment. Audio often follows text affect more closely, so this variant encourages their shared sentiment representations to align.
- F4b: text-vision complement gate. Vision can be heterogeneous, so this variant uses visual cues as a small gated complement to text-centered features instead of forcing similarity.

### Switches

F4a:

- `use_text_audio_homogeneity_loss = True`
- `loss_ta_homogeneity_weight = 0.03`
- `ta_homogeneity_temperature = 0.2`
- `ta_homogeneity_contrastive_weight = 0.5`

F4b:

- `use_text_vision_complement_gate = True`
- `tv_complement_alpha = 0.2`
- `tv_complement_hidden_dim = 50`

Both variants keep:

- `use_cg_mi_fusion = True`
- `use_mi_constraint = False`
- `use_token_alignment = True`
- `use_causal_gate_fusion = True`
- `use_dynamic_quality_fusion = False`

### Fast screening commands

```powershell
conda run -n DLF python train_f4_ta_homo_fast.py
conda run -n DLF python train_f4_tv_complement_fast.py
```

Read:

```powershell
Get-Content ".\result\fast\F4a-ta-homo-fast\normal\mosei.csv"
Get-Content ".\result\fast\F4b-tv-complement-fast\normal\mosei.csv"
```

Confirm switches:

```powershell
Select-String ".\log\fast\F4a-ta-homo-fast\DLF-mosei.log" -Pattern "F4 pair-aware|use_text_vision_complement_gate|BEST-RELOAD"
Select-String ".\log\fast\F4b-tv-complement-fast\DLF-mosei.log" -Pattern "F4 pair-aware|use_text_vision_complement_gate|BEST-RELOAD"
```

Decision rule: compare against F0 `42.82 / 43.29 / 80.90 / 80.56 / 62.35 / 67.39` and F3b `43.40 / 43.89 / 81.10 / 81.03 / 61.82 / 67.16`. Promote only if Corr or MAE improves without a clear Acc_2/F1 drop, or if Acc_7/Acc_5 improves while Corr/MAE stay near F0.

### Fast screening result

| Group | Acc_7 | Acc_5 | Acc_2 | F1 | Corr | MAE | Loss | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| F0-r4-fast-baseline | 42.82 | 43.29 | 80.90 | 80.56 | 62.35 | 67.39 | 67.43 | Reference |
| F3b-dqf-dropout-fast | 43.40 | 43.89 | 81.10 | 81.03 | 61.82 | 67.16 | 67.19 | Keep as the best current candidate |
| F4a-ta-homo-fast | 42.82 | 43.25 | 81.07 | 80.72 | 62.26 | 67.44 | 67.47 | Reject for now |
| F4b-tv-complement-fast | 42.48 | 42.82 | 81.12 | 81.00 | 61.70 | 67.59 | 67.54 | Reject for now |

Conclusion: F4a almost duplicates the fast baseline and does not justify a full run. F4b slightly improves Acc_2/F1, but it lowers Acc_7, Acc_5, Corr, MAE, and Loss, so it should not be retained as a mainline improvement. Keep the F4 implementation only as exploratory code for possible later redesign; do not include F4 in the next full experiment.

Current best candidate for one formal run is B1 + F3b. This combines the validated B1 switches with dynamic quality fusion and modality dropout, while keeping F2, F3d, and F4 disabled to avoid stacking weak or conflicting signals.

### Formal training command

```powershell
conda run -n DLF python train_b1_f3b_dqf_dropout_full.py
```

Read after training:

```powershell
Get-Content ".\result\innovation\B1-F3b-dqf-dropout-full\normal\mosei.csv"
Select-String ".\log\innovation\B1-F3b-dqf-dropout-full\DLF-mosei.log" -Pattern "Dynamic quality fusion|BEST-RELOAD|use_causal_gate_fusion"
```

Decision rule: compare against B1 full `53.60 / 55.18 / 85.88 / 85.76 / 76.23 / 53.67`. Save as a new main candidate only if it improves at least two of Acc_7, Acc_5, Acc_2/F1, Corr, and MAE without a severe drop in the remaining metrics. If Corr falls clearly while classification rises only slightly, keep it as an ablation result rather than the paper's main version.

### Formal training result

| Group | Acc_7 | Acc_5 | Acc_2 | F1 | Corr | MAE | Loss | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| B1-strong-r4-standard | 53.60 | 55.18 | 85.88 | 85.76 | 76.23 | 53.67 | 53.68 | Reference |
| B1-F3b-dqf-dropout-full | 53.77 | 55.29 | 85.80 | 85.69 | 76.22 | 53.62 | 53.62 | Keep as ablation only |

Conclusion: the module is active, but the full-run effect is too small to use as a main innovation. Acc_7, Acc_5, MAE, and Loss move slightly in the desired direction, while Acc_2, F1, and Corr fall slightly. Do not promote B1+F3b to a new standard baseline. This suggests the previous changes affect the tail fusion representation but are not strong enough to change the main representation learning dynamics.

## F5 - Dynamic Dominant-Modality Routing Fusion

### Idea

F5 stops tuning small auxiliary losses and tests one more aggressive architecture-level route inspired by KuDA and DMIC2. Instead of assuming language is always the dominant modality, the model learns sample-level routing scores for text, vision, audio, and common shared features. The dominant mixture then queries all modality tokens through cross-attention, and the updated modality tokens are fused into the final prediction representation.

This is intentionally a single-shot route: if F5b fails in fast screening, stop this method family and move to a different large module instead of tuning F5 variants.

### Switches

- `use_dynamic_dominant_routing_fusion = True`
- `ddrf_hidden_dim = 50`
- `ddrf_num_heads = 5`
- `ddrf_temperature = 0.7`
- `ddrf_text_prior = 0.0`
- `ddrf_dropout = 0.1`

F5b keeps:

- `use_cg_mi_fusion = True`
- `use_mi_constraint = False`
- `use_token_alignment = True`

F5b disables:

- `use_causal_gate_fusion = False`
- `use_dynamic_quality_fusion = False`
- `use_text_audio_homogeneity_loss = False`
- `use_text_vision_complement_gate = False`

### Fast screening command

```powershell
conda run -n DLF python train_f5b_dominant_routing_fast.py
```

Read after training:

```powershell
Get-Content ".\result\fast\F5b-dominant-routing-fast\normal\mosei.csv"
Select-String ".\log\fast\F5b-dominant-routing-fast\DLF-mosei.log" -Pattern "F5 dominant routing|BEST-RELOAD|use_dynamic_dominant_routing_fusion"
```

Decision rule: compare against F0 fast `42.82 / 43.29 / 80.90 / 80.56 / 62.35 / 67.39` and the best prior fast candidate F3b `43.40 / 43.89 / 81.10 / 81.03 / 61.82 / 67.16`. Continue only if F5b clearly improves at least two of Acc_7, Acc_5, Corr, and MAE while keeping Acc_2/F1 near F0. If it is flat or worse, abandon F5 and switch to a new method family.

### Fast screening result

| Group | Acc_7 | Acc_5 | Acc_2 | F1 | Corr | MAE | Loss | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| F0-r4-fast-baseline | 42.82 | 43.29 | 80.90 | 80.56 | 62.35 | 67.39 | 67.43 | Reference |
| F3b-dqf-dropout-fast | 43.40 | 43.89 | 81.10 | 81.03 | 61.82 | 67.16 | 67.19 | Previous best fast candidate |
| F5b-dominant-routing-fast | 44.37 | 44.90 | 81.23 | 81.19 | 62.46 | 66.45 | 66.45 | Promote to full training |

Conclusion: F5b is the first clearly positive fast-screening result after B1. It improves every tracked metric over F3b, and it also beats F0 on Acc_7, Acc_5, Acc_2, F1, Corr, MAE, and Loss. The switch log confirms the intended route is active: `use_dynamic_dominant_routing_fusion=True`, `use_causal_gate_fusion=False`, `use_dynamic_quality_fusion=False`.

Decision: keep and archive F5b as a promising candidate. Do not tune more F5 variants yet. The next step is a single full MOSEI run to check whether the fast-screening gain survives normal training.

### Formal training command

```powershell
conda run -n DLF python train_f5b_dominant_routing_full.py
```

Read after training:

```powershell
Get-Content ".\result\innovation\F5b-dominant-routing-full\normal\mosei.csv"
Select-String ".\log\innovation\F5b-dominant-routing-full\DLF-mosei.log" -Pattern "F5 dominant routing|BEST-RELOAD|use_dynamic_dominant_routing_fusion"
```

Full-run decision rule: compare against B1 full `53.60 / 55.18 / 85.88 / 85.76 / 76.23 / 53.67`. If F5b improves at least two of Acc_7, Acc_5, Corr, and MAE while keeping Acc_2/F1 close to B1, promote it to the new main candidate. If the full run is flat despite the fast gain, keep it as a strong ablation and switch method families.

### Formal training result

| Group | Acc_7 | Acc_5 | Acc_2 | F1 | Corr | MAE | Loss | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| B1-strong-r4-standard | 53.60 | 55.18 | 85.88 | 85.76 | 76.23 | 53.67 | 53.68 | Previous standard baseline |
| B1-F3b-dqf-dropout-full | 53.77 | 55.29 | 85.80 | 85.69 | 76.22 | 53.62 | 53.62 | Ablation only |
| F5b-dominant-routing-full | 54.02 | 55.42 | 85.97 | 85.95 | 76.63 | 53.34 | 53.37 | New main candidate |

Conclusion: F5b transfers from fast screening to full training. It improves every tracked metric over B1, with the clearest gains on Acc_7, Corr, MAE, and Loss. Keep F5b as the current main candidate and archive this state.

Next training plan: do not tune small F5 hyperparameters immediately. First confirm whether the F5b gain is stable with one additional full-seed validation. If the second full run stays above B1 on most metrics, then treat F5b as the paper's main improved framework and move to a new, complementary large module only if more target margin is still needed.

Recommended next command:

```powershell
conda run -n DLF python train_f5b_dominant_routing_full_seed2222.py
```

Read after training:

```powershell
Get-Content ".\result\innovation\F5b-dominant-routing-full-s2222\normal\mosei.csv"
Select-String ".\log\innovation\F5b-dominant-routing-full-s2222\DLF-mosei.log" -Pattern "F5 dominant routing|BEST-RELOAD|use_dynamic_dominant_routing_fusion"
```

### Second full-seed result

| Group | Seed | Acc_7 | Acc_5 | Acc_2 | F1 | Corr | MAE | Loss | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| B1-strong-r4-standard | 1111 | 53.60 | 55.18 | 85.88 | 85.76 | 76.23 | 53.67 | 53.68 | Reference |
| F5b-dominant-routing-full | 1111 | 54.02 | 55.42 | 85.97 | 85.95 | 76.63 | 53.34 | 53.37 | Positive |
| F5b-dominant-routing-full-s2222 | 2222 | 53.66 | 55.27 | 85.44 | 85.37 | 76.68 | 53.45 | 53.42 | Mixed |
| F5b two-run average | 1111/2222 | 53.84 | 55.35 | 85.71 | 85.66 | 76.66 | 53.40 | 53.40 | Candidate, not final baseline |

Conclusion: F5b is stable on Corr and MAE, and it keeps small Acc_7/Acc_5 gains on average. However, the second seed lowers Acc_2 and F1 below B1, so F5b should not yet replace B1 as the unconditional standard baseline for all future experiments. Keep B1 as the official comparison baseline, and keep F5b as the current main candidate framework.

Next direction: keep F5b's routing architecture, but add a classification-stability mechanism rather than changing routing hyperparameters. The target is to preserve F5b's Corr/MAE gain while recovering Acc_2/F1. The next experiment should be a single focused route, such as polarity-aware calibration on top of F5b, and should be abandoned if it does not recover Acc_2/F1 quickly.

## F6 - Dynamic Modality Graph Fusion

### Idea

F6 follows the next-stage improvement plan and moves from dynamic routing to dynamic graph interaction. It treats text, vision, audio, and common shared features as graph nodes, learns sample-specific directed edge weights, performs lightweight message passing, and uses graph readout as the final fusion representation.

This route is larger than F5b because it changes the interaction structure, not only the modality weighting. It is inspired by GSIFN/SSU-style structure-aware fusion and DMIC2-style sample-level modality relations.

### Switches

- `use_dynamic_modality_graph_fusion = True`
- `dmgf_hidden_dim = 50`
- `dmgf_num_layers = 2`
- `dmgf_dropout = 0.1`
- `dmgf_disagreement_scale = 0.3`

F6 keeps:

- `use_cg_mi_fusion = True`
- `use_mi_constraint = False`
- `use_token_alignment = True`

F6 disables:

- `use_causal_gate_fusion = False`
- `use_dynamic_quality_fusion = False`
- `use_dynamic_dominant_routing_fusion = False`
- `use_text_audio_homogeneity_loss = False`
- `use_text_vision_complement_gate = False`

### Fast screening command

```powershell
conda run -n DLF python train_f6_dynamic_graph_fast.py
```

Read after training:

```powershell
Get-Content ".\result\fast\F6-dynamic-graph-fast\normal\mosei.csv"
Select-String ".\log\fast\F6-dynamic-graph-fast\DLF-mosei.log" -Pattern "F6 modality graph|BEST-RELOAD|use_dynamic_modality_graph_fusion"
```

Decision rule: compare first against F5b fast `44.37 / 44.90 / 81.23 / 81.19 / 62.46 / 66.45`. If F6 does not clearly improve Acc_7, Acc_5, or MAE, do not tune F6. Switch to F7 affective semantic token. If F6 is better than F5b fast on at least two core metrics and does not hurt Acc_2/F1, then create a full-training script.

### Training entry cleanup

Removed obsolete entrypoints for failed or non-mainline routes: F1, F2, F3, F4, and the B1+F3b full script. Kept B1, generic fast screening, ablation scripts, and F5b scripts for reproducible comparison and rollback.

### Fast screening result

| Group | Acc_7 | Acc_5 | Acc_2 | F1 | Corr | MAE | Loss | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| F0-r4-fast-baseline | 42.82 | 43.29 | 80.90 | 80.56 | 62.35 | 67.39 | 67.43 | Reference |
| F5b-dominant-routing-fast | 44.37 | 44.90 | 81.23 | 81.19 | 62.46 | 66.45 | 66.45 | Best fast candidate |
| F6-dynamic-graph-fast | 42.78 | 43.29 | 81.01 | 80.68 | 61.81 | 67.56 | 67.58 | Reject |

Conclusion: F6 was active (`use_dynamic_modality_graph_fusion=True`) but did not beat F5b fast on any core target. Acc_7, Acc_5, Corr, MAE, and Loss are all worse than F5b, and the small Acc_2/F1 movement is not enough to justify a full run. Do not tune F6 further; keep it only as a failed large-route experiment.

## F7 - Affective Semantic Token Fusion

### Idea

F7 switches from graph weighting to nonverbal affective semantic tokenization. It is inspired by DEVA's textual emotional description direction and MEMMI's text-guided nonverbal enhancement: audio, vision, and shared common features are condensed into a small set of learnable affective tokens, then the text-centered representation reads these tokens before final prediction.

This route is more suitable for a paper innovation claim than another small gate because it changes the semantic role of nonverbal modalities: instead of treating audio/vision only as raw complementary vectors, it creates an intermediate affective semantic layer.

### Switches

- `use_affective_semantic_token_fusion = True`
- `astf_num_tokens = 4`
- `astf_num_heads = 5`
- `astf_hidden_dim = 50`
- `astf_dropout = 0.1`
- `astf_residual_alpha = 0.8`

F7 keeps:

- `use_cg_mi_fusion = True`
- `use_mi_constraint = False`
- `use_token_alignment = True`

F7 disables:

- `use_causal_gate_fusion = False`
- `use_dynamic_quality_fusion = False`
- `use_dynamic_dominant_routing_fusion = False`
- `use_dynamic_modality_graph_fusion = False`
- `use_text_audio_homogeneity_loss = False`
- `use_text_vision_complement_gate = False`

### Fast screening command

```powershell
conda run -n DLF python train_f7_affective_token_fast.py
```

Read after training:

```powershell
Get-Content ".\result\fast\F7-affective-token-fast\normal\mosei.csv"
Select-String ".\log\fast\F7-affective-token-fast\DLF-mosei.log" -Pattern "F7 affective semantic token|BEST-RELOAD|use_affective_semantic_token_fusion"
```

Decision rule: compare against F5b fast `44.37 / 44.90 / 81.23 / 81.19 / 62.46 / 66.45`, not only F0. Promote F7 only if it improves at least two of Acc_7, Acc_5, Corr, and MAE while keeping Acc_2/F1 close to F5b. If it is flat or worse, do not tune token count/dropout first; move to the more aggressive two-stage denoise/complement route.

### Fast screening result

| Group | Acc_7 | Acc_5 | Acc_2 | F1 | Corr | MAE | Loss | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| F0-r4-fast-baseline | 42.82 | 43.29 | 80.90 | 80.56 | 62.35 | 67.39 | 67.43 | Reference |
| F5b-dominant-routing-fast | 44.37 | 44.90 | 81.23 | 81.19 | 62.46 | 66.45 | 66.45 | Best fast candidate |
| F7-affective-token-fast | 43.87 | 44.28 | 79.97 | 80.04 | 61.42 | 67.45 | 67.44 | Reject |

Conclusion: F7 was active (`use_affective_semantic_token_fusion=True`) but did not beat F5b fast. It also lowered Acc_2/F1, which suggests that a final-fusion semantic token layer is too late in the DLF pipeline and is partly absorbed by the strong text-centered backbone. Do not continue F7 tuning as the next step.

## F8 - Two-Stage Denoise-Complement Integration

### Idea

F8 moves the intervention point earlier. Instead of adding another final fusion head, it edits the encoded sequence features immediately after `encoder_s` and `encoder_c`, before reconstruction, shared/specific alignment, low-level heads, LFA cross-modal attention, high-level heads, and final fusion.

The module follows the TMDC/SMCIR-style idea: first diagnose sample-level modality quality and denoise each sequence, then use text-guided context to complement audio and vision. This makes the module hard to bypass because the refined sequences become inputs to the rest of the DLF flow.

### Switches

- `use_two_stage_denoise_complement = True`
- `tdc_num_heads = 5`
- `tdc_hidden_dim = 50`
- `tdc_dropout = 0.1`
- `tdc_denoise_alpha = 0.5`
- `tdc_complement_alpha = 0.5`

F8 keeps:

- `use_cg_mi_fusion = True`
- `use_mi_constraint = False`
- `use_token_alignment = True`

F8 disables:

- `use_causal_gate_fusion = False`
- `use_dynamic_quality_fusion = False`
- `use_dynamic_dominant_routing_fusion = False`
- `use_dynamic_modality_graph_fusion = False`
- `use_affective_semantic_token_fusion = False`
- `use_text_audio_homogeneity_loss = False`
- `use_text_vision_complement_gate = False`

### Fast screening command

```powershell
conda run -n DLF python train_f8_denoise_complement_fast.py
```

Read after training:

```powershell
Get-Content ".\result\fast\F8-denoise-complement-fast\normal\mosei.csv"
Select-String ".\log\fast\F8-denoise-complement-fast\DLF-mosei.log" -Pattern "F8 two-stage denoise-complement|BEST-RELOAD|use_two_stage_denoise_complement"
```

Decision rule: compare against F5b fast `44.37 / 44.90 / 81.23 / 81.19 / 62.46 / 66.45`. F8 should be promoted only if it improves at least two of Acc_7, Acc_5, Corr, and MAE without a large Acc_2/F1 drop. If it fails, the next route should change the optimization target, not only the module structure.

### Fast screening result

| Group | Acc_7 | Acc_5 | Acc_2 | F1 | Corr | MAE | Loss | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| F0-r4-fast-baseline | 42.82 | 43.29 | 80.90 | 80.56 | 62.35 | 67.39 | 67.43 | Reference |
| F5b-dominant-routing-fast | 44.37 | 44.90 | 81.23 | 81.19 | 62.46 | 66.45 | 66.45 | Best fast candidate |
| F8-denoise-complement-fast | 43.36 | 43.61 | 80.60 | 80.64 | 61.61 | 67.45 | 67.40 | Reject |

Conclusion: F8 was active (`use_two_stage_denoise_complement=True`) and injected before reconstruction, low-level heads, LFA, high-level heads, and final fusion, so this was not a shallow attachment failure. It still did not beat F5b fast, and it did not even clearly beat F0 on Corr/MAE. Do not run a full F8 experiment.

Interpretation: F6/F7/F8 show that changing fusion topology alone is not enough in this project. The metrics remain close because the strong text/LFA backbone and the current regression-centered loss absorb many structural changes. The next route should change the optimization signal so that training directly cares about ordinal classification boundaries and polarity stability, not only L1-style regression loss.

## F9 - Ordinal Polarity-Aware Optimization

### Idea

F9 should keep the strongest structural candidate as the comparison anchor and change the training objective. The module should add auxiliary ordinal/polarity supervision on top of existing logits, so the model is pushed to improve Acc_7, Acc_5, Acc_2, and F1 while preserving Corr/MAE.

Recommended design:

- keep B1 as the official comparison baseline;
- keep F5b as the strongest structural candidate;
- add an optional ordinal classification head or differentiable ordinal-bin loss from `output_logit`;
- add a polarity consistency loss around the zero boundary;
- log every auxiliary loss term separately so it is clear that the new route affects optimization, not just architecture.

### Next fast-screening decision rule

Promote only if F9 improves Acc_2/F1 or Acc_7/Acc_5 over F5b fast without worsening MAE by more than a small margin. If F9 improves classification but hurts Corr/MAE, use it as an ablation only.

### Route update

F9 is not implemented for now. The user judged that optimization-target exploration has limited paper value and requested a return to module or architecture upgrades. The next route therefore avoids tail-level small changes and focuses on replacing a core DLF component.

## F10 - Core LFA Replacement

### Idea

F10 targets the core Language-Focused Attractor rather than the final fusion tail. It replaces the original high-level path:

- `trans_l_mem`
- `trans_l_with_a + trans_a_mem`
- `trans_l_with_v + trans_v_mem`

with a language-guided interaction module inspired by ALMT/TETFN-style text-guided nonverbal focusing. The new module uses language self-attention, text-to-audio attention, text-to-vision attention, and a text-to-nonverbal bridge. It produces the three high-level features that the original DLF heads consume: text, audio-guided, and vision-guided representations.

This is a core replacement because when `use_core_lfa_upgrade=True`, the old LFA interaction path is bypassed. The downstream high-level heads and final fusion remain unchanged, so the experiment isolates whether replacing LFA itself helps.

### Switches

- `use_core_lfa_upgrade = True`
- `clfa_num_heads = 5`
- `clfa_hidden_dim = 50`
- `clfa_dropout = 0.1`
- `clfa_text_alpha = 0.5`
- `clfa_nonverbal_alpha = 0.8`

F10 keeps:

- `use_cg_mi_fusion = True`
- `use_mi_constraint = False`
- `use_token_alignment = True`

F10 disables:

- `use_causal_gate_fusion = False`
- `use_dynamic_quality_fusion = False`
- `use_dynamic_dominant_routing_fusion = False`
- `use_dynamic_modality_graph_fusion = False`
- `use_affective_semantic_token_fusion = False`
- `use_two_stage_denoise_complement = False`

### Fast screening command

```powershell
conda run -n DLF python train_f10_core_lfa_fast.py
```

Read after training:

```powershell
Get-Content ".\result\fast\F10-core-lfa-fast\normal\mosei.csv"
Select-String ".\log\fast\F10-core-lfa-fast\DLF-mosei.log" -Pattern "F10 core LFA upgrade|BEST-RELOAD|use_core_lfa_upgrade"
```

Decision rule: compare against F5b fast `44.37 / 44.90 / 81.23 / 81.19 / 62.46 / 66.45`. F10 is worth keeping if it improves at least two of Acc_7, Acc_5, Corr, and MAE, or if it clearly beats F0 while preserving Acc_2/F1 and offers a stronger architecture story. If F10 is weak, the next architecture route should replace or augment the shared/specific disentanglement encoders rather than LFA.

### Fast screening result

| Group | Acc_7 | Acc_5 | Acc_2 | F1 | Corr | MAE | Loss | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| F0-r4-fast-baseline | 42.82 | 43.29 | 80.90 | 80.56 | 62.35 | 67.39 | 67.43 | Reference |
| F5b-dominant-routing-fast | 44.37 | 44.90 | 81.23 | 81.19 | 62.46 | 66.45 | 66.45 | Best structural fast candidate |
| F10-core-lfa-fast | 42.99 | 43.38 | 81.40 | 81.26 | 63.22 | 66.65 | 66.63 | Keep as core-architecture candidate |

Conclusion: F10 was active (`use_core_lfa_upgrade=True`) and directly replaced the original LFA path. It does not beat F5b on Acc_7, Acc_5, MAE, or Loss, but it improves Acc_2, F1, and Corr over F5b fast while also beating F0 on every metric except Acc_5 by only a small margin. Keep F10 as a meaningful core replacement candidate and run one full MOSEI experiment to check whether the binary-stability and Corr gains survive normal training.

### Formal training command

```powershell
conda run -n DLF python train_f10_core_lfa_full.py
```

Read after training:

```powershell
Get-Content ".\result\innovation\F10-core-lfa-full\normal\mosei.csv"
Select-String ".\log\innovation\F10-core-lfa-full\DLF-mosei.log" -Pattern "F10 core LFA upgrade|BEST-RELOAD|use_core_lfa_upgrade"
```

Full-run decision rule: compare against B1 full `53.60 / 55.18 / 85.88 / 85.76 / 76.23 / 53.67` and F5b full seed1111 `54.02 / 55.42 / 85.97 / 85.95 / 76.63 / 53.34`. Promote F10 only if the full run keeps the Acc_2/F1/Corr advantage without sacrificing Acc_7/Acc_5 too much. If it only improves Corr but loses classification, keep it as an architecture ablation rather than the main method.

### Formal training result

| Group | Seed | Acc_7 | Acc_5 | Acc_2 | F1 | Corr | MAE | Loss | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| B1-strong-r4-standard | 1111 | 53.60 | 55.18 | 85.88 | 85.76 | 76.23 | 53.67 | 53.68 | Official baseline |
| F5b-dominant-routing-full | 1111 | 54.02 | 55.42 | 85.97 | 85.95 | 76.63 | 53.34 | 53.37 | Strong routing candidate |
| F10-core-lfa-full | 1111 | 54.26 | 55.78 | 85.69 | 85.65 | 76.99 | 53.12 | 53.10 | Keep as core LFA candidate |

Conclusion: F10 should be kept. It improves B1 on Acc_7, Acc_5, Corr, MAE, and Loss, and it also beats F5b seed1111 on Acc_7, Acc_5, Corr, MAE, and Loss. The weakness is Acc_2/F1, where F10 is slightly below B1 and F5b. This means F10 is not yet a final all-metric replacement, but it is the strongest architecture-level result so far for fine-grained/regression-oriented metrics.

Interpretation: replacing the core LFA path is more promising than adding tail-level fusion modules. The next planning step should be interactive rather than another blind experiment. The key decision is whether to consolidate around F10 as the paper's architectural innovation and search for a complementary way to recover Acc_2/F1, or to first validate F10 stability with another seed.
