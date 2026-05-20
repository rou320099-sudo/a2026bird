# Version Archive

This file records the main recoverable experiment versions. Use it as the first
place to check before reverting or branching for a new experiment.

## How to Ask for Rollback

Use one of these forms:

- "回到 B1 基线版本"
- "回到 F5b-full-positive"
- "基于 F10 当前主线新建一个分支继续实验"
- "撤销最近一次实验代码，保留实验日志"

Before a rollback, check whether there are uncommitted changes. If there are,
save them first or explicitly discard them.

## Important Recovery Points

| Version | Git ref | Role | Metrics / Decision |
| --- | --- | --- | --- |
| B1-strong-r4-standard | tag `B1-strong-r4-standard` | Official R4 comparison baseline | Full seed1111: Acc_7 53.60, Acc_5 55.18, Acc_2 85.88, F1 85.76, Corr 76.23, MAE 53.67. Keep as the stable comparison baseline. |
| F5b-full-positive | tag `F5b-full-positive` | Strong dynamic routing candidate | Full seed1111: Acc_7 54.02, Acc_5 55.42, Acc_2 85.97, F1 85.95, Corr 76.63, MAE 53.34. Keep as the strongest previous structural candidate, especially for Acc_2/F1. |
| F10-core-lfa-mainline | tag `F10-core-lfa-mainline` | Current core LFA replacement candidate | Full seed1111: Acc_7 54.26, Acc_5 55.78, Acc_2 85.69, F1 85.65, Corr 76.99, MAE 53.12. Keep as current mainline for architecture-level innovation. |

## Rejected / Ablation-Only Routes

| Version | Decision |
| --- | --- |
| R5 reliability / prealign | Switches were active, but the route did not improve enough. Keep only as a failed-record reference. |
| F1 stable disentangle contrastive | Fast screening was weak. Reject as mainline. |
| F2 sentiment intensity calibration | Weak positive only. Keep as ablation idea, not mainline. |
| F3 dynamic quality fusion | F3b was mildly positive in fast screening but weak in full training. Keep only for comparison. |
| F4 pair-aware routes | Fast screening did not provide a meaningful improvement. Reject. |
| F6 dynamic modality graph fusion | Active but weak. Reject. |
| F7 affective semantic token fusion | Active but hurt Acc_2/F1. Reject. |
| F8 two-stage denoise-complement fusion | Active but weaker than F5b/F0 on key metrics. Reject. |

## Current Strategic Reading

F10 is the best current mainline because it changes the core LFA path rather
than adding a shallow tail module. Its weakness is binary classification
stability. F5b is the strongest complementary route because it helps Acc_2/F1
more than F10.

The next large-module experiments should therefore start from either:

1. F10 as the architecture mainline, then recover Acc_2/F1 with a complementary
   decision or routing module.
2. B1 as the conservative baseline, then replace one core component with a
   larger semantic-guided module.

Small tail-only losses and tiny fusion adapters should be avoided unless they
serve a clear ablation story.
