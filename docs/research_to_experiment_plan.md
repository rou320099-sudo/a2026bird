# Research to Experiment Plan

This document maps `knowledge_base/multimodal_sentiment_analysis/` into the next DLF experiment stages. The goal is to turn paper ideas into small, testable modules before spending full MOSEI training time.

## Current Baseline

- Baseline: `B1-strong-r4-standard`
- Full MOSEI result: `53.60 / 55.18 / 85.88 / 85.76 / 76.23 / 53.67`
- Kept switches: `use_cg_mi_fusion=True`, `use_mi_constraint=False`, `use_token_alignment=True`, `use_causal_gate_fusion=True`
- Fast reference: `F0-r4-fast-baseline`, result `42.82 / 43.29 / 80.90 / 80.56 / 62.35 / 67.39`

## Knowledge Base Signals

| Paper direction | Knowledge base files | Transferable idea for this repo |
| --- | --- | --- |
| Dynamic modality dominance | `papers/kuda-2024.md`, `papers/dmic2-2026.md` | Replace fixed text dominance with sample-level modality contribution estimation. |
| Uncertainty-aware fusion | `papers/dfmu-2025.md`, `papers/u-moe-2026.md` | Use disagreement/uncertainty to down-weight unreliable modality signals. |
| Modality competition | `papers/pase-2026.md` | Treat modality imbalance as a contribution calibration problem. |
| Modality-aware disentanglement | `papers/mdf-2026.md`, `papers/tpin-2025.md` | Model text-audio and text-vision relations differently instead of one generic shared/specific rule. |
| Missing/noisy robustness | `papers/recap-2026.md`, `papers/tmdc-2026.md`, `papers/smcir-2026.md` | Add missing/noisy modality checks to support robustness claims. |
| Affective textualization | `papers/deva-2025.md` | Later-stage option: enrich nonverbal features with affective semantic descriptions. |

## F3: Dynamic Quality Fusion

F3 is the next main experiment. It adds a sample-level modality quality estimator over language, vision, audio, and common shared features.

Implementation principle:

- Keep B1 token alignment and keep MI constraint disabled.
- Replace the final fusion input with dynamic quality fusion.
- Use unimodal/common prediction disagreement as a light uncertainty signal.
- Keep the module switch-controlled and default off.

Fast experiments:

```powershell
conda run -n DLF python train_f3_dqf_fast.py
conda run -n DLF python train_f3_dqf_dropout_fast.py
conda run -n DLF python train_f3_dqf_uncertainty_fast.py
conda run -n DLF python train_f3_dqf_residual_fast.py
conda run -n DLF python train_f3_dqf_residual_a05_fast.py
```

Read results:

```powershell
Get-Content ".\result\fast\F3a-dqf-fast\normal\mosei.csv"
Get-Content ".\result\fast\F3b-dqf-dropout-fast\normal\mosei.csv"
Get-Content ".\result\fast\F3c-dqf-uncertainty-fast\normal\mosei.csv"
Get-Content ".\result\fast\F3d-dqf-residual-a03-fast\normal\mosei.csv"
Get-Content ".\result\fast\F3d-dqf-residual-a05-fast\normal\mosei.csv"
```

Confirm switches:

```powershell
Select-String ".\log\fast\F3a-dqf-fast\DLF-mosei.log" -Pattern "Dynamic quality fusion|use_dynamic_quality_fusion|BEST-RELOAD"
Select-String ".\log\fast\F3b-dqf-dropout-fast\DLF-mosei.log" -Pattern "Dynamic quality fusion|use_dynamic_quality_fusion|BEST-RELOAD"
Select-String ".\log\fast\F3c-dqf-uncertainty-fast\DLF-mosei.log" -Pattern "Dynamic quality fusion|use_dynamic_quality_fusion|BEST-RELOAD"
```

Promotion rule:

- Promote to full training only if Acc_2/F1 do not drop and at least two of Acc_7, Acc_5, Corr, and MAE improve over F0.
- If only MAE/Corr improve but Acc_2/F1 drop, keep as analysis material but do not run full.
- If F3a/F3b/F3c are all flat, move to F4 instead of tuning small weights.
- F3d residual blend with `alpha=0.3/0.5` failed to recover Corr. Stop tuning F3 for now and move to F4.

## F4: Modality-Pair Aware Disentanglement

Use this after F3d. F3 produced a real but incomplete signal; F3d failed to stabilize Corr, so the next route should change the representation structure rather than tune dynamic quality weights.

Knowledge base source: `MDF-2026`, `TPIN-2025`, and `CMDAF-2024`.

Hypothesis:

- Text-audio is often more homogeneous in affective tone.
- Text-vision is more heterogeneous and may need complement/enhancement rather than forced similarity.

Planned experiments:

- `F4a`: text-audio homogeneity alignment only.
- `F4b`: text-vision heterogeneity/complement gate only.
- `F4c`: combine text-audio homogeneity and text-vision complement gate if either standalone variant is promising.

Fast commands:

```powershell
conda run -n DLF python train_f4_ta_homo_fast.py
conda run -n DLF python train_f4_tv_complement_fast.py
```

Read results:

```powershell
Get-Content ".\result\fast\F4a-ta-homo-fast\normal\mosei.csv"
Get-Content ".\result\fast\F4b-tv-complement-fast\normal\mosei.csv"
```

## F5: Robustness Evaluation

Use this after one architecture module has a promising full result.

Knowledge base source: `RECAP-2026`, `TMDC-2026`, `SMCIR-2026`, `U-MoE-2026`.

Goal:

- Add missing/noisy modality evaluation as paper support.
- The first version can be evaluation-only, without claiming a new missing-modality benchmark.

Suggested checks:

- Drop audio at test time.
- Drop vision at test time.
- Drop audio+vision at test time.
- Add mild noise to audio/vision features if the data loader path makes this easy.

## Recording Rule

Every module gets:

- A switch-controlled implementation.
- A fast script.
- A full script only after fast screening passes.
- A section in `docs/experiment_log.md`.
- A git tag for code readiness and another tag for result decision.
