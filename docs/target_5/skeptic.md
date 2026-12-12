# Target 5 — Skeptic's Plot Report

Module 3/4: The Doorbell That Reads Your Hand  
Role: Skeptic — Rafi Sojan S (proposed rotation; team confirmation pending)

## 1. Aim

Review whether the QAT method, accuracy plot, and reported recovery are supported by the source data.

## 2. Scope of the evidence

Each width starts from the saved float model, uses the same 120 held-out windows, and follows the same 15-epoch Adam schedule. The regenerated normalization and 300-window calibration match Targets 2 and 3. The accuracy plot, classwise gain chart, and confusion panels agree with the saved result table and [`classwise_comparison.csv`](../../artifacts/target_5/classwise_comparison.csv). The largest aggregate change is not uniform: at 2 bits, circle and tilt account for 23 of the 38 added correct windows. Identical archive sizes across widths confirm the current int8 container does not realize sub-byte storage.

## 3. Plot-by-plot skeptical review

QAT2 reached 107/120 (89.2%) versus PTQ2's 69/120 (57.5%), a 31.7 percentage-point increase. QAT6 tied PTQ6 at 114/120. QAT2 class counts are idle 20, wave 19, circle 17, shake 12, knock 19, and tilt 20 correct out of 20 each.

![PTQ/QAT accuracies and float baseline.](../../artifacts/target_5/ptq_vs_qat.png)

The STE expression `x + (q - x).detach()` returns `q` in the forward pass, while autograd differentiates through the undetached `x` term with derivative 1. This is a surrogate gradient; clipping and rounding do not have this derivative mathematically.

## 4. Prediction → measurement → gap

| Stage | Record |
|---|---|
| Prediction | Pre-run forecast floors 95/95/90/85/70% at 8/6/4/3/2 bits and at least +10 pp for QAT2. |
| Evidence | 95.8/95.0/94.2/95.8/89.2%; QAT2 improved by 31.7 pp. |
| Gap | All listed thresholds were met. The forecast was an analyst estimate, not a team-submitted prediction. |

## 5. Skeptic's finding

The evidence supports a large 2-bit recovery on this fixed split, not generalization beyond it. Target 6 later established that the selected QAT2 model's C-kernel board answers match the NumPy reference 120/120; ANSI/SIMD match the C outputs on 119/120. Independent data or multiple generator seeds are still needed before choosing a deployment width. QAT does not reduce the current NPZ archive because weights remain stored as int8.

## 6. Unresolved checks

- Repeat QAT with predeclared seeds and calibration sensitivities, then evaluate on a new held-out seed before declaring a robust low-bit result.
- Repeat evaluation with predeclared seeds and new held-out data before treating the QAT2 board score as representative.
- Keep STE limitations explicit: it passes identity gradients through a clipped, rounded forward operation.
