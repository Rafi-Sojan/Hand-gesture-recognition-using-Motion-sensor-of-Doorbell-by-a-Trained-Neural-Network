# Target 3 — Measurer's Plot Report

Module 3/4: The Doorbell That Reads Your Hand  
Role: Measurer — R John Niranjan (proposed rotation; team confirmation pending)

## 1. Aim

Measure 8-bit quantisation error and compare int8/int32-accumulation predictions with the saved float model on the fixed 120-window held-out split.

## 2. Method and measurement basis

Loaded the saved Team 24 float archive, regenerated the deterministic training and held-out windows, and verified that the float confusion matrix exactly matched the Target 2 artifact. Calibrated activation maxima on the notebook's seeded 300-window training-only sample. Applied per-tensor symmetric weights, int32 biases in input_scale * weight_scale units, int32 accumulations, and the float32 requantisation formula documented for the firmware's plain C kernel. Measurement environment: CPython 3.11.18, NumPy 2.2.6.

## 3. Plot-by-plot observations and interpretation

The [accuracy/agreement chart](../../artifacts/target_3/plots/accuracy_and_agreement.png) shows 113/120 (94.2%) correct for PTQ8 versus 114/120 (95.0%) for float, with 119/120 matching float predictions. The [confusion matrices](../../artifacts/target_3/plots/confusion_float_vs_ptq8.png) isolate the one differing answer: held-out sequence position 101 (window ID 21, true shake), where float predicted shake and PTQ predicted knock.

The [weight comparison](../../artifacts/target_3/plots/weights_float_vs_ptq8.png) shows the dequantized values along the float identity line. Its residual distribution and [half-step chart](../../artifacts/target_3/plots/weight_error_vs_half_step.png) show the rounding error remains bounded; the [residual histograms](../../artifacts/target_3/plots/weight_error_distribution.png) show its distribution in step units. Maximum absolute errors were 0.00115764, 0.00173095, and 0.00213344 for layers 0, 1, and 2. The [calibration coverage plot](../../artifacts/target_3/plots/activation_calibration_coverage.png) shows the nine held-out input values beyond the calibration maximum and no later-layer range exceedance. Detailed values are in [layer_quantization_metrics.csv](../../artifacts/target_3/layer_quantization_metrics.csv).

## 4. Prediction → measurement → gap

| Stage | Record |
|---|---|
| Prediction | At least 95% accuracy, at least 95% float answer agreement, and max weight error no more than half a scale step; forecast recorded before measurement, not submitted by the team. |
| Measurement | 94.2% accuracy, 99.2% answer agreement, and all three max errors below the half-scale bound. |
| Gap | Accuracy was 0.8 percentage points below forecast; agreement exceeded forecast by 4.2 points; weight error stayed within forecast. |

## 5. Measurer's finding

The int8 path is close to the float baseline but differs on one low-margin held-out decision. It meets the answer-agreement and rounding-error forecasts, but not the 95% accuracy floor. Hidden-layer requantisation uses float32 multipliers, so the measured path is integer-accumulation inference rather than a strictly integer-only computation.

## 6. Measurement limitations

This is one deterministic synthetic split, not a physical sensor or board measurement. The saved Target 2 model was reused rather than retrained in the temporary measurement runtime. The regenerated normalization and confusion matrix matched the saved evidence exactly. See [quantization_summary.json](../../artifacts/target_3/quantization_summary.json) and the [audit log](audit_log.md).
