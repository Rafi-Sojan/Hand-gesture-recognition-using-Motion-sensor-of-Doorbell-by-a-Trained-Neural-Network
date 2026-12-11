# Target 3 — Skeptic's Plot Report

Module 3/4: The Doorbell That Reads Your Hand  
Role: Skeptic — Ram Charan Ravulapalli (proposed rotation; team confirmation pending)

## 1. Aim

Check the quantiser and integer-forward claims against the implementation, calibration data, held-out outputs, and exporter contract.

## 2. Scope of the evidence

The same saved float archive, normalization arrays, Team 24 training windows, and 120 held-out windows were used. The regenerated held-out confusion matrix matches Target 2 exactly. Calibration used 300 training windows and did not use held-out labels or values to select its ranges.

## 3. Plot-by-plot skeptical review

The [confusion comparison](../../artifacts/target_3/plots/confusion_float_vs_ptq8.png) confirms 119/120 top-1 matches and one change at held-out sequence position 101 (window ID 21), a true shake classified as knock by PTQ8. The plotted output margin is only a diagnostic: quantized logits are approximate and are not calibrated confidence.

The [weight residual plots](../../artifacts/target_3/plots/weight_error_vs_half_step.png) and [error distributions](../../artifacts/target_3/plots/weight_error_distribution.png) support the half-step bound. The [calibration coverage chart](../../artifacts/target_3/plots/activation_calibration_coverage.png) shows only nine normalized held-out input elements above the training calibration maximum and no later-layer float activation exceedance. The code uses symmetric zero-point-0 weights, int8 inputs and weights, int32 operands and biases, and the documented layer requantisation order. The reviewed path uses float32 multipliers for hidden-layer requantisation and float32 final scores; describe it as int32-accumulation inference, not a strictly integer-only end-to-end path. Its arithmetic mirrors the firmware's plain C kernel; the ESP-NN kernels use a different fixed-point requantisation and remain untested.

## 4. Prediction → measurement → gap

| Stage | Record |
|---|---|
| Prediction | At least 95% accuracy and at least 95% float answer agreement; forecast recorded before measurement. |
| Evidence | 94.2% accuracy and 99.2% float answer agreement; one low-margin decision changed. |
| Gap | The accuracy floor was missed by one held-out example; the agreement floor was exceeded. |

## 5. Skeptic's finding

The implementation and evidence support near-equivalence at 8 bits, not exact equivalence. The single disagreement lowers held-out accuracy by 0.8 percentage points relative to float. Its output margin is a diagnostic only; quantised logits are approximate and are not calibrated confidence. The fixed split and repeated use of its labels for Targets 2–4 also make the observed best bit width unsuitable as an unbiased final model-selection estimate.

The pooled Wilson 95% intervals are 89.5–97.7% for float accuracy and 88.4–97.1% for 8-bit PTQ accuracy; they overlap substantially. The 119/120 answer-agreement interval is approximately 95.4–99.9%. These are descriptive pooled-binomial intervals only; the fixed, class-balanced synthetic split limits population interpretation.

## 6. Recommended improvements and unresolved checks

- Keep the calibration training-only, then compare a few predeclared 300-window calibration samples or the full training set as a sensitivity analysis. Report held-out clipping, but do not choose a range based on held-out results.
- Add boundary checks for all-zero tensors, rounding ties, invalid bit widths, activation clipping, and int32 bias/accumulator bounds.
- For a strict integer-only claim, replace float32 requantisation with a fixed-point multiplier/shift path and test it against the current plain C kernel.
- Run the exported model on the ESP32-S3 and compare its plain C kernel answers with this host path; separately measure ESP-NN kernel differences.
- Retain the fixed split for assignment comparability, then use another split or Team style for final model selection and generalization claims.
- Rebuild the charts and checks with [tests/test_plot.py](../../tests/test_plot.py) after changing model or calibration artifacts.
