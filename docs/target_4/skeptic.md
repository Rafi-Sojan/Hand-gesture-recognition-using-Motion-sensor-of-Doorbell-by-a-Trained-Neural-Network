# Target 4 — Skeptic's Plot Report

Module 3/4: The Doorbell That Reads Your Hand  
Role: Skeptic — Shlok Chaudhary (proposed rotation; team confirmation pending)

## 1. Aim

Check that PTQ comparisons use identical data and settings, that the plot matches the result files, and that storage claims distinguish the actual format from hypothetical bit packing.

## 2. Scope of the evidence

All five settings use the same saved float model, the same 300 training-only calibration windows, and the same 120 held-out windows. Their model archives contain int8 weight arrays and int32 biases. Each archive passed the existing exporter checks for model shape, bit-range, dtype, and scale requirements.

## 3. Plot-by-plot skeptical review

The [accuracy and agreement plot](../../artifacts/target_4/plots/accuracy_and_float_agreement.png) matches the result table: 94.2%, 95.0%, 91.7%, 93.3%, and 57.5% accuracy at 8, 6, 4, 3, and 2 bits. The scores are not monotonic: the 6-bit model is one answer better than 8-bit, and 3-bit is two answers better than 4-bit. These differences are measured on only 120 synthetic examples and may reflect boundary changes rather than a stable ranking.

![Held-out PTQ accuracy and agreement with float predictions.](../../artifacts/target_4/plots/accuracy_and_float_agreement.png)

The [confusion matrices](../../artifacts/target_4/plots/confusion_matrices_by_bits.png) and [per-class chart](../../artifacts/target_4/plots/per_class_accuracy.png) support the class-wise account of the 2-bit loss. Class granularity is coarse: with 20 examples per class, one answer changes class accuracy by five percentage points.

![Confusion matrices for 8-, 6-, 4-, 3-, and 2-bit PTQ.](../../artifacts/target_4/plots/confusion_matrices_by_bits.png)

The measured NPZ size is 45,296 bytes for each setting. The weight arrays alone occupy 40,640 bytes because Wq remains int8. The lower “packed weight” values are theoretical bit counts only; they do not include bias/scales and are not the size used by the exporter or firmware.

![Measured storage versus theoretical packed weight-only counts.](../../artifacts/target_4/plots/storage_by_weight_bits.png)

The [error/sparsity comparison](../../artifacts/target_4/plots/weight_error_and_sparsity.png) is a property of quantized tensors, not evidence of model robustness. The [accuracy/storage scatter](../../artifacts/target_4/plots/accuracy_vs_storage.png) must be read with the same distinction: the actual archive size is constant, so only the theoretical packed-size axis describes a hypothetical tradeoff. The [agreement/accuracy relationship](../../artifacts/target_4/plots/accuracy_vs_float_agreement.png) also cannot substitute for independent correctness evidence.

The 2-bit model's class counts are 14/20 idle, 17/20 wave, 5/20 circle, 9/20 shake, 15/20 knock, and 9/20 tilt. This pattern makes the aggregate 57.5% loss more informative than a single total.

As a rough uncertainty check, pooled 95% Wilson intervals are 88.4–97.1% (8-bit), 89.5–97.7% (6-bit), 85.3–95.4% (4-bit), 87.4–96.6% (3-bit), and 48.6–66.0% (2-bit). The first four overlap substantially, so the point estimates do not establish a reliable ranking among those widths. These intervals use a simple binomial approximation; the fixed, class-balanced synthetic split limits their population interpretation.

## 4. Prediction → measurement → gap

| Weight bits | Forecast | Evidence | Gap |
|---:|---:|---:|---|
| 8 | At least 95% | 94.2% | Below forecast by 0.8 percentage points. |
| 6 | At least 90% | 95.0% | Above forecast. |
| 4 | At least 80% | 91.7% | Above forecast. |
| 3 | At least 60% | 93.3% | Above forecast. |
| 2 | At least 30% | 57.5% | Above forecast. |

## 5. Skeptic's finding

The sweep supports a sharp loss at 2 bits on this split, not a smooth or monotonic accuracy curve. It establishes no real storage savings because the current archives retain int8 values. It does not establish board accuracy, latency, or behavior on physical-sensor data. The 6-bit model is the best point estimate here, but the evidence is too small and split-specific to call it a robust winner.

## 6. Recommended improvements and unresolved checks

- Use the 6-bit score as the leading candidate, not a settled winner. Keep a separate final test split or use additional Team styles/seeds for selection; this same 120-window set was reused across Targets 2–4.
- Complete Target 5 QAT and compare it on the same split for coursework continuity, then confirm the choice on independent data.
- Measure the required models on the ESP32-S3 in Target 6. If feasible, add PTQ6 as an extra board candidate because it led this host sweep; keep the assignment's required four-model comparison intact.
- If sub-byte storage is a goal, implement and verify an actual packer, unpacker, and model-size calculation. Do not count the theoretical packed bytes as realized savings.
- Track class-wise accuracy and per-class uncertainty; each class has only 20 held-out examples, so a single answer changes its score by 5 percentage points.
- Rebuild the evidence with [tests/test_plot.py](../../tests/test_plot.py); it recomputes predictions from the saved model artifacts and rejects mismatches against the recorded confusion matrices and summary counts.
