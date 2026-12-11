# Target 4 — Measurer's Plot Report

Module 3/4: The Doorbell That Reads Your Hand  
Role: Measurer — Ram Charan Ravulapalli (proposed rotation; team confirmation pending)

## 1. Aim

Measure PTQ held-out accuracy and storage for 8-, 6-, 4-, 3-, and 2-bit weights.

## 2. Method and measurement basis

Used the saved Team 24 float archive, the fixed 120 held-out windows, and the same activation ranges calibrated on 300 training windows for Target 3. Applied the same int32-accumulation path at each bit width; its hidden-layer requantisation uses float32 multipliers. Saved one int8-container model archive and a true/predicted confusion matrix for every width. All five model archives passed src/export_model.py validation with output headers directed to the temporary folder.

## 3. Plot-by-plot observations and interpretation

The [accuracy/agreement chart](../../artifacts/target_4/plots/accuracy_and_float_agreement.png) shows measured accuracies of 94.2%, 95.0%, 91.7%, 93.3%, and 57.5% at 8, 6, 4, 3, and 2 bits. The curve is not monotonic: 6-bit outscored 8-bit and 3-bit outscored 4-bit. The intervals are descriptive and overlap for the first four settings.

![Target 4 accuracy and float agreement.](../../artifacts/target_4/plots/accuracy_and_float_agreement.png)

The [per-class chart](../../artifacts/target_4/plots/per_class_accuracy.png) and [confusion matrices](../../artifacts/target_4/plots/confusion_matrices_by_bits.png) show that the 2-bit model's losses include circle (5/20 correct), shake (9/20), and tilt (9/20).

![Per-class accuracy at each weight width.](../../artifacts/target_4/plots/per_class_accuracy.png)

![True-versus-predicted counts for all five PTQ models.](../../artifacts/target_4/plots/confusion_matrices_by_bits.png)

The [weight error/sparsity plot](../../artifacts/target_4/plots/weight_error_and_sparsity.png) compares dequantized error and the percent rounded to zero by layer. Every saved NPZ archive is 45,296 bytes. Each contains 40,640 int8 weight bytes and 408 int32 bias bytes, regardless of nominal weight bits. The [storage plot](../../artifacts/target_4/plots/storage_by_weight_bits.png) separates these measured sizes from theoretical packed-weight-only estimates, which fall from 40,640 bytes at 8 bits to 10,160 bytes at 2 bits.

![Weight reconstruction error and zero-valued weight percentage by layer.](../../artifacts/target_4/plots/weight_error_and_sparsity.png)

![Measured archive/array storage and theoretical packed weight-only sizes.](../../artifacts/target_4/plots/storage_by_weight_bits.png)

The [accuracy versus storage plot](../../artifacts/target_4/plots/accuracy_vs_storage.png) shows no actual size reduction with the current int8-container archives; the theoretical axis is an estimate for a not-yet-implemented packed representation. The [agreement-versus-accuracy plot](../../artifacts/target_4/plots/accuracy_vs_float_agreement.png) shows that answer agreement with float and correctness against labels are separate outcomes.

![Accuracy against actual and hypothetical weight storage.](../../artifacts/target_4/plots/accuracy_vs_storage.png)

![Held-out task accuracy against float-model prediction agreement.](../../artifacts/target_4/plots/accuracy_vs_float_agreement.png)

## 4. Prediction → measurement → gap

| Weight bits | Forecast floor | Measurement | Gap |
|---:|---:|---:|---|
| 8 | 95% | 94.2% | Missed by 0.8 percentage points. |
| 6 | 90% | 95.0% | Exceeded by 5.0 points. |
| 4 | 80% | 91.7% | Exceeded by 11.7 points. |
| 3 | 60% | 93.3% | Exceeded by 33.3 points. |
| 2 | 30% | 57.5% | Exceeded by 27.5 points. |

The forecast was recorded before measurement and was not submitted by the team.

## 5. Measurer's finding

On this split, 6-bit preserved every float-model top-1 decision; 4-bit and 3-bit remained above 90% accuracy; and 2-bit accuracy fell to 57.5%. The lower-bit archives did not shrink because the current file format stores each weight as int8.

## 6. Measurement limitations

Only one deterministic synthetic held-out split was used. The model was not tested on the ESP32-S3. The packed byte counts are estimates that exclude biases, scales, and metadata; no sub-byte packer or unpacker was implemented. Supporting measurements are in [ptq_results.csv](../../artifacts/target_4/ptq_results.csv), [ptq_results.json](../../artifacts/target_4/ptq_results.json), [per_class_accuracy.csv](../../artifacts/target_4/per_class_accuracy.csv), [weight_error_by_bits.csv](../../artifacts/target_4/weight_error_by_bits.csv), [storage_comparison.csv](../../artifacts/target_4/storage_comparison.csv), the [plot manifest](../../artifacts/target_4/plot_manifest.json), and the [audit log](audit_log.md). Rebuild and validate plots using [tests/test_plot.py](../../tests/test_plot.py).
