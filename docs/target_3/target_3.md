# Target 3 - Your quantiser

Module 3/4: The Doorbell That Reads Your Hand

**Plot analyses:** [Measurer report](measurer.md) · [Skeptic report](skeptic.md)

## 1. Aim

Implement symmetric per-tensor weight quantisation, calibrated activation ranges, int32 bias quantisation, and the board-matched int8/int32 inference path; compare 8-bit predictions with the float baseline on the same held-out windows.

## 2. Background

Weights use zero point 0 and the range -(2^(bits-1)-1) through +(2^(bits-1)-1). Activations are calibrated from training windows and represented as int8. Each bias is quantised in accumulator units, input_scale * weight_scale, and stored as int32. Layers use int32 accumulation; hidden-layer requantisation uses a float32 multiplier and floor rounding, and final scores are scaled to float32. This matches the firmware's plain C kernel, but it is not a strictly integer-only end-to-end path.

## 3. Prediction

Pre-run analyst forecast, recorded before measurement and not submitted by the team: the 8-bit PTQ model will reach at least 95% held-out accuracy and agree with the float model's top-1 prediction on at least 95% of the same 120 windows. The largest absolute dequantised weight error will be no greater than half a quantisation step for finite weights.

## 4. Method

Loaded the saved Team 24 float model from [model_float.npz](../../artifacts/models/model_float.npz) and regenerated its deterministic training and held-out windows with src/team_motion.py. The regenerated training mean and standard deviation matched the saved model normalization exactly; the regenerated float predictions reproduced the saved Target 2 confusion matrix. Used the notebook's fixed 300-window training-only calibration sample (default_rng(0)), quantised all three layers, and ran int8 inputs, int32 accumulations, and float32 requantisation over all 120 held-out windows. The measurement interpreter was CPython 3.11.18 with NumPy 2.2.6; the archived model had been trained in the Target 2 environment. The full notebook training cell and hardware board run were not repeated.

### Target 3 role actions

| Role | Work carried out |
|---|---|
| Builder | Implemented tensor, model, and bias quantisation plus the reproducible plot/data generator in tests/test_plot.py. |
| Measurer | Checked dtypes, scales, ranges, weight reconstruction error, held-out accuracy, float agreement, and the plotted evidence. |
| Skeptic | Reproduced the Target 2 split and reviewed calibration coverage, quantisation residuals, confusion counts, and the lone 8-bit answer change. |
| Scribe | Embedded and explained all Target 3 figures and linked their underlying CSV/JSON data and audit records. |

## 5. Observations

The float model scored 114/120 (95.0%). The 8-bit integer model scored 113/120 (94.2%) and matched the float model's top-1 answer on 119/120 windows (99.2%). The per-layer ranges and scales were:

| Layer | Activation maximum | Input scale | Weight scale | Max absolute weight error | Max quantised weight |
|---:|---:|---:|---:|---:|---:|
| 0 | 9.21491 | 0.0725583 | 0.00231531 | 0.00115764 | 127 |
| 1 | 32.98832 | 0.259751 | 0.00346252 | 0.00173095 | 127 |
| 2 | 38.05218 | 0.299623 | 0.00426738 | 0.00213344 | 127 |

All Wq arrays are int8 and all bq arrays are int32. In the 2-bit check, the only values used were [-1, 0, 1]. The 8-bit answer mismatch was held-out sequence position 101 (window ID 21, true shake): float predicted shake, while PTQ predicted knock; the float top-two score margin was 0.223 and the PTQ margin was 0.060.

### Plots and interpretation

The weight scatter samples each layer's float weights against their dequantized PTQ8 values. The points track the identity line closely; because the weight range is much wider than one 8-bit step, the residual plots below make the quantisation error easier to inspect.

![Float weights versus dequantized PTQ8 weights for each layer.](../../artifacts/target_3/plots/weights_float_vs_ptq8.png)

The normalized error chart shows each layer's mean and maximum reconstruction error relative to half a quantisation step. The dashed line is the rounding bound; every maximum stays at or just below it.

![PTQ8 weight reconstruction error relative to the half-step bound.](../../artifacts/target_3/plots/weight_error_vs_half_step.png)

These histograms show reconstruction residuals in weight-step units. Errors remain within the half-step limits; the histograms describe weight reconstruction, not prediction confidence.

![PTQ8 reconstruction error distributions for the three layers.](../../artifacts/target_3/plots/weight_error_distribution.png)

The range chart compares each float activation's maximum absolute value in the 300-window calibration set with the held-out set. Nine input elements exceed the first-layer calibration range; none of the later-layer float activations exceed their calibrated maxima. This is a range-coverage diagnostic, not a claim that those values caused the changed answer.

![Calibration range maxima compared with held-out activation maxima.](../../artifacts/target_3/plots/activation_calibration_coverage.png)

Float and PTQ8 accuracy differ by one correct window. The second panel shows PTQ8 top-1 agreement with float separately from task accuracy.

![Float and PTQ8 held-out accuracy and prediction agreement.](../../artifacts/target_3/plots/accuracy_and_agreement.png)

The confusion matrices show the single changed answer in context: the PTQ8 model changes one true shake from the float model's shake prediction to knock.

![Float and PTQ8 confusion matrices on the same 120 windows.](../../artifacts/target_3/plots/confusion_float_vs_ptq8.png)

### Supporting data

- [Quantisation summary](../../artifacts/target_3/quantization_summary.json) and [per-layer metrics](../../artifacts/target_3/layer_quantization_metrics.csv)
- [Calibration coverage](../../artifacts/target_3/activation_calibration_coverage.csv), [per-window predictions](../../artifacts/target_3/per_window_predictions.csv), and [plot manifest](../../artifacts/target_3/plot_manifest.json)
- Rebuild all six figures with [tests/test_plot.py](../../tests/test_plot.py).
- [8-bit model archive](../../artifacts/models/model_ptq8.npz) and [8-bit confusion matrix](../../artifacts/target_4/confusion_matrix_ptq8.csv)
- The complete five-bit-width measurements are in the [Target 4 results](../../artifacts/target_4/ptq_results.csv).

## 6. Analysis

### Prediction -> measurement -> gap

| Stage | Record |
|---|---|
| Prediction | At least 95% accuracy, at least 95% float top-1 agreement, and maximum weight error at most half a scale step. |
| Measurement | 94.2% accuracy, 99.2% float top-1 agreement, and each layer's maximum error was just below half its scale. |
| Gap | Accuracy missed the forecast by 0.8 percentage points; prediction agreement exceeded it by 4.2 points; the error bound was met. |

The 8-bit pass closely preserves the float decisions, but one low-margin shake example changes to knock and the accuracy is one example below the float baseline. The calibration maxima came from training data only. Nine of the 72,000 held-out normalized input values were outside the calibration maximum; neither hidden layer saturated at its upper int8 limit. The reviewed scales, rounding, int32 biases, and matrix dimensions follow the firmware's documented integer path. This supports a quantisation-related boundary change, not a claim of perfect answer identity. No ESP32-S3 board comparison was performed.

## 7. What we learnt

The implementation produces the required symmetric int8 weight arrays, calibrated int8 activations, int32 biases, and int32 accumulations. At 8 bits it preserves 119 of 120 float decisions, while one narrow-margin case changes held-out accuracy from 95.0% to 94.2%. This is close agreement, not exact equivalence; the hidden-layer requantisation still uses float32, and board parity remains unmeasured.


