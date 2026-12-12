# Target 2 — Measurer's Plot Report

Module 3/4: The Doorbell That Reads Your Hand  
Role: Measurer — R John Niranjan

## 1. Aim

Measure the float baseline's held-out accuracy, parameter count, and storage size.

## 2. Method and measurement basis

Used the provided notebook training cell on the Team 24 synthetic split: 600 training windows and 120 held-out windows, 20 per class. Normalization statistics were fitted on training windows only. The MLP used 60 epochs, Adam at 0.001, batch size 32, dropout 0.3, initialization/training seed 24, and two CPU threads. The fixed held-out labels were compared with the float model's argmax predictions.

## 3. Plot-by-plot observations and interpretation

The confusion/recall and parameter-breakdown figures are generated from the saved matrix and architecture; full settings and metrics are in [`float_baseline_metrics.json`](../../artifacts/target_2/float_baseline_metrics.json), with layer counts in [`parameter_breakdown.csv`](../../artifacts/target_2/parameter_breakdown.csv). Both figures are embedded in the [Target 2 report](target_2.md).

### 3.1 Held-out accuracy

The model classified 114 of 120 held-out windows correctly: 95.0%. Idle, circle, and tilt were 20/20; wave was 19/20; shake was 18/20; knock was 17/20.

### 3.2 Confusion matrix

The six errors were wave -> shake (1), shake -> circle (2), and knock -> idle (3). No other off-diagonal counts occurred.

### 3.3 Model size

The architecture contains 40,742 trainable parameters, corresponding to 162,968 bytes for float32 parameters. The first layer has 38,464 (94.4%), the second 2,080 (5.1%), and output 198 (0.5%). The saved `model_float.npz` archive is 165,446 bytes, including archive metadata and normalization arrays.

## 4. Prediction → measurement → gap

| Stage | Record |
|---|---|
| Prediction | At least 95.0%, recorded before the run; no team prediction was submitted. |
| Measurement | 114/120 = 95.0% held-out accuracy. |
| Gap | Threshold met exactly; six held-out cases remain incorrect. |

## 5. Measurer's finding

The saved float model meets the pre-run forecast threshold and establishes a 40,742-parameter, 162,968-byte float32 baseline for subsequent targets. The archive itself is 165,446 bytes.

## 6. Measurement limitations

The score is from one fixed synthetic split with 20 held-out windows per class. It does not estimate physical-sensor performance or run-to-run variation across training seeds. Training time is environment-specific and was measured on CPU.
