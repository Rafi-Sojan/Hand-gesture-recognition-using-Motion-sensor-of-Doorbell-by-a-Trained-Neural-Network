# Target 6 — Measurer's Plot Report

Module 3/4: The Doorbell That Reads Your Hand  
Role: Measurer — Rafi Sojan S (proposed rotation; team confirmation pending)

## 1. Aim

Measure board accuracy and C-kernel parity for the float, PTQ8, PTQ2, and QAT2 models on the ordered Team 24 120-window test split.

## 2. Method and measurement basis

The ESP32-S3 appeared as COM7 (USB Serial Device) and reported 240 MHz CPU, 8 MB PSRAM, a 100 × 6 input window, and the requested model identity before each run. Arduino IDE 2.3.6 uploaded each generated model header with ESP32-S3 Dev Module, USB CDC On Boot enabled, OPI PSRAM, and 16 MB flash. `src/run_on_board.py` sent each deterministic int16 window over USB CDC, collected predictions for all available kernels, then measured 200 warm and 100 cold inferences for each supported placement. A separate NumPy implementation of the notebook C reference loaded the same archive and windows; its answers and per-kernel parity counts are preserved in each JSON result. The windows were streamed from the host; no live motion-sensor capture was made.

The initial large serial write was truncated. A diagnostic counted a partial 699-byte receive, and 64-byte writes paced at 5 ms then produced complete frames and valid predictions. The host link now sends frames using that paced pattern.

## 3. Plot-by-plot observations and interpretation

The first panel compares accuracy across model and kernel; the second shows per-class correct C-kernel answers (20 windows per gesture). PTQ8 remained at 113/120 (94.2%) for all three kernels. PTQ2 C reached 69/120 (57.5%), while ANSI and SIMD each reached 75/120 (62.5%). QAT2 C reached 107/120 (89.2%); ANSI and SIMD each reached 108/120 (90.0%). The C predictions matched the NumPy reference on 120/120 windows for all four models.

PTQ2 C was especially weak on circle (5/20), shake (9/20), and tilt (9/20). QAT2 raised those to 17/20, 12/20, and 20/20, respectively. The result suggests QAT2 is the strongest measured 2-bit option on this fixed split, while its shake recall still needs attention.

![ESP32-S3 held-out accuracy by model and kernel, with per-class C-kernel correct counts.](../../artifacts/target_6/board_accuracy.png)

The additional plots compare kernel/reference parity, C-kernel confusion matrices across model versions, and within-model score margins for correct versus incorrect cases. The parity chart separates matching from accuracy; the score-margin chart uses raw model-specific score units and should only be compared within each model panel. See the figures and explanations in the [Target 6 report](target_6.md).

## 4. Prediction → measurement → gap

| Stage | Record |
|---|---|
| Prediction | C-kernel int8 parity 120/120 and float parity at least 119/120. Forecast recorded before measurement; it was not submitted by the team. |
| Measurement | Float, PTQ8, PTQ2, and QAT2 C-kernel outputs each matched the NumPy reference on 120/120 windows. Board accuracies were 95.0%, 94.2%, 57.5%, and 89.2%. |
| Gap | Parity forecasts were met. ANSI/SIMD changed 11 PTQ2 and one QAT2 answer relative to C, and increased their measured accuracy to 62.5% and 90.0%. |

## 5. Measurer's finding

The full board comparison completed for the four requested models. QAT2 recovered 38 correct windows over PTQ2 on the C path and reached 90.0% on the ESP-NN paths. PTQ8 matched across kernels. All model placements succeeded. Raw per-model results, accuracy summary, and the plot are in [artifacts/target_6](../../artifacts/target_6/).

## 6. Measurement limitations

The 120 windows are deterministic synthetic examples streamed from the host, not physical IMU readings. The same held-out split supports earlier targets, so these measurements are not an independent generalization estimate. Each benchmark used the runner's fixed 200 warm and 100 cold iterations at the current 240 MHz board setting; repeat runs would quantify timing variability. Int8 model archives store one byte per nominal 2-bit weight, so board model size does not reflect packed 2-bit storage. See the [result JSON files](../../artifacts/target_6/), [accuracy CSV](../../artifacts/target_6/board_accuracy.csv), and [audit log](audit_log.md).
