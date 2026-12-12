# Target 6 - Onto the board

Module 3/4: The Doorbell That Reads Your Hand

**Plot analyses:** [Measurer report](measurer.md) · [Skeptic report](skeptic.md)

## 1. Aim

Export the Team 24 float, PTQ8, PTQ2, and QAT2 models to ESP32-S3 firmware; stream the same 120 held-out windows through the board; compare its C-kernel answers with the NumPy `int_forward` reference; and preserve board accuracy and timing evidence.

## 2. Background

The ESP32-S3 runs a 600 → 64 → 32 → 6 MLP over six-axis, 100-sample windows. The board runner sends deterministic Team 24 test windows over USB CDC, then records board predictions and timing measurements. This is a replay of synthetic sensor windows, not a live MPU6050 capture. The runner also records placement and kernel data for Targets 7 and 8.

## 3. Prediction

Pre-board analyst forecast, recorded before measurement and not submitted by the team: the C-kernel int8 models would match the laptop `int_forward` answers on 120/120 windows; float would match on at least 119/120. Board accuracy would match the corresponding host accuracy when answers match.

## 4. Method

Exported `model_float.npz`, `model_ptq8.npz`, `model_ptq2.npz`, and `model_qat2.npz` into `src/doorbell_gesture/model.h`, compiled and uploaded each in Arduino IDE 2.3.6, then confirmed the reported model identity through COM7 before measurement. The board was configured as ESP32-S3 Dev Module with USB CDC On Boot enabled, OPI PSRAM, 16 MB flash, and 240 MHz CPU. Board INFO reported 8 MB PSRAM. For each model, `src/run_on_board.py --team 24 --port COM7` streamed the ordered 120-window Team 24 test split and benchmarked supported kernels and flash/SRAM/PSRAM placements. The NumPy reference predictions were computed from the exact model archive and same windows using the firmware C-kernel arithmetic, then saved alongside each result.

The first full-size USB write was truncated by the native CDC receive path. A diagnostic isolated the issue to transfer size; pacing 64-byte writes with a 5 ms interval produced complete valid frames. `src/board_link.py` now uses that paced-write path. All four 120-window runs and placement benchmarks then completed without stream or placement errors.

### Target 6 role actions

| Role | Work carried out |
|---|---|
| Builder | Exported each candidate, compiled and uploaded the firmware, confirmed the model identity, and added paced USB CDC frame writes to the board link. |
| Measurer | Ran all four models on 120 held-out windows, computed NumPy C-reference parity, and preserved the board’s accuracy and timing output. |
| Skeptic | Checked each board-reported model, verified the C-kernel reference match, separated ESP-NN kernel differences, and reviewed the fixed synthetic split and low-bit class errors. |
| Scribe | Updated the report, plot, result index, preflight record, README checklist, and audit trail. Proposed rotation: Builder Shlok Chaudhary, Measurer Rafi Sojan S, Skeptic R John Niranjan, Scribe Ram Charan Ravulapalli; team confirmation remains pending. |

## 5. Observations

| Model | Board C accuracy | ANSI accuracy | SIMD accuracy | C vs NumPy reference | Stored model bytes |
|---|---:|---:|---:|---:|---:|
| Float | 114/120 (95.0%) | — | — | 120/120 | 162,968 |
| PTQ8 | 113/120 (94.2%) | 113/120 (94.2%) | 113/120 (94.2%) | 120/120 | 41,048 |
| PTQ2 | 69/120 (57.5%) | 75/120 (62.5%) | 75/120 (62.5%) | 120/120 | 41,048 |
| QAT2 | 107/120 (89.2%) | 108/120 (90.0%) | 108/120 (90.0%) | 120/120 | 41,048 |

PTQ8 answers were identical across C, ANSI, and SIMD. PTQ2 ANSI/SIMD each differed from C on 11 windows; QAT2 ANSI/SIMD each differed on one. The C path matched the NumPy reference for every model on all 120 windows. The int8 archives use one-byte weight slots at all nominal bit widths, so the 2-bit models do not yet have packed 2-bit storage.

![ESP32-S3 held-out accuracy by model and kernel, with per-class C-kernel correct counts.](../../artifacts/target_6/board_accuracy.png)

![Agreement between each board kernel and the host NumPy C-reference predictions.](../../artifacts/target_6/plots/kernel_reference_agreement.png)

All four C paths and all three PTQ8 kernels match their corresponding NumPy reference on 120/120 windows. PTQ2 ANSI/SIMD match on 109/120, while QAT2 ANSI/SIMD match on 119/120. The plot separates answer parity from accuracy: PTQ2 can have only 90.8% agreement with the C reference and still gain accuracy under ANSI/SIMD because some changed answers happen to be correct.

![Board C-kernel confusion matrices for float, PTQ8, PTQ2, and QAT2.](../../artifacts/target_6/plots/board_confusion_matrices.png)

These matrices compare class error structure across the four board model builds on the same 120 held-out windows. Float and PTQ8 retain strong class-level performance; PTQ2 loses circle, shake, and tilt cases, while QAT2 recovers much of that loss. QAT2 still has 8 shake errors, so its overall 89.2% should not obscure this class-specific weakness.

![Top-score margin distributions grouped by correct and incorrect board C-kernel predictions.](../../artifacts/target_6/plots/score_margin_vs_correctness.png)

Within each model, the chart compares the gap between the top and second score for correct versus incorrect answers. These score margins are model-specific raw units, not calibrated probabilities, so compare the two groups within a panel only. Overlap between groups shows that a large margin is not a guarantee of correctness.

### Supporting data

- Board outputs: [float](../../artifacts/target_6/results_float.json), [PTQ8](../../artifacts/target_6/results_ptq8.json), [PTQ2](../../artifacts/target_6/results_ptq2.json), and [QAT2](../../artifacts/target_6/results_qat2.json)
- [Board accuracy CSV](../../artifacts/target_6/board_accuracy.csv) and [board preflight/hardware record](../../artifacts/target_6/preflight.json)
- [Kernel/reference parity table](../../artifacts/target_6/kernel_reference_agreement.csv) and [long-form confusion data](../../artifacts/target_6/board_confusion_long.csv)
- [Board runner](../../src/run_on_board.py), [model exporter](../../src/export_model.py), [serial link](../../src/board_link.py), and [ESP32-S3 sketch](../../src/doorbell_gesture/doorbell_gesture.ino)

## 6. Analysis

### Prediction → measurement → gap

| Stage | Record |
|---|---|
| Prediction | C-kernel int8 parity 120/120 and float parity at least 119/120. Analyst forecast, not submitted by the team. |
| Measurement | Float, PTQ8, PTQ2, and QAT2 each matched the NumPy C reference on 120/120 windows. |
| Gap | Parity forecasts were met. The hardware accuracy and kernel outcomes differ by model and kernel, especially for PTQ2. |

Float achieved the baseline 114/120. PTQ8 lost one correct prediction (113/120), while QAT2 recovered 38 correct predictions over PTQ2 with the plain C path (107 vs 69). On this split, QAT2 remained seven correct windows below float. Its weakest C-kernel classes were shake (12/20) and circle (17/20); PTQ2 fell to 5/20 circle, 9/20 shake, and 9/20 tilt. The ANSI and SIMD paths raised PTQ2 to 75/120 and QAT2 to 108/120. Their answers differ because ESP-NN applies fixed-point requantization, while the C path uses float32 requantization; they are not parity failures against the C reference.

These results establish deterministic replay parity and performance for this firmware/model build. They do not establish live sensor behavior or generalization beyond the same synthetic held-out split used in the earlier host targets. The saved JSON also contains warm/cold timing by placement for analysis under Targets 7 and 8.

## 7. What we learnt

COM7 exposed the ESP32-S3 as a USB Serial Device. The float, PTQ8, PTQ2, and QAT2 firmware uploads were verified and their board results were saved before changing model headers. Paced 64-byte writes resolved native USB CDC frame truncation. All C-kernel predictions matched the exact NumPy reference, while low-bit ESP-NN requantization changed a small number of top-1 answers and, for PTQ2, improved fixed-split accuracy relative to C.
