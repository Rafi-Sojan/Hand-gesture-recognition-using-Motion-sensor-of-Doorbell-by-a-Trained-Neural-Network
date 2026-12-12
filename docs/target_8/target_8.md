# Target 8 - Faster maths

Module 3/4: The Doorbell That Reads Your Hand

**Plot analyses:** [Measurer report](measurer.md) · [Skeptic report](skeptic.md)

## 1. Aim

Compare the c, ansi, and simd kernels for int8 models, including timing and answer agreement.

## 2. Background

The board offers a plain C kernel and ESP-NN portable C/S3 SIMD kernels for int8 hidden layers.

## 3. Prediction

No numerical speed or answer-agreement prediction was recorded before the board measurements. The saved Target 6 board run supplies the evidence; this report does not treat a retrospective expectation as a pre-run prediction.

## 4. Method

Analyzed the original Target 6 results for PTQ8, PTQ2, and QAT2, then included the Target 9 board sweep for the other seven int8 candidates. All ten quantized models were run through the C, ESP-NN ANSI, and ESP-NN SIMD paths at flash, SRAM, and PSRAM, using the same 120 held-out windows for accuracy and host-reference agreement. Speed-up is C latency divided by the corresponding ANSI or SIMD latency at the same model and placement. Float is excluded because its board path is C-only.

### Target 8 role actions

| Role | Work carried out |
|---|---|
| Builder | Assembled kernel speed, accuracy, and host-reference comparisons from saved board measurements. |
| Measurer | Verified warm latency and answer counts for C/ANSI/SIMD at each supported placement. |
| Skeptic | Separated parity against the C reference from test accuracy and reviewed fixed-point requantization as the source of changed answers. |
| Scribe | Embedded comparison plots, explained speed/answer relationships, and recorded the fixed-split limits. Role rotation follows Target 4: Builder R John Niranjan, Measurer Ram Charan Ravulapalli, Skeptic Shlok Chaudhary, Scribe Rafi Sojan S; team confirmation remains pending. |

## 5. Observations

| Model | C accuracy | ANSI accuracy | SIMD accuracy | ANSI/SIMD vs C reference |
|---|---:|---:|---:|---:|
| PTQ8 | 113/120 (94.2%) | 113/120 (94.2%) | 113/120 (94.2%) | 120/120 each |
| PTQ2 | 69/120 (57.5%) | 75/120 (62.5%) | 75/120 (62.5%) | 109/120 each |
| QAT2 | 107/120 (89.2%) | 108/120 (90.0%) | 108/120 (90.0%) | 119/120 each |

ANSI and SIMD agreed with one another on all 120 windows for each of the original three models. At warm settings, ANSI speed-up over C was about 1.36× in flash, 1.46× in SRAM, and 1.38× in PSRAM. SIMD speed-up was about 1.86×, 4.33×, and 2.96×, respectively.

Across all ten int8 versions, SRAM/SIMD was the fastest measured setting at 753.38–753.46 µs. PTQ6 and QAT8 matched the host reference across kernels; PTQ4, PTQ3, PTQ2, QAT3, and QAT2 had one or more ANSI/SIMD answer changes. The [Target 9 table](../target_9/target_9.md) compares all kernel accuracies and parity counts.

![Warm inference speed-up of ANSI and SIMD relative to C by placement.](../../artifacts/target_8/plots/kernel_speedups.png)

SIMD is fastest at every measured placement. Its relative benefit is largest in SRAM, where the int8 SIMD path takes about 0.753 ms versus about 3.26 ms for C. The speed-up compares kernels at the same placement; it does not compare memory placements to one another.

![Kernel accuracy and agreement with the host C reference by model.](../../artifacts/target_8/plots/kernel_accuracy_and_agreement.png)

PTQ8 preserves both accuracy and host-reference answers across kernels. PTQ2 ANSI/SIMD change 11 C-reference answers and gain six correct predictions on this split; QAT2 changes one and gains one correct prediction. Matching ANSI and SIMD outputs do not imply matching C answers, because the ESP-NN fixed-point multiplier/shift and rounding path differs from C's float32 requantization.

### Supporting data

The original four results are in [Target 6](../../artifacts/target_6/); the seven additional models are in [Target 9 board results](../../artifacts/target_9/board/). The detailed plots and CSV under Target 8 show the original PTQ8/PTQ2/QAT2 comparison; the [Target 9 CSV](../../artifacts/target_9/deployment_comparison.csv) includes all models. Plot list and inputs are in [plot_manifest.json](../../artifacts/target_8/plot_manifest.json). Generator: [test_plot.py](../../tests/test_plot.py).

## 6. Analysis

### Prediction -> measurement -> gap

| Stage | Record |
|---|---|
| Prediction | No pre-measurement numerical forecast was recorded. |
| Measurement | SIMD was fastest at all placements; PTQ8 retained exact answers; PTQ2 and QAT2 changed 11 and one answer against C. |
| Gap | A numerical prediction gap cannot be computed. Measured speed and answer changes are recorded above. |

The latency comparison shows SIMD's speed advantage; the answer comparison shows that speed does not guarantee identical arithmetic. PTQ8, PTQ6, and QAT8 preserve all answers across their available kernels, while several lower-bit models produce changed answers under ESP-NN. Those changes can raise or lower accuracy on this held-out split, and the direction may not persist on new data. Host-reference agreement, board accuracy, and runtime are distinct measures and should remain separate in the verdict.

## 7. What we learnt

The S3 SIMD kernel offers the highest measured speed-up, especially with SRAM placement. Across all eleven board-tested models, QAT8/SRAM/SIMD is the strongest measured configuration at 95.8% accuracy, 753.38 µs, and exact host-reference parity. Timing was collected in one board session, and answer comparisons use the same synthetic held-out windows, so repeat timing runs and real sensor data remain necessary.
