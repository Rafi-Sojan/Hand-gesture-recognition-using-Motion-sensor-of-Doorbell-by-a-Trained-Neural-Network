# Target 8 — Measurer's Plot Report

Module 3/4: The Doorbell That Reads Your Hand  
Role: Measurer — Ram Charan Ravulapalli (proposed rotation; team confirmation pending)

## 1. Aim

Compare the c, ansi, and simd kernels for int8 models, including timing and answer agreement.

## 2. Method and measurement basis

Analyzed saved ESP32-S3 results for PTQ8, PTQ2, and QAT2 at 240 MHz. Warm latency was compared at matching model and placement; speed-up is C latency divided by ANSI or SIMD latency. The same 120-window Team 24 held-out split supplied board accuracy and host-reference comparison.

## 3. Plot-by-plot observations and interpretation

SIMD was fastest for all ten int8 variants at each placement. Across the full sweep, SRAM/SIMD latencies ranged from 753.38 to 753.46 µs. The original three-model comparison found ANSI speed-ups of about 1.36× flash, 1.46× SRAM, 1.38× PSRAM; SIMD speed-ups were about 1.86×, 4.33×, and 2.96×. The expanded board accuracy and parity counts are in the [Target 9 table](../target_9/target_9.md); the original comparison plots are embedded in the [Target 8 report](target_8.md).

## 4. Prediction → measurement → gap

| Stage | Record |
|---|---|
| Prediction | No pre-measurement numeric speed or parity prediction was recorded. |
| Measurement | SIMD fastest; PTQ8 unchanged; PTQ2 changed 11 and QAT2 one answer relative to C. |
| Gap | No registered forecast gap; measured outcomes are recorded above. |

## 5. Measurer's finding

SRAM/SIMD gives the fastest observed int8 inference. Speed and reference parity are separate: low-bit ESP-NN kernels change answers, with small accuracy gains on this fixed split.

## 6. Measurement limitations

The timing is from one board session, and the accuracy changes are evaluated on the same synthetic split used by earlier targets. The per-placement source is in [Target 6 JSON results](../../artifacts/target_6/); speedups are summarized in [kernel_summary.csv](../../artifacts/target_8/kernel_summary.csv).
