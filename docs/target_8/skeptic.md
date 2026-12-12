# Target 8 — Skeptic's Plot Report

Module 3/4: The Doorbell That Reads Your Hand  
Role: Skeptic — Shlok Chaudhary (proposed rotation; team confirmation pending)

## 1. Aim

Review whether the target's evidence supports its claims and identify missing checks.

## 2. Scope of the evidence

The board offers a plain C kernel and ESP-NN portable C/S3 SIMD kernels for int8 hidden layers.

## 3. Plot-by-plot skeptical review

The original speed-up plot agrees with the saved per-model warm timings, and its accuracy/parity plot agrees with the board JSON. The expanded Target 9 run shows exact parity across kernels for PTQ6 and QAT8; ANSI/SIMD parity is lower for PTQ4, PTQ3, PTQ2, QAT3, and QAT2. ESP-NN fixed-point requantization differs from the C float32 path, so parity is not an accuracy metric. See the full per-kernel data in the [Target 9 report](../target_9/target_9.md).

## 4. Prediction → measurement → gap

| Stage | Record |
|---|---|
| Prediction | No numerical pre-run forecast was recorded. |
| Evidence | SIMD has the lowest latency; PTQ2 and QAT2 differ from the C reference despite faster execution. |
| Gap | There is no registered forecast to evaluate. |

## 5. Skeptic's finding

The speed advantage is supported for this board build. Accuracy gains for PTQ2/QAT2 are outcomes on the reused synthetic split and should not be generalized; the changed answers may be worse on new examples.

## 6. Unresolved checks

- Repeat measurements before claiming stable speed-up magnitudes.
- Evaluate changed kernel answers on a fresh held-out set and real sensor windows.
- Preserve the distinction between board/C parity, kernel-to-kernel agreement, and classification accuracy.
