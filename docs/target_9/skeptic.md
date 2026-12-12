# Target 9 — Skeptic's Plot Report

Module 3/4: The Doorbell That Reads Your Hand  
Role: Skeptic — Rafi Sojan S (proposed rotation; team confirmation pending)

## 1. Aim

Review whether the target's evidence supports its claims and identify missing checks.

## 2. Scope of the evidence

The final choice should trade accuracy, stored size, inference time, memory placement, and kernel using measured board results.

## 3. Plot-by-plot skeptical review

The unified plot/CSV now include all eleven board-tested versions. Every board-reported model identity was checked against the exported version; the C path matches the host C reference on 120/120 windows for all eleven. ANSI/SIMD parity is lower for PTQ4 (119), PTQ3 (118), PTQ2 (109), QAT3 (119), and QAT2 (119); the corresponding kernels can change top-1 predictions and accuracy. The archive/firmware byte difference must not be interpreted as sub-byte packing: all nominal int8, 6-, 4-, 3-, and 2-bit variants use the same 45,296-byte NPZ and 41,048-byte firmware model.

## 4. Prediction → measurement → gap

| Stage | Record |
|---|---|
| Prediction | No pre-review numerical verdict was recorded. |
| Evidence | QAT8/SRAM/SIMD reached 115/120 and 753.38 µs at 41,048 bytes; float reached 114/120 at 2,241.66 µs and 162,968 bytes. |
| Gap | No pre-registered verdict exists. The measured recommendation is for the fixed synthetic split and this board configuration. |

## 5. Skeptic's finding

QAT8 is the best measured option on this split: its 115 correct windows are one more than float and its fastest kernel matches the reference exactly. That is a one-window difference, not evidence of a robust superiority. The same held-out set was used to train, compare, and select models, which creates selection bias. Board C-reference parity is exact, but ANSI/SIMD change some predictions for low-bit variants; the parity reduction and score increase do not guarantee better behavior on new data.

## 6. Unresolved checks

- Repeat board timings to quantify session-to-session variability.
- Evaluate QAT8 and the alternatives on a new held-out seed and physical IMU recordings before field deployment.
- Test packed sub-byte storage only after implementing and verifying the format end to end.
