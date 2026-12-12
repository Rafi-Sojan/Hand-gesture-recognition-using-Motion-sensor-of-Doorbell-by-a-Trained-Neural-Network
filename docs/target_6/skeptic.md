# Target 6 — Skeptic's Plot Report

Module 3/4: The Doorbell That Reads Your Hand  
Role: Skeptic — R John Niranjan (proposed rotation; team confirmation pending)

## 1. Aim

Check whether the hardware accuracy, archive identity, NumPy parity, and kernel comparisons are supported by saved board evidence.

## 2. Scope of the evidence

Each result JSON records Team 24, model name and bit width, CPU/memory details, board answers, accuracy by kernel, host-reference answers/parity, benchmark rows, and placement errors. The measured board reported float, PTQ8, PTQ2, and QAT2 before their respective runs. All four placement-error maps are empty, and all four host C-reference comparisons match 120/120.

## 3. Plot-by-plot skeptical review

The left panel shows a 95.0% float baseline; PTQ8 at 94.2%; PTQ2 at 57.5% for C and 62.5% for ANSI/SIMD; and QAT2 at 89.2% for C and 90.0% for ANSI/SIMD. The right panel shows PTQ2's largest losses in circle, shake, and tilt. QAT2 improves those class counts, but shake remains 12/20. The plot includes every class at an equal count of 20 examples, which makes those recall comparisons directly readable.

![ESP32-S3 held-out accuracy by model and kernel, with per-class C-kernel correct counts.](../../artifacts/target_6/board_accuracy.png)

The saved host-reference checks use the same 120 ordered windows and exported archive as the board. The C path matches exactly for all models. ANSI and SIMD also match each other on all 120 windows; for PTQ2 they differ from C on 11 windows, and for QAT2 on one. These alternate answers are an expected consequence of ESP-NN fixed-point requantization, not a data-order or model-upload mismatch.

The added confusion panels make classwise losses visible but remain based on 20 examples per class. The score-margin plot cannot be used as a calibrated confidence comparison because score magnitudes differ across model versions. The parity chart correctly displays PTQ2's and QAT2's changed answers rather than treating them as serial or export errors.

## 4. Prediction → measurement → gap

| Stage | Record |
|---|---|
| Prediction | C-kernel int8 parity on 120/120; float parity on at least 119/120. |
| Evidence | All four C paths match the NumPy reference on 120/120; each result reports the intended board model. |
| Gap | None for the stated identity and C-reference parity checks. Accuracy remains model- and kernel-dependent, and a synthetic replay does not establish live-sensor performance. |

## 5. Skeptic's finding

The C-kernel board results are supported by the saved ordered answers, host reference, and identity fields. PTQ8 and QAT2 track the float baseline closely on this split. PTQ2's poor C accuracy is supported rather than masked; ANSI/SIMD improve it by 6/120 correct windows but still trail PTQ8 and QAT2 substantially. QAT2's 90.0% is the highest int8 result measured here, but it remains five percentage points below float's 95.0% and has only 12/20 shake examples correct.

## 6. Remaining limitations

- The test set is a fixed synthetic split reused across Targets 2–6; it is not an independent real-sensor test.
- The 2-bit archives are stored in int8 arrays, so the reported 41,048-byte model size is not a packed 2-bit size.
- Timing results are one run per model/configuration at 240 MHz; repeat measurements would quantify run-to-run variation.
- A live MPU6050 capture, field test, and deployment robustness check remain outside this replay measurement.
