# Target 5 — Measurer's Plot Report

Module 3/4: The Doorbell That Reads Your Hand  
Role: Measurer — Shlok Chaudhary (proposed rotation; team confirmation pending)

## 1. Aim

Measure QAT against PTQ on the fixed 120-window held-out split at five weight widths.

## 2. Method and measurement basis

Started from the saved Team 24 float archive after reproducing its normalization and Target 2 accuracy. Recomputed the seeded 300-window training-only calibration and matched Target 3. Fine-tuned a copy of the float model for 15 epochs per bit width using Adam at 0.0003, batch size 32, dropout 0.3, and seed 1024. Activation fake quantization used 8 bits; weight fake quantization and final quantization used the tested width. Evaluated the final quantized models with the notebook int32-accumulation function. Runtime: CPython 3.11.18, PyTorch 2.15.0+cpu, NumPy 2.2.6.

## 3. Plot-by-plot observations and interpretation

The plot compares PTQ and QAT accuracy against nominal weight width and includes the 95.0% float baseline. QAT improves 8-bit by 1.7 pp, 4-bit and 3-bit by 2.5 pp each, and 2-bit by 31.7 pp; 6-bit ties PTQ. At 2 bits QAT reaches 107/120 (89.2%), 38 more correct windows than PTQ.

Each QAT archive remains 45,296 bytes because the current exporter stores each weight in an int8 slot; QAT does not implement sub-byte packing.

The new multi-panel comparison relates accuracy, float-answer agreement, and actual archive size. QAT2 gains are concentrated in circle (+12/20), tilt (+11/20), and idle (+6/20); the heatmap shows small negative changes for shake and knock at 3 bits. Confusion matrices show that aggregate accuracy can conceal those classwise changes. These figures are embedded with explanations in the [Target 5 report](target_5.md).

![Held-out PTQ, QAT, and float accuracy by weight width.](../../artifacts/target_5/ptq_vs_qat.png)

## 4. Prediction → measurement → gap

| Stage | Record |
|---|---|
| Prediction | QAT floors: 95%, 95%, 90%, 85%, and 70% for 8/6/4/3/2 bits; QAT2 gain at least 10 pp. Forecast recorded before measurement, not submitted by the team. |
| Measurement | 95.8%, 95.0%, 94.2%, 95.8%, and 89.2%; QAT2 gained 31.7 pp over PTQ2. |
| Gap | Every accuracy floor and the QAT2 gain forecast were met; 6-bit did not improve. |

## 5. Measurer's finding

QAT's largest benefit was at 2 bits, where host accuracy rose from 57.5% to 89.2%. Target 6 later measured the selected QAT2 archive on the ESP32-S3: its C path matched the NumPy reference on all 120 windows and reached 107/120; ANSI/SIMD reached 108/120. These results still use one fixed synthetic split. The other QAT bit widths remain host-only.

## 6. Measurement limitations

The five widths share one held-out split and a fixed training seed. Results are sensitive to that split and seed; repeated tuning against the same test labels risks overfitting model selection. The 6-bit tie shows QAT is not guaranteed to improve each width. See [qat_results.json](../../artifacts/target_5/qat_results.json), [qat_results.csv](../../artifacts/target_5/qat_results.csv), and the [audit log](audit_log.md).
