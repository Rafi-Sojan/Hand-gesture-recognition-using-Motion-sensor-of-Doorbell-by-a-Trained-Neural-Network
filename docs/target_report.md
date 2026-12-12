# Target Report - The Doorbell That Reads Your Hand

Module 3/4: The Doorbell That Reads Your Hand

**Target reports:** [Target 1](target_1/target_1.md) · [Target 2](target_2/target_2.md) · [Target 3](target_3/target_3.md) · [Target 4](target_4/target_4.md) · [Target 5](target_5/target_5.md) · [Target 6](target_6/target_6.md) · [Target 7](target_7/target_7.md) · [Target 8](target_8/target_8.md) · [Target 9](target_9/target_9.md)

## 1. Aim

Complete the nine motion-gesture targets: inspect the sensor data, train a float baseline, implement and compare quantization methods, measure all eleven saved model versions on the ESP32-S3, compare placement and kernel effects, and make an evidence-based deployment recommendation.

## 2. Background

The current attached README is a Module 2 audio-acquisition assignment; this repository is the Module 3/4 motion-gesture project. Its audio missions, measurements, and board protocol do not apply here. The Team 24 threshold-analysis repository supplies the documentation model: numbered mission reports, separate Measurer and Skeptic reports, role-action tables, supporting plots/data, and audit logs. Its audio results are not reused.

Role assignments and any rotation are recorded in [commitment_memo.md](commitment_memo.md).

## 3. Prediction

Target 1 has no advance prediction recorded. Target 2 had a pre-run forecast of at least 95.0%, recorded before training but not submitted by the team. Targets 3–5 have separate pre-run analyst forecasts in their reports; none was submitted by the team. Target 6's board-parity forecast is recorded before hardware measurement. Targets 7–9 did not have numerical forecasts recorded before the available measurements; no retrospective forecast is presented as preregistered.

## 4. Method

Each target has a numbered `target_N.md` record with the reference report structure, linked `measurer.md` and `skeptic.md`, plus `plots/`, `data/`, and `audit_log.md`. Generated files live in the repository-level `artifacts/` folder, grouped by target; reusable model archives live in `artifacts/models/`.

### Project role actions

| Role | Work carried out |
|---|---|
| Builder | Created the target documentation structure, implemented the quantisation and QAT work, exported and uploaded the four Target 6 models, and fixed USB CDC frame pacing. |
| Measurer | Recorded sensor/window facts, host and board accuracy, host-board parity, per-class results, model sizes, and placement/kernel timings. |
| Skeptic | Reviewed calibration, arithmetic, prediction changes, QAT recovery/STE limits, split reuse, board identity, kernel differences, and storage claims. |
| Scribe | Organized the reports, embedded and interpreted target plots, updated board evidence and project status, and maintained the audit trail. |

## 5. Observations

| Target | Status | Evidence |
|---|---|---|
| 1. The sensor | Complete | Original gesture traces plus four cross-class motion, channel, RMS, and correlation comparisons across 600 synthetic training windows. |
| 2. The float model | Complete | 95.0% (114/120); confusion/recall and parameter-breakdown plots; 40,742 parameters. [Model](../artifacts/models/model_float.npz) and [metrics](../artifacts/target_2/float_baseline_metrics.json). |
| 3. Your quantiser | Complete with one documented answer change | 8-bit: 113/120 (94.2%); float top-1 agreement 119/120; [summary](../artifacts/target_3/quantization_summary.json). |
| 4. How low can you go? | Complete | PTQ 8/6/4/3/2-bit accuracy: 94.2/95.0/91.7/93.3/57.5%; [results](../artifacts/target_4/ptq_results.csv), [plot](../artifacts/target_4/ptq_accuracy.svg). |
| 5. The rescue | Complete on host | QAT2 reached 107/120 (89.2%), up from PTQ2's 69/120; accuracy/agreement/storage, classwise-gain, and confusion plots are in [artifacts](../artifacts/target_5/). |
| 6. Onto the board | Complete | Float/PTQ8/PTQ2/QAT2 C outputs matched the NumPy reference 120/120; board accuracy, parity, confusion, and score-margin plots are in [artifacts](../artifacts/target_6/). |
| 7. Where does the model live? | Complete | All eleven models fit in the tested placements; SRAM was fastest; cold/warm deltas ranged -0.06% to +0.34%. See [placement plots and summary](../artifacts/target_7/). |
| 8. Faster maths | Complete | SIMD was fastest for all int8 models; kernel speed, accuracy, and reference parity are compared in [kernel plots](../artifacts/target_8/). |
| 9. The verdict | Complete for the measured synthetic-data scope | All eleven models have board results. QAT8/SRAM/SIMD leads at 95.8%, 753.38 µs, and 41,048 firmware bytes. See [the comparison](../artifacts/target_9/). |

Target 1's trace view uses one synthetic window per gesture; its added summary plots use 100 training windows per class. Target 2's float MLP reached 95.0% on 114 of 120 held-out windows and has 40,742 parameters. Targets 3–6 use the same synthetic split. Target 6 established board replay accuracy/parity and captured placement/kernel timing data; it did not use a live IMU. The project-wide generator produces 32 figures from saved synthetic data and board outputs; three existing comparisons (Target 1 traces, Target 5 PTQ/QAT accuracy, and Target 6 board accuracy) are retained as well.

### Supporting data

Target 1: [original traces](../artifacts/target_1/gestures.png), [four class-comparison figures](../artifacts/target_1/plots/), and [window features](../artifacts/target_1/window_features.csv). Target 2: [confusion/recall and parameter plots](../artifacts/target_2/plots/), [model](../artifacts/models/model_float.npz), and [metrics](../artifacts/target_2/float_baseline_metrics.json). Targets 3/4: [quantisation evidence](../artifacts/target_3/), [PTQ results](../artifacts/target_4/), and [plot generator with evidence checks](../tests/test_plot.py). Target 5: [QAT results and plots](../artifacts/target_5/), [QAT8 archive](../artifacts/models/model_qat8.npz). Target 6: [preflight](../artifacts/target_6/preflight.json), [original four board results and plots](../artifacts/target_6/). Targets 7/8: [placement summaries/plots](../artifacts/target_7/) and [kernel summaries/plots](../artifacts/target_8/). Target 9: [all eleven board result files, comparison data, logs, and plots](../artifacts/target_9/). Rebuild all target plots with [tests/test_plot.py](../tests/test_plot.py).

## 6. Analysis

### Prediction -> measurement -> gap

| Target | Prediction | Measurement | Gap |
|---|---|---|---|
| 1 | Not recorded before plotting. | Qualitative traces generated and inspected. | No pre-registered prediction gap can be calculated. |
| 2 | At least 95.0% (at least 114/120). | 114/120 = 95.0%. | Threshold met exactly; six errors. |
| 3 | At least 95% accuracy and at least 95% float answer agreement. | 94.2% accuracy; 99.2% answer agreement. | Accuracy missed by 0.8 percentage points; agreement threshold met. |
| 4 | Accuracy floors of 95%, 90%, 80%, 60%, and 30% from 8-bit through 2-bit; expect an overall decline at lower bits. | 94.2%, 95.0%, 91.7%, 93.3%, and 57.5%. | 8-bit floor missed; others met; measured curve is non-monotonic. |
| 5 | Analyst thresholds: QAT 95/95/90/85/70% from 8 to 2 bits; QAT2 at least +10 pp over PTQ2. | 95.8/95.0/94.2/95.8/89.2%; QAT2 gained 31.7 pp. | All forecast floors were met; the forecast was not submitted by the team. |
| 6 | C-kernel int8 parity 120/120 and float parity at least 119/120. Analyst forecast, not submitted by the team. | All four models matched the NumPy C reference on 120/120; accuracy was 95.0/94.2/57.5/89.2% for float/PTQ8/PTQ2/QAT2. | Parity forecast met; kernel accuracy differs for PTQ2 and QAT2. |
| 7 | No numerical prediction recorded before the saved board run. | All four models fit; SRAM fastest; warm/cold delta 0.00–0.34%. | No numeric gap; small differences may be benchmark variation. |
| 8 | No numerical prediction recorded before the saved board run. | SIMD fastest; PTQ8 exact across kernels; PTQ2/QAT2 changed 11/1 answers vs C. | No numeric gap; latency and prediction parity are separate outcomes. |
| 9 | No pre-review numerical verdict recorded. | QAT8/SRAM/SIMD: 95.8%, 41,048 bytes, 753.38 µs; float: 95.0%, 162,968 bytes, 2,241.66 µs. | All eleven were measured; one-window lead is specific to the reused synthetic split. |

The report follows the reference repository's evidence style: link the data/plot, state settings and units, separate observation from interpretation, and preserve limitations in the Skeptic report and audit log. The plots represent available synthetic training/test data and one ESP32-S3 measurement session with eleven model uploads; no live MPU6050 data were captured.

## 7. What we learnt

The Target 1 trace examples support qualitative descriptions only; its added summary plots expose generated class variation but do not establish physical sensor behavior. Targets 2–9 provide host and board replay evidence on the same synthetic split. The full board sweep supports QAT8/SRAM/SIMD as the strongest measured configuration, but its 115/120 result is only one correct window above float and is not independent real-world validation. No live IMU capture was made.

## 8. LLM log

Project-wide prompts, response summaries, and verification notes are in [`llm_log.md`](llm_log.md). Target-specific use is noted in the applicable target report. Check claims against project outputs.
