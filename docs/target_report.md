# Target Report - The Doorbell That Reads Your Hand

Module 3/4: The Doorbell That Reads Your Hand

**Target reports:** [Target 1](target_1/target_1.md) · [Target 2](target_2/target_2.md) · [Target 3](target_3/target_3.md) · [Target 4](target_4/target_4.md) · [Target 5](target_5/target_5.md) · [Target 6](target_6/target_6.md) · [Target 7](target_7/target_7.md) · [Target 8](target_8/target_8.md) · [Target 9](target_9/target_9.md)

## 1. Aim

Complete the nine motion-gesture targets: inspect the sensor data, train a float baseline, implement and compare quantization methods, deploy four model versions to the ESP32-S3, measure placement and kernel effects, and make an evidence-based deployment recommendation.

## 2. Background

The current attached README is a Module 2 audio-acquisition assignment; this repository is the Module 3/4 motion-gesture project. Its audio missions, measurements, and board protocol do not apply here. The Team 24 threshold-analysis repository supplies the documentation model: numbered mission reports, separate Measurer and Skeptic reports, role-action tables, supporting plots/data, and audit logs. Its audio results are not reused.

Role assignments and any rotation are recorded in [commitment_memo.md](commitment_memo.md).

## 3. Prediction

Target 1 has no advance prediction recorded. Target 2 had a pre-run forecast of at least 95.0%, recorded before training but not submitted by the team. Targets 3 and 4 have separate pre-run analyst forecasts in their reports; neither forecast was submitted by the team. Keep numerical predictions separate from measurements for the remaining targets.

## 4. Method

Each target has a numbered `target_N.md` record with the reference report structure, linked `measurer.md` and `skeptic.md`, plus `plots/`, `data/`, and `audit_log.md`. Generated files live in the repository-level `artifacts/` folder, grouped by target; reusable model archives live in `artifacts/models/`.

### Project role actions

| Role | Work carried out |
|---|---|
| Builder | Created the target documentation structure, completed the Target 1 plot, trained/saved the Target 2 baseline, implemented Target 3 quantisation and Target 4 PTQ runs, and added `tests/test_plot.py`. |
| Measurer | Recorded sensor-window facts, baseline accuracy, quantisation error, held-out predictions, per-class PTQ results, storage, and plot reproduction checks. |
| Skeptic | Reproduced the held-out split and reviewed calibration leakage, integer arithmetic, prediction changes, low-bit non-monotonicity, uncertainty, and storage claims. |
| Scribe | Organized the reports, embedded and interpreted the Target 3/4 plots, linked their CSV/JSON data, and recorded role evidence in audit logs. |

## 5. Observations

| Target | Status | Evidence |
|---|---|---|
| 1. The sensor | Complete | Team 24 synthetic plot and qualitative Q1 analysis. |
| 2. The float model | Complete | 95.0% (114/120) held-out accuracy; 40,742 parameters; [model](../artifacts/models/model_float.npz) and [metrics](../artifacts/target_2/float_baseline_metrics.json). |
| 3. Your quantiser | Complete with one documented answer change | 8-bit: 113/120 (94.2%); float top-1 agreement 119/120; [summary](../artifacts/target_3/quantization_summary.json). |
| 4. How low can you go? | Complete | PTQ 8/6/4/3/2-bit accuracy: 94.2/95.0/91.7/93.3/57.5%; [results](../artifacts/target_4/ptq_results.csv), [plot](../artifacts/target_4/ptq_accuracy.svg). |
| 5. The rescue | Pending | No QAT results. |
| 6. Onto the board | Pending | No Team 24 model archives or board result JSON; firmware header still names demo. |
| 7. Where does the model live? | Pending | No placement measurements. |
| 8. Faster maths | Pending | No kernel measurements. |
| 9. The verdict | Pending | Requires earlier target measurements. |

Target 1 used one synthetic window per gesture. Target 2's float MLP reached 95.0% on 114 of 120 held-out windows and has 40,742 parameters. Targets 3 and 4 use that same synthetic split; no board accuracy, latency, placement capacity, or kernel speed-up is available yet.

### Supporting data

Target 1 plot: [gestures.png](../artifacts/target_1/gestures.png). Target 2 evidence: [model](../artifacts/models/model_float.npz), [metrics](../artifacts/target_2/float_baseline_metrics.json), and [confusion matrix](../artifacts/target_2/confusion_matrix.csv). Target 3 evidence: [quantisation summary](../artifacts/target_3/quantization_summary.json), [layer metrics](../artifacts/target_3/layer_quantization_metrics.csv), and [plot manifest](../artifacts/target_3/plot_manifest.json). Target 4 evidence: [PTQ results](../artifacts/target_4/ptq_results.json), [plot manifest](../artifacts/target_4/plot_manifest.json), and per-bit confusion matrices. Both plot sets are rebuilt and evidence-checked by [tests/test_plot.py](../tests/test_plot.py). Targets 5–9 have no generated measurement data yet.

## 6. Analysis

### Prediction -> measurement -> gap

| Target | Prediction | Measurement | Gap |
|---|---|---|---|
| 1 | Not recorded before plotting. | Qualitative traces generated and inspected. | No pre-registered prediction gap can be calculated. |
| 2 | At least 95.0% (at least 114/120). | 114/120 = 95.0%. | Threshold met exactly; six errors. |
| 3 | At least 95% accuracy and at least 95% float answer agreement. | 94.2% accuracy; 99.2% answer agreement. | Accuracy missed by 0.8 percentage points; agreement threshold met. |
| 4 | Accuracy floors of 95%, 90%, 80%, 60%, and 30% from 8-bit through 2-bit; expect an overall decline at lower bits. | 94.2%, 95.0%, 91.7%, 93.3%, and 57.5%. | 8-bit floor missed; others met; measured curve is non-monotonic. |
| 5-9 | Pending. | Pending. | Compare after each target is run. |

The report follows the reference repository's evidence style: link the data/plot, state settings and units, separate observation from interpretation, and preserve limitations in the Skeptic report and audit log.

## 7. What we learnt

The Target 1 examples support qualitative descriptions of the supplied synthetic signals only. A single example per class does not show class variability or model generalization. Target 2 establishes the float baseline; Targets 3 and 4 add host-only PTQ evidence on the same synthetic split. Targets 5–9 remain open, so no final deployment recommendation is supported yet.

## 8. LLM log

Project-wide prompts, response summaries, and verification notes are in [`llm_log.md`](llm_log.md). Target-specific use is noted in the applicable target report. Check claims against project outputs.
