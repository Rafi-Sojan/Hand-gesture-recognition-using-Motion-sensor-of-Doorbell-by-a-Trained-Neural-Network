# Target Report - The Doorbell That Reads Your Hand

Module 3/4: The Doorbell That Reads Your Hand

**Target reports:** [Target 1](target_1/target_1.md) · [Target 2](target_2/target_2.md) · [Target 3](target_3/target_3.md) · [Target 4](target_4/target_4.md) · [Target 5](target_5/target_5.md) · [Target 6](target_6/target_6.md) · [Target 7](target_7/target_7.md) · [Target 8](target_8/target_8.md) · [Target 9](target_9/target_9.md)

## 1. Aim

Complete the nine motion-gesture targets: inspect the sensor data, train a float baseline, implement and compare quantization methods, deploy four model versions to the ESP32-S3, measure placement and kernel effects, and make an evidence-based deployment recommendation.

## 2. Background

The current attached README is a Module 2 audio-acquisition assignment; this repository is the Module 3/4 motion-gesture project. Its audio missions, measurements, and board protocol do not apply here. The Team 24 threshold-analysis repository supplies the documentation model: numbered mission reports, separate Measurer and Skeptic reports, role-action tables, supporting plots/data, and audit logs. Its audio results are not reused.

Role assignments and any rotation are recorded in [commitment_memo.md](commitment_memo.md).

## 3. Prediction

Target 1 has no advance prediction recorded. Target 2 had a pre-run forecast of at least 95.0%, recorded before training but not submitted by the team. Record a prediction before running each remaining target and keep numerical predictions separate from measurements.

## 4. Method

Each target has a numbered `target_N.md` record with the reference report structure, linked `measurer.md` and `skeptic.md`, plus `plots/`, `data/`, and `audit_log.md`. Generated files live in the repository-level `artifacts/` folder, grouped by target; reusable model archives live in `artifacts/models/`.

### Project role actions

| Role | Work carried out |
|---|---|
| Builder | Created the target documentation structure, completed the Target 1 plot, and trained/saved the Target 2 float baseline. |
| Measurer | Recorded Target 1 sensor-window facts and Target 2 held-out accuracy, per-class errors, parameter count, and archive size. |
| Skeptic | Reviewed evidence limits for Targets 1 and 2, including synthetic-data scope and held-out split handling. |
| Scribe | Organized the nine target reports, role reports, plots/data folders, and audit records. |

## 5. Observations

| Target | Status | Evidence |
|---|---|---|
| 1. The sensor | Complete | Team 24 synthetic plot and qualitative Q1 analysis. |
| 2. The float model | Complete | 95.0% (114/120) held-out accuracy; 40,742 parameters; [model](../artifacts/models/model_float.npz) and [metrics](../artifacts/target_2/float_baseline_metrics.json). |
| 3. Your quantiser | Pending | Notebook TODOs remain. |
| 4. How low can you go? | Pending | No PTQ results. |
| 5. The rescue | Pending | No QAT results. |
| 6. Onto the board | Pending | No Team 24 model archives or board result JSON; firmware header still names demo. |
| 7. Where does the model live? | Pending | No placement measurements. |
| 8. Faster maths | Pending | No kernel measurements. |
| 9. The verdict | Pending | Requires earlier target measurements. |

Target 1 used one synthetic window per gesture. Target 2's float MLP reached 95.0% on 114 of 120 held-out windows and has 40,742 parameters; no board latency, placement capacity, or kernel speed-up is available yet.

### Supporting data

Target 1 plot: [gestures.png](../artifacts/target_1/gestures.png). Target 2 evidence: [model](../artifacts/models/model_float.npz), [metrics](../artifacts/target_2/float_baseline_metrics.json), and [confusion matrix](../artifacts/target_2/confusion_matrix.csv). Targets 3–9 have no generated data files yet.

## 6. Analysis

### Prediction -> measurement -> gap

| Target | Prediction | Measurement | Gap |
|---|---|---|---|
| 1 | Not recorded before plotting. | Qualitative traces generated and inspected. | No pre-registered prediction gap can be calculated. |
| 2 | At least 95.0% (at least 114/120). | 114/120 = 95.0%. | Threshold met exactly; six errors. |
| 3-9 | Pending. | Pending. | Compare after each target is run. |

The report follows the reference repository's evidence style: link the data/plot, state settings and units, separate observation from interpretation, and preserve limitations in the Skeptic report and audit log.

## 7. What we learnt

The Target 1 examples support qualitative descriptions of the supplied synthetic signals only. A single example per class does not show class variability or model generalization. Target 2 establishes the float baseline; Targets 3-9 remain open, so no final deployment recommendation is supported yet.

## 8. LLM log

Project-wide prompts, response summaries, and verification notes are in [`llm_log.md`](llm_log.md). Target-specific use is noted in the applicable target report. Check claims against project outputs.
