# Target Report - The Doorbell That Reads Your Hand

Module 3/4: The Doorbell That Reads Your Hand

**Target reports:** [Target 1](target_1/target_1.md) · [Target 2](target_2/target_2.md) · [Target 3](target_3/target_3.md) · [Target 4](target_4/target_4.md) · [Target 5](target_5/target_5.md) · [Target 6](target_6/target_6.md) · [Target 7](target_7/target_7.md) · [Target 8](target_8/target_8.md) · [Target 9](target_9/target_9.md)

## 1. Aim

Complete the nine motion-gesture targets: inspect the sensor data, train a float baseline, implement and compare quantization methods, deploy four model versions to the ESP32-S3, measure placement and kernel effects, and make an evidence-based deployment recommendation.

## 2. Background

The current attached README is a Module 2 audio-acquisition assignment; this repository is the Module 3/4 motion-gesture project. Its audio missions, measurements, and board protocol do not apply here. The Team 24 threshold-analysis repository supplies the documentation model: numbered mission reports, separate Measurer and Skeptic reports, role-action tables, supporting plots/data, and audit logs. Its audio results are not reused.

Role assignments and any rotation are recorded in [commitment_memo.md](commitment_memo.md).

## 3. Prediction

Target 1 has no advance prediction recorded. For each remaining target, write a prediction before running code or measurements. Numerical predictions must be separated from measured results.

## 4. Method

Each target has a numbered `target_N.md` record with the reference report structure, linked `measurer.md` and `skeptic.md`, plus `plots/`, `data/`, and `audit_log.md`. The project-level evidence files remain in their target folders.

### Project role actions

| Role | Work carried out |
|---|---|
| Builder | Created the target documentation structure and completed the Target 1 plot artifact. |
| Measurer | Recorded the Target 1 array shape, dtype, sample selection, and unit conversions; later measurements remain pending. |
| Skeptic | Reviewed the Target 1 interpretations and documented evidence limits; later evidence reviews remain pending. |
| Scribe | Organized the nine target reports, role reports, plots/data folders, and audit records. |

## 5. Observations

| Target | Status | Evidence |
|---|---|---|
| 1. The sensor | Complete | Team 24 synthetic plot and qualitative Q1 analysis. |
| 2. The float model | Pending | No training output or baseline accuracy. |
| 3. Your quantiser | Pending | Notebook TODOs remain. |
| 4. How low can you go? | Pending | No PTQ results. |
| 5. The rescue | Pending | No QAT results. |
| 6. Onto the board | Pending | No Team 24 model archives or board result JSON; firmware header still names demo. |
| 7. Where does the model live? | Pending | No placement measurements. |
| 8. Faster maths | Pending | No kernel measurements. |
| 9. The verdict | Pending | Requires earlier target measurements. |

Target 1's training array had shape `(600, 100, 6)` and dtype `int16`. One example per gesture was plotted with the project's accelerometer and gyroscope conversions. No model accuracy, board latency, placement capacity, or kernel speed-up is available yet.

### Supporting data

Target 1 plot: [gestures.png](target_1/plots/gestures.png). Targets 2–9 have no generated data files yet.

## 6. Analysis

### Prediction -> measurement -> gap

| Target | Prediction | Measurement | Gap |
|---|---|---|---|
| 1 | Not recorded before plotting. | Qualitative traces generated and inspected. | No pre-registered prediction gap can be calculated. |
| 2-9 | Pending. | Pending. | Compare after each target is run. |

The report follows the reference repository's evidence style: link the data/plot, state settings and units, separate observation from interpretation, and preserve limitations in the Skeptic report and audit log.

## 7. What we learnt

The Target 1 examples support qualitative descriptions of the supplied synthetic signals only. A single example per class does not show class variability or model generalization. Targets 2-9 remain open; no final deployment recommendation is supported yet.

## 8. LLM log

Project-wide prompts, response summaries, and verification notes are in [`llm_log.md`](llm_log.md). Target-specific use is noted in the applicable target report. Check assistant-supported claims against project outputs.
