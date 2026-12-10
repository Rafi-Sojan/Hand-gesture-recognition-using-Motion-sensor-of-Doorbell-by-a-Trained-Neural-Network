# Target 1 - The sensor

Module 3/4: The Doorbell That Reads Your Hand

**Plot analyses:** [Measurer report](measurer.md) · [Skeptic report](skeptic.md)

## 1. Aim

Plot one window of each gesture and describe what the signals show.

## 2. Background

The project supplies synthetic 2-second IMU windows sampled at 50 Hz: 100 samples x 6 channels. The notebook plots acceleration and gyroscope traces for six gesture classes. The sibling threshold-analysis repository's mission report is used as a documentation reference for separating method, observations, analysis, limitations, and linked evidence; its audio measurements do not apply here.

## 3. Prediction

No prediction was written down before the plot was generated. Record predictions before measurement for later targets.

## 4. Method

Set TEAM=24. Generated the deterministic training set with train_list(24), selected the first shuffled training example encountered for each class, and plotted all 100 samples. Converted accelerometer counts using 8192 counts/g and gyroscope counts using 65.5 counts/(degree/s). The plot was rendered with a temporary Python 3.13.17 environment; no project dependency files were changed.

### Target 1 role actions

| Role | Work carried out |
|---|---|
| Builder | Done: assistant generated the six-panel chart and saved it in the repository and target plots folder. |
| Measurer | Done: assistant confirmed the (600, 100, 6) int16 training array, selected one example per class, and applied the sensor-unit conversions. |
| Skeptic | Done: assistant checked the visual interpretations and recorded the synthetic-data and single-example limitations. |
| Scribe | Done: assistant documented Q1, method, limitations, and LLM use in the report and logs. |

## 5. Observations

![Six-panel view of one synthetic sensor window per gesture.](plots/gestures.png)


- **Idle:** mostly steady gravity baseline with small tremor and variation.
- **Wave:** periodic side-to-side acceleration and angular-rate changes.
- **Circle:** coordinated multi-axis acceleration and gyro movement.
- **Shake:** sustained rapid oscillations.
- **Knock:** a few separated, sharp impact spikes with short rebounds.
- **Tilt:** a smooth change in gravity direction across axes, with a rotation-rate pulse.

### Supporting data

The chart is saved at [plots/gestures.png](plots/gestures.png). The selected raw windows were generated from the notebook and were not saved as separate files in `data/`.

## 6. Analysis

### Prediction -> measurement -> gap

| Stage | Record |
|---|---|
| Prediction | No prediction was recorded before plotting. |
| Measurement | Generated and inspected one synthetic training window per gesture. |
| Gap | No pre-registered prediction exists, so a prediction-to-measurement difference cannot be calculated. |

Knock differs from shake by its few discrete transients rather than continuous oscillation. Tilt changes the gravity vector as the sensor rotates; the other gestures are characterized more by translation, repeated motion, or impacts. Idle acceleration remains nonzero because a stationary accelerometer measures gravity projected onto its axes, plus bias, noise, and tremor.

## 7. What we learnt

The signals have recognizable shapes in the supplied synthetic examples. One example per class is illustrative only; it does not establish generalization or classifier accuracy. No physical IMU was read.


