# Target 1 — Measurer's Plot Report

Module 3/4: The Doorbell That Reads Your Hand  
Role: Measurer — R John Niranjan

## 1. Aim

Describe one window per gesture and measure class-level differences across the synthetic training windows.

## 2. Method and measurement basis

Set TEAM=24 and generated the deterministic (600, 100, 6) int16 training set. The original trace figure selects one shuffled training example per class. Additional comparison plots summarize class profiles, per-axis activity, dynamic acceleration/gyro RMS distributions, and within-window channel correlations across all 600 training windows. Accelerometer and gyroscope counts use 8192 counts/g and 65.5 counts/(degree/s); feature rows are in [window_features.csv](../../artifacts/target_1/window_features.csv).

## 3. Plot-by-plot observations and interpretation

[View `gestures.png`](../../artifacts/target_1/gestures.png)

### 3.1 Idle

The trace stays near a gravity baseline with small tremor and variation.

### 3.2 Wave

The trace shows periodic side-to-side acceleration and angular-rate changes.

### 3.3 Circle

The trace shows coordinated movement across acceleration and gyroscope axes.

### 3.4 Shake

The trace has sustained rapid oscillations.

### 3.5 Knock

The trace has a few separated, sharp impact spikes with short rebounds.

### 3.6 Tilt

The trace shows a smooth gravity-direction change with a rotation-rate pulse.

### 3.7 Cross-window class comparisons

The median motion profiles and channel activity show the strongest typical motion for shake and the lowest for idle. Window-level RMS distributions show broad separation of idle from active gestures but overlap among circle, knock, and tilt. The per-gesture correlation panels compare co-movement among six channels; they are descriptive relationships, not causal or physical-sensor claims. All four figures are embedded in the [Target 1 report](target_1.md).

## 4. Prediction → measurement → gap

| Stage | Record |
|---|---|
| Prediction | No advance prediction was recorded. |
| Measurement | Six selected traces plus four class comparison plots generated; features computed from 600 windows, data shape `(600, 100, 6)`, dtype int16. |
| Gap | Qualitative observations available; no preregistered numerical gap can be calculated. |

## 5. Measurer's finding

The selected windows show recognizable patterns; the cross-window summaries show class-level tendencies and overlap. These remain descriptive synthetic-data measurements, not classifier-accuracy results.

## 6. Measurement limitations

Synthetic deterministic data only; no physical IMU or independent generator seed. The trace plot uses one selected example per gesture, while summary plots use 100 windows per class; overlapping distributions and channel correlations do not establish separability or causation.
