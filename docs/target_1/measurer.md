# Target 1 — Measurer's Plot Report

Module 3/4: The Doorbell That Reads Your Hand  
Role: Measurer — R John Niranjan

## 1. Aim

Plot one window of each gesture and describe what the signals show.

## 2. Method and measurement basis

Set TEAM=24. Generated the deterministic training set with train_list(24), selected the first shuffled training example encountered for each class, and plotted all 100 samples. Converted accelerometer counts using 8192 counts/g and gyroscope counts using 65.5 counts/(degree/s). The plot was rendered with a temporary Python 3.13.17 environment; no project dependency files were changed.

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

## 4. Prediction → measurement → gap

| Stage | Record |
|---|---|
| Prediction | No advance prediction was recorded. |
| Measurement | Six gesture plots generated; training data shape `(600, 100, 6)`, dtype int16. |
| Gap | Qualitative observations available; no preregistered numerical gap can be calculated. |

## 5. Measurer's finding

The selected synthetic windows show recognizable signal patterns; this is not a classifier-accuracy result.

## 6. Measurement limitations

One selected training example per gesture; synthetic deterministic data; no physical IMU; no repeat-window summary. Plot generated using a temporary Python 3.13.17 environment.
