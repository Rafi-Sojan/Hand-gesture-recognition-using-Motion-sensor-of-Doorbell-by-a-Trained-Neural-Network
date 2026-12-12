# Target 1 - The sensor

Module 3/4: The Doorbell That Reads Your Hand

**Plot analyses:** [Measurer report](measurer.md) · [Skeptic report](skeptic.md)

## 1. Aim

Plot one window of each gesture, compare class-level motion and channel activity, and describe what the available synthetic signal evidence shows.

## 2. Background

The project supplies synthetic 2-second IMU windows sampled at 50 Hz: 100 samples x 6 channels. The notebook plots acceleration and gyroscope traces for six gesture classes. The sibling threshold-analysis repository's mission report is used as a documentation reference for separating method, observations, analysis, limitations, and linked evidence; its audio measurements do not apply here.

## 3. Prediction

No prediction was written down before the plot was generated. Record predictions before measurement for later targets.

## 4. Method

Set TEAM=24. Generated the deterministic training set with train_list(24), selected the first shuffled training example encountered for each class for the original trace plot, then computed features for all 600 training windows (100 per class). Converted accelerometer counts using 8192 counts/g and gyroscope counts using 65.5 counts/(degree/s). Compared per-class motion profiles, channel activity, window-level dynamic acceleration/gyro RMS distributions, and within-window channel correlations. The plots were rendered with a temporary Python environment; no project dependency files were changed.

### Target 1 role actions

| Role | Work carried out |
|---|---|
| Builder | Generated the original six-panel trace and four class-comparison plots, with a reproducible feature CSV and manifest. |
| Measurer | Checked the (600, 100, 6) int16 training array, the one-example-per-class trace selection, unit conversions, and 600 derived feature rows. |
| Skeptic | Compared class patterns across many generated windows and reviewed overlap, synthetic-data, and correlation limitations. |
| Scribe | Documented the observations, comparison relationships, limits, and evidence links. |

## 5. Observations

![Six-panel view of one synthetic sensor window per gesture.](../../artifacts/target_1/gestures.png)

![Class median acceleration and gyro motion profiles with interquartile bands.](../../artifacts/target_1/plots/class_motion_profiles.png)

The class profiles compare median dynamic acceleration and gyro magnitude across the full two-second window; shaded bands show the middle half of generated windows. Shake has the strongest recurring motion, while idle stays near baseline. The bands also show within-class variation, so the selected traces above are not representative guarantees.

![Per-class activity across the six accelerometer and gyroscope channels.](../../artifacts/target_1/plots/class_channel_activity.png)

This comparison shows that gestures distribute activity differently across axes. Shake is high across several channels; tilt has pronounced rotational activity; knock concentrates energy into shorter, sharper events. These are descriptive patterns in the generator and do not establish a physical sensor signature.

![Distributions of dynamic acceleration and gyro RMS features by gesture.](../../artifacts/target_1/plots/window_feature_distributions.png)

The window-level distributions separate idle from the more active gestures, while active classes overlap. Circle and knock can have similar acceleration RMS despite different time profiles, illustrating why a single aggregate feature cannot identify a gesture reliably.

![Within-window six-channel correlations, shown separately by gesture.](../../artifacts/target_1/plots/channel_correlation_by_gesture.png)

The correlation panels compare channel relationships by class. Correlation describes co-movement in these generated windows, not causation, and a relationship in this synthetic training split need not hold for a mounted IMU.


- **Idle:** mostly steady gravity baseline with small tremor and variation.
- **Wave:** periodic side-to-side acceleration and angular-rate changes.
- **Circle:** coordinated multi-axis acceleration and gyro movement.
- **Shake:** sustained rapid oscillations.
- **Knock:** a few separated, sharp impact spikes with short rebounds.
- **Tilt:** a smooth change in gravity direction across axes, with a rotation-rate pulse.

### Supporting data

The selected trace chart is [gestures.png](../../artifacts/target_1/gestures.png); comparison figures are in [artifacts/target_1/plots](../../artifacts/target_1/plots/). The 600-window feature table is [window_features.csv](../../artifacts/target_1/window_features.csv), and plot inputs/outputs are indexed in [plot_manifest.json](../../artifacts/target_1/plot_manifest.json). The selected raw windows were generated from the notebook and were not saved as separate files in `data/`.

## 6. Analysis

### Prediction -> measurement -> gap

| Stage | Record |
|---|---|
| Prediction | No prediction was recorded before plotting. |
| Measurement | Generated and inspected one synthetic training window per gesture, then compared six classes over all 600 synthetic training windows using channel profiles, RMS distributions, and correlation matrices. |
| Gap | No pre-registered prediction exists, so a prediction-to-measurement difference cannot be calculated. |

Knock differs from shake by its few discrete transients rather than continuous oscillation. Tilt changes the gravity vector as the sensor rotates; the other gestures are characterized more by translation, repeated motion, or impacts. Idle acceleration remains nonzero because a stationary accelerometer measures gravity projected onto its axes, plus bias, noise, and tremor.

## 7. What we learnt

The signals have recognizable shapes in the supplied synthetic examples. Cross-window plots reveal broad class-level differences and overlap: shake has the highest typical motion, idle the lowest, and aggregate acceleration features alone do not distinguish every active gesture. These analyses use generated training windows and are descriptive; they do not establish generalization or classifier accuracy. No physical IMU was read.


