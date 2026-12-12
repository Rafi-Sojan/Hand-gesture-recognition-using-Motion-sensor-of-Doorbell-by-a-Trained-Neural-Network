# Target 1 — Skeptic's Plot Report

Module 3/4: The Doorbell That Reads Your Hand  
Role: Skeptic — Ram Charan Ravulapalli

## 1. Aim

Review whether the target's evidence supports its claims and identify missing checks.

## 2. Scope of the evidence

The trace figure contains one deterministic synthetic training example per class. Four new summary plots use all 600 training windows (100 per class), supporting descriptive comparisons of generated class tendencies, not generalization or real-world recognition.

## 3. Plot-by-plot skeptical review

### 3.1 Idle baseline

A nonzero acceleration baseline is expected because gravity projects onto the sensor axes; bias, noise, and tremor add small changes.

### 3.2 Periodic gestures

Wave and circle show coordinated changes across axes. Shake has sustained rapid oscillation. These are visual patterns in the chosen examples, not class-wide statistics.

### 3.3 Knock and tilt

Knock shows a few discrete impact transients, unlike the continuous shake pattern. Tilt changes the gravity direction across axes during rotation.

### 3.4 Cross-window summary limits

The RMS and channel-profile distributions still overlap among active gestures; a difference in group medians does not prove reliable separability. Correlation panels show co-movement within the simulated windows and do not imply one channel causes another. All rows come from the same Team 24 generator and style.

### 3.5 Selection limits

The plot selects one example per class from a shuffled training list. It cannot quantify within-class variability or model performance.

## 4. Prediction → measurement → gap

| Claim | Evidence | Gap / limitation |
|---|---|---|
| Knock differs from shake | Discrete spikes vs sustained oscillation in the selected traces; distribution/profile plots add class-level context. | Synthetic generator only; active-class feature distributions overlap. |
| Shake shows more activity | Highest typical motion in the generated profile and channel-activity plots. | This is a generator-specific pattern, not a real-world measured threshold. |
| Tilt changes gravity direction | Smooth axis shift in the selected trace. | No physical sensor trial. |

## 5. Skeptic's finding

The descriptions match the displayed examples, and the added statistics broaden the comparison to 100 windows per class. The evidence remains synthetic and exploratory; it is too narrow for deployment or real-world recognition claims.

## 6. Unresolved checks

- Record predictions before inspecting future plots or measurements.
- Compare independent generator seeds or other team styles to quantify synthetic variation.
- Repeat with physical IMU data before making real-world claims.
