# Target 1 — Skeptic's Plot Report

Module 3/4: The Doorbell That Reads Your Hand  
Role: Skeptic — Ram Charan Ravulapalli

## 1. Aim

Review whether the target's evidence supports its claims and identify missing checks.

## 2. Scope of the evidence

The figure contains one deterministic synthetic training example per class. It supports a qualitative description of those windows only, not generalization or real-world recognition.

## 3. Plot-by-plot skeptical review

### 3.1 Idle baseline

A nonzero acceleration baseline is expected because gravity projects onto the sensor axes; bias, noise, and tremor add small changes.

### 3.2 Periodic gestures

Wave and circle show coordinated changes across axes. Shake has sustained rapid oscillation. These are visual patterns in the chosen examples, not class-wide statistics.

### 3.3 Knock and tilt

Knock shows a few discrete impact transients, unlike the continuous shake pattern. Tilt changes the gravity direction across axes during rotation.

### 3.4 Selection limits

The plot selects one example per class from a shuffled training list. It cannot quantify within-class variability or model performance.

## 4. Prediction → measurement → gap

| Claim | Evidence | Gap / limitation |
|---|---|---|
| Knock differs from shake | Discrete spikes vs sustained oscillation in the plot. | One synthetic sample per class. |
| Tilt changes gravity direction | Smooth axis shift in the selected trace. | No physical sensor trial. |

## 5. Skeptic's finding

The descriptions match the displayed examples, but the evidence is too narrow for accuracy or deployment claims.

## 6. Unresolved checks

- Record predictions before inspecting future plots or measurements.
- Compare multiple generated windows per class.
- Repeat with physical IMU data before making real-world claims.
