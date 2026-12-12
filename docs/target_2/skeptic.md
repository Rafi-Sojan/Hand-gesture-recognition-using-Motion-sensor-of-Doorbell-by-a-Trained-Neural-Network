# Target 2 — Skeptic's Plot Report

Module 3/4: The Doorbell That Reads Your Hand  
Role: Skeptic — Ram Charan Ravulapalli

## 1. Aim

Check whether the baseline result supports its stated accuracy claim, whether the data handling is sound, and what the result cannot establish.

## 2. Scope of the evidence

The evidence is one fixed Team 24 split from the synthetic generator: 600 training windows and 120 held-out windows, 20 per class. The 95.0% forecast was not a team-registered prediction, so meeting it is not independent validation of a team forecast. No physical IMU or board measurement was made.

The train and test lists use separate ordering keys, and `get_window` adds distinct `train`/`test` keys even when numeric window IDs overlap. That prevents reuse of the same generated window. Both sets still share the Team 24 `_style` factors (amplitude, speed, tremor, and noise) and the same simulator, so the score is conditional on that generator and style.

## 3. Plot-by-plot skeptical review

The generated confusion/recall and layer-parameter plots were checked against [`confusion_matrix.csv`](../../artifacts/target_2/confusion_matrix.csv) and [`parameter_breakdown.csv`](../../artifacts/target_2/parameter_breakdown.csv). Both are embedded in the [Target 2 report](target_2.md).

### 3.1 Accuracy resolution and uncertainty

The score is 114/120. One held-out window changes overall accuracy by 1/120, or about 0.83 percentage points; one window changes a per-class score by 5 points. A pooled Wilson interval is approximately 89.5%–97.7% if these 120 windows are treated as independent Bernoulli draws from the same generator. This interval is illustrative and does not account for generator shift or physical-sensor performance.

The 95.0% result meets the recorded pre-run threshold exactly. Since the forecast was not a team prediction, the zero-point gap should not be presented as evidence of predictive skill.

### 3.2 Error concentration and consequence

Three of 20 knocks were predicted as idle (85% knock accuracy), two of 20 shakes as circle (90%), and one of 20 waves as shake (95%). Knock-to-idle is half of all errors and could mean a missed knock gesture; shake-to-circle could assign the wrong action. The 20/20 results for idle, circle, and tilt are based on only 20 synthetic examples per class and do not establish perfect class performance.

### 3.3 Split and normalization

The generator provides 100 training and 20 held-out examples per class. The notebook computes `MU` and `SD` from `Xraw` only, then applies those training statistics to both `X` and `Xt`; this avoids fitting normalization on held-out examples. The separate generation keys reduce exact sample leakage, but the shared Team 24 style keeps the train and held-out domains closely matched.

Seed 24 is recorded for initialization and training, and the parameter archive hash is recorded. No second training run or alternate seed was used, so deterministic reproducibility across environments has not been demonstrated.

### 3.4 Size is not board performance

The architecture count is internally consistent: `(600×64+64) + (64×32+32) + (32×6+6) = 40,742` parameters, or 162,968 bytes for float32 parameters. The 165,446-byte NPZ archive also contains normalization arrays and format headers. Neither value measures the compiled firmware image, board memory availability, inference latency, or whether the model has been accepted by the exporter.

## 4. Prediction → measurement → gap

| Claim | Evidence | Skeptical assessment |
|---|---|---|
| Baseline reaches at least 95% | 114/120 = 95.0% on the fixed held-out split. | Threshold met exactly; the forecast is not an independent team prediction. |
| Errors are evenly distributed | Six errors: three knock→idle, two shake→circle, one wave→shake. | Half the mistakes are knocks missed as idle; aggregate accuracy masks this class-specific weakness. |
| Split is held out | Separate train/test list and window-generation keys; training-only normalization. | No exact window reuse is indicated, but both splits share the same Team 24 simulator/style. |
| Archive size predicts deployment fit | 162,968 parameter bytes; 165,446-byte NPZ. | Neither is a measurement of board fit, flash use, SRAM use, or inference time. |

## 5. Skeptic's finding

This is a valid baseline measurement for the specified synthetic split, with training-only normalization and a traceable model archive. The supported claim is 95.0% on these 120 Team 24 held-out windows. The result does not establish reliability on real visitors, other team styles, other seeds, or the ESP32-S3.

## 6. Unresolved checks

- Compare quantised predictions against this float model on the identical 120 windows and inspect the knock-to-idle cases.
- Repeat training with another seed and, if the project permits, other team styles to quantify run and generator variation.
- Exercise the archive through the exporter using a separate output file before any board upload; then measure actual board memory and latency under Targets 6–8.
- Collect physical IMU examples before making real-world recognition claims.
