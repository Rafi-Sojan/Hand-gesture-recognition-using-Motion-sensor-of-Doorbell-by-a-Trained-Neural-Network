# Target 5 - The rescue

Module 3/4: The Doorbell That Reads Your Hand

**Plot analyses:** [Measurer report](measurer.md) · [Skeptic report](skeptic.md)

## 1. Aim

Implement fake_quant with a straight-through estimator, fine-tune with QAT, and compare QAT with PTQ across bit widths.

## 2. Background

QAT exposes training to fake quantization so the model can adapt to quantization error. In the forward pass, `fake_quant` uses symmetric clipping and `floor(x / scale + 0.5)` to match the project quantizer; the straight-through estimator passes the gradient through as identity.

## 3. Prediction

Pre-run analyst forecast, recorded before measurement and not submitted by the team: QAT accuracy will be at least 95% at 8 bits, 95% at 6 bits, 90% at 4 bits, 85% at 3 bits, and 70% at 2 bits. At 2 bits, QAT will improve on PTQ by at least 10 percentage points.

## 4. Method

Loaded the saved Team 24 float archive and regenerated its deterministic training and held-out windows; normalization and float accuracy reproduced Target 2. Recomputed the existing 300-window training-only calibration and matched Target 3. For each of 8, 6, 4, 3, and 2 bits, copied the float weights into the QAT MLP, applied 8-bit fake quantization to activations and the selected symmetric weight quantizer during training, then fine-tuned for 15 epochs with Adam (learning rate 0.0003, batch 32, dropout 0.3, seed 1024). The final weights were quantized using the same PTQ function and evaluated with the same int32-accumulation forward path on the fixed 120 held-out windows. Environment: CPython 3.11.18, PyTorch 2.15.0+cpu, NumPy 2.2.6. Results, confusion matrices, plot, manifest, and exportable archives are saved under `artifacts/target_5/` and `artifacts/models/`.

The proposed Target 5 rotation assigns Builder to Ram Charan Ravulapalli, Measurer to Shlok Chaudhary, Skeptic to Rafi Sojan S, and Scribe to R John Niranjan; team confirmation remains pending.

### Target 5 role actions

| Role | Work carried out |
|---|---|
| Builder | Implemented symmetric fake quantization with half-up rounding, clipping, and an identity straight-through gradient; fine-tuned and saved QAT models for all five widths. |
| Measurer | Reproduced the saved baseline and Target 3 calibration, evaluated all QAT models on the same 120 windows, and recorded accuracy, float agreement, and confusion counts. |
| Skeptic | Compared the plotted results and source metrics, checked the large 2-bit recovery and unchanged 6-bit score, and documented fixed-split and STE limitations. |
| Scribe | Recorded forecast, method, outcomes, Q4/Q5 explanations, artifact links, and audit trail. Proposed role rotation remains subject to team confirmation. |

## 5. Observations

| Weight bits | PTQ correct | PTQ accuracy | QAT correct | QAT accuracy | Change | QAT/float agreement |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 113/120 | 94.2% | 115/120 | 95.8% | +1.7 pp | 117/120 |
| 6 | 114/120 | 95.0% | 114/120 | 95.0% | 0.0 pp | 116/120 |
| 4 | 110/120 | 91.7% | 113/120 | 94.2% | +2.5 pp | 117/120 |
| 3 | 112/120 | 93.3% | 115/120 | 95.8% | +2.5 pp | 115/120 |
| 2 | 69/120 | 57.5% | 107/120 | 89.2% | +31.7 pp | 106/120 |

QAT raised the 2-bit result by 38 correct windows. It did not improve every setting: 6-bit stayed at 114/120. QAT2 class counts were idle 20/20, wave 19/20, circle 17/20, shake 12/20, knock 19/20, and tilt 20/20.

All five QAT NPZ archives are 45,296 bytes: the current format stores weights in int8 slots regardless of the nominal quantization width.

![Target 5 PTQ and QAT accuracy by weight width compared with the float baseline.](../../artifacts/target_5/ptq_vs_qat.png)

![Accuracy, prediction agreement, and saved archive size across PTQ and QAT widths.](../../artifacts/target_5/plots/ptq_qat_accuracy_agreement_storage.png)

This comparison relates three outcomes: QAT preserves or improves held-out accuracy at each width, prediction agreement with float varies separately from accuracy, and the saved NPZ archive size is unchanged across nominal bit widths. The archive is 45,296 bytes for each quantized model because weights still occupy int8 slots; nominal 2-bit or 3-bit values are not packed into smaller storage.

![Per-class change in correct predictions from PTQ to QAT.](../../artifacts/target_5/plots/classwise_qat_gain.png)

The largest gains are at 2 bits: circle improves by 12/20, tilt by 11/20, idle by 6/20, knock by 4/20, shake by 3/20, and wave by 2/20. At 3 bits, shake and knock each lose one correct example while other gains offset them. QAT's aggregate improvement therefore does not mean every class or width benefits.

![Held-out confusion matrices comparing PTQ and QAT at each weight width.](../../artifacts/target_5/plots/qat_confusion_matrices.png)

Across these panels, the largest structural change is the 2-bit recovery: PTQ2 mistakes are concentrated in circle, shake, and tilt, while QAT2 raises those class counts. The plotted matrices use the same 120 examples for every model, so the cells are paired outcomes rather than independent samples.

### Supporting data

- [PTQ/QAT summary](../../artifacts/target_5/qat_results.json) and [CSV table](../../artifacts/target_5/qat_results.csv)
- [Plot manifest](../../artifacts/target_5/plot_manifest.json) and [notebook implementation](../../notebook/doorbell_gesture.ipynb)
- [QAT confusion matrices](../../artifacts/target_5/) and exportable [QAT2 model](../../artifacts/models/model_qat2.npz)
- [Classwise PTQ-to-QAT counts](../../artifacts/target_5/classwise_comparison.csv), plot manifest, and new comparison figures are in [artifacts/target_5](../../artifacts/target_5/).
- Exportable QAT models for every tested width are saved as `artifacts/models/model_qat{bits}.npz`.

## 6. Analysis

### Prediction -> measurement -> gap

| Stage | Record |
|---|---|
| Prediction | At least 95%, 95%, 90%, 85%, and 70% for 8-, 6-, 4-, 3-, and 2-bit QAT; at least +10 pp QAT2 vs PTQ2. Analyst forecast, not submitted by the team. |
| Measurement | 95.8%, 95.0%, 94.2%, 95.8%, and 89.2%; QAT2 improved by 31.7 pp. |
| Gap | All accuracy floors and the QAT2 improvement forecast were met; 6-bit tied PTQ rather than improving it. |

The classwise plot explains the aggregate gain: the largest recovery is on circle and tilt, where PTQ2 had only 5/20 and 9/20 correct, respectively. Training with fake quantization adapts the float weights before final quantization. QAT2 remains 7 correct windows below the float baseline and differs from float on 14/120 predictions, so this is a strong recovery on the fixed split, not equivalence. PTQ and QAT comparisons reuse the held-out set already used for Targets 2–4; independent evaluation remains unmeasured. The selected QAT2 model was later measured under Target 6: the board C path matched the NumPy reference 120/120 and reached 107/120, while ANSI/SIMD reached 108/120. This board replay still uses the same synthetic split.

### Q4 and Q5

PTQ broke most at 2 bits because the symmetric quantizer has `qmax = 1`, so weights can use only `-1`, `0`, and `1` after scaling. This coarse grid discards much of the learned magnitude information; PTQ2 fell to 69/120, with especially weak circle, shake, and tilt counts.

QAT recovers by updating the model while the forward pass already contains weight and activation rounding. In `x + (q - x).detach()`, the forward value is `q`; in backpropagation the detached correction contributes no gradient, leaving an identity gradient through `x`. This is an optimization surrogate, not the quantizer's mathematical derivative. QAT2 rose to 107/120 on this split.

## 7. What we learnt

QAT improved the lowest-bit model substantially on this split. The straight-through estimator uses quantized values in the forward pass while approximating the derivative of rounding and clipping as one; that surrogate enables gradient descent but is not the true derivative of quantization. QAT does not realize sub-byte storage in the current int8-container archive.
