# Target 4 - How low can you go?

Module 3/4: The Doorbell That Reads Your Hand

**Plot analyses:** [Measurer report](measurer.md) · [Skeptic report](skeptic.md)

## 1. Aim

Measure post-training quantisation (PTQ) at 8, 6, 4, 3, and 2 weight bits on the same 120-window held-out set, after recording an accuracy forecast.

## 2. Background

The float model is quantised after training with the Target 3 per-tensor symmetric weight scales, 300-window training-only activation calibration, and int32 biases/accumulations. Hidden-layer requantisation uses float32 scaling, matching the firmware's plain C kernel. Reducing the nominal weight precision does not necessarily reduce storage unless the values are bit-packed; the exporter and firmware store each weight in an int8 container.

## 3. Prediction

Pre-run analyst forecast, recorded before measurement and not submitted by the team: held-out PTQ accuracy will be at least 95% at 8 bits, 90% at 6 bits, 80% at 4 bits, 60% at 3 bits, and 30% at 2 bits. Accuracy is expected to generally decrease as weight precision falls, though neighboring settings may tie on this 120-window split.

## 4. Method

Loaded the saved Team 24 float model and reused the deterministic split and fixed training-only activation calibration from Target 3. Ran the notebook's same quantisation and int32-accumulation functions for all five bit widths. Measured accuracy and float top-1 agreement on all 120 held-out windows. Wrote one int8-container NPZ archive per bit width, confusion matrices and measurements under `artifacts/target_4/`, per-layer quantisation data under `artifacts/target_3/`, and seven reproducible PNG plots with plot data and manifests. Environment: CPython 3.11.18 and NumPy 2.2.6. Each archive was accepted by `src/export_model.py` using a temporary output header; no firmware file was overwritten. The proposed Target 4 rotation assigns Builder to R John Niranjan, Measurer to Ram Charan Ravulapalli, Skeptic to Shlok Chaudhary, and Scribe to Rafi Sojan S; team confirmation remains pending.

### Target 4 role actions

| Role | Work carried out |
|---|---|
| Builder | Ran the shared PTQ implementation at 8, 6, 4, 3, and 2 bits, saved each exportable archive, and built the reproducible plot/data generator in `tests/test_plot.py`. |
| Measurer | Recorded correct counts, accuracy, float answer agreement, per-class counts, model storage, and checked that plots reproduce the saved result evidence. |
| Skeptic | Checked identical model/calibration/split conditions, verified confusion counts, and reviewed non-monotonic results, uncertainty, and actual versus theoretical storage. |
| Scribe | Recorded the pre-run forecast, explained all seven comparisons below, embedded the plots, and linked data, manifests, role reports, and audit evidence. |

## 5. Observations

| Weight bits | Held-out correct | Accuracy | Same answer as float | Packed weight bytes (theoretical) | NPZ archive bytes |
|---:|---:|---:|---:|---:|---:|
| 8 | 113/120 | 94.2% | 119/120 | 40,640 | 45,296 |
| 6 | 114/120 | 95.0% | 120/120 | 30,480 | 45,296 |
| 4 | 110/120 | 91.7% | 114/120 | 20,320 | 45,296 |
| 3 | 112/120 | 93.3% | 111/120 | 15,240 | 45,296 |
| 2 | 69/120 | 57.5% | 66/120 | 10,160 | 45,296 |

The 2-bit symmetric representation used only `[-1, 0, 1]`. Its largest class-wise loss was circle (5/20 correct); shake and tilt each scored 9/20. The 3-bit model outscored the 4-bit model on this split, and 6-bit slightly outscored 8-bit.

### Plots and interpretation

![Notebook PTQ held-out accuracy by nominal weight width.](../../artifacts/target_4/ptq_accuracy.svg)

The notebook line chart shows accuracy across the same 120 held-out windows. The curve is non-monotonic: 6-bit scored 95.0%, above 8-bit at 94.2%, while 2-bit fell to 57.5%. These point estimates do not establish a stable ranking or an actual storage reduction.

Accuracy and float-prediction agreement move differently at some widths: 6-bit matches every float answer, while 2-bit agreement drops to 55%. The Wilson intervals are pooled descriptive intervals; overlap at 8, 6, 4, and 3 bits means those point estimates do not demonstrate a stable ranking.

![Held-out accuracy with pooled Wilson intervals and agreement with float predictions across weight widths.](../../artifacts/target_4/plots/accuracy_and_float_agreement.png)

Per-class accuracy exposes class-specific losses hidden by the aggregate score. Circle is especially weak at 2 bits (5/20); each class has only 20 examples, so each error changes its class score by five percentage points.

![Per-gesture held-out accuracy by PTQ weight width.](../../artifacts/target_4/plots/per_class_accuracy.png)

The confusion matrices show which gestures each width confuses. At 2 bits, the weakness is spread across several classes, while the higher-bit matrices remain closer to the float baseline.

![Rows are true classes and columns are predicted classes for all five bit widths.](../../artifacts/target_4/plots/confusion_matrices_by_bits.png)

Reducing bits increases the dequantized weight error in each layer and changes the fraction of weights rounded to zero. These are weight-distribution measurements; they do not by themselves predict classification accuracy.

![Mean and maximum weight reconstruction error, plus the percent of weights quantized to zero by layer and width.](../../artifacts/target_4/plots/weight_error_and_sparsity.png)

The archive and int8 weight-array sizes stay constant because this implementation stores every quantized weight in an int8 slot. The lower dashed values are theoretical packed-weight-only counts, excluding biases, scales, and metadata; they are not realized savings.

![Measured archive/array storage compared with theoretical packed weight-only sizes.](../../artifacts/target_4/plots/storage_by_weight_bits.png)

Against actual archive size, accuracy is plotted at the same x coordinate for every width, so no size/accuracy tradeoff is realized in the current format. Against theoretical packed size, the points illustrate a possible tradeoff only if packing and decoding are implemented.

![Accuracy versus measured archive bytes and theoretical packed weight-only bytes.](../../artifacts/target_4/plots/accuracy_vs_storage.png)

Agreement with the float model is not equivalent to task accuracy: two models can change different answers while obtaining similar agreement. The 6-bit point matches all float decisions, but the best point estimate on this shared split is not an independent model-selection result.

![Task accuracy against top-1 prediction agreement with the float model.](../../artifacts/target_4/plots/accuracy_vs_float_agreement.png)

### Supporting data

- [Full results CSV](../../artifacts/target_4/ptq_results.csv) and [measurement JSON](../../artifacts/target_4/ptq_results.json)
- [Per-bit confusion matrices](../../artifacts/target_4/)
- [Per-class accuracy](../../artifacts/target_4/per_class_accuracy.csv), [weight errors](../../artifacts/target_4/weight_error_by_bits.csv), and [storage comparison](../../artifacts/target_4/storage_comparison.csv)
- [Plot manifest](../../artifacts/target_4/plot_manifest.json) and reproducible generator/check [tests/test_plot.py](../../tests/test_plot.py)
- Exportable model archives: [ptq8](../../artifacts/models/model_ptq8.npz), [ptq6](../../artifacts/models/model_ptq6.npz), [ptq4](../../artifacts/models/model_ptq4.npz), [ptq3](../../artifacts/models/model_ptq3.npz), [ptq2](../../artifacts/models/model_ptq2.npz)
- [Target 3 per-layer scales and errors](../../artifacts/target_3/layer_quantization_metrics.csv)

The actual int8 weight arrays occupy 40,640 bytes at every setting; the three int32 bias arrays occupy another 408 bytes. The theoretical packed-weight column counts only weight bits and excludes biases, scales, and archive metadata. These archives and the current firmware do not pack sub-byte weights, so their file sizes remain 45,296 bytes.

## 6. Analysis

### Prediction -> measurement -> gap

| Weight bits | Forecast floor | Measured accuracy | Gap |
|---:|---:|---:|---|
| 8 | 95% | 94.2% | Missed by 0.8 percentage points. |
| 6 | 90% | 95.0% | Exceeded by 5.0 points. |
| 4 | 80% | 91.7% | Exceeded by 11.7 points. |
| 3 | 60% | 93.3% | Exceeded by 33.3 points. |
| 2 | 30% | 57.5% | Exceeded by 27.5 points. |

The overall direction is a loss at the lowest precision, but the measurements are not monotonic: 6 bits scored above 8 bits, and 3 bits above 4 bits. Quantisation noise can alter decision boundaries in either direction on a small fixed split. The 2-bit model has a clear accuracy drop, especially for circle, shake, and tilt.

The results do not demonstrate a memory reduction at low bit widths. The current representation keeps every weight in an int8 slot and every bias in int32; the theoretical packed counts are estimates for a different storage format. Board timing, board accuracy, and actual packed-weight decoding were not measured.

## 7. What we learnt

On this fixed Team 24 split, 6-bit had the highest observed score and retained all 120 float top-1 answers. The descriptive 95% Wilson intervals overlap for 8-, 6-, 4-, and 3-bit results, so the split does not establish that 6-bit is reliably superior. The 4- and 3-bit results remained above 90%, while 2-bit fell to 57.5%. These scores do not establish generalization. Lower nominal precision saves no space in the present NPZ or firmware representation; a packed format and corresponding runtime would be needed to realize the theoretical byte counts.

## 8. LLM log

No Target 4-specific entry was added to the project LLM log, following the project's logging instruction.
