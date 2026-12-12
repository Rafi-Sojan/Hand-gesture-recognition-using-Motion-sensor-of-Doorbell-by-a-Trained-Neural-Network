# Target 2 - The float model

Module 3/4: The Doorbell That Reads Your Hand

**Plot analyses:** [Measurer report](measurer.md) · [Skeptic report](skeptic.md)

## 1. Aim

Train the provided 600 -> 64 -> 32 -> 6 MLP and record a held-out accuracy baseline for later quantisation and board comparisons.

## 2. Background

Team 24's deterministic synthetic split contains 600 training windows (100 per gesture) and 120 held-out windows (20 per gesture). Each window has 100 samples and six int16 channels. The model has two ReLU hidden layers and six output classes; its 40,742 parameters are stored as float32.

## 3. Prediction

Pre-run forecast: at least 95.0% held-out accuracy (at least 114 of 120 windows correct). The forecast expected the generator's distinct gesture patterns to be learnable from 100 training windows per class. It was recorded before training and was not submitted by the team.

## 4. Method

Executed the provided notebook's training cell with Team 24. Per-channel mean and standard deviation were calculated from the training split only and used to normalize both splits. The 600 -> 64 -> 32 -> 6 network used ReLU, 0.3 dropout after the first hidden layer, Adam at 0.001, batch size 32, and 60 epochs. The notebook seeds model initialization and training with 24 and sets PyTorch to two CPU threads. Runtime: Python 3.12.10, NumPy 2.5.5, PyTorch 2.15.0+cpu.

Saved the baseline archive at [model_float.npz](../../artifacts/models/model_float.npz). Its schema matches the notebook's float-model export arrays and the downstream exporter. Metrics and the confusion matrix are stored under `artifacts/target_2/`.

### Target 2 role actions

| Role | Work carried out |
|---|---|
| Builder | Ran the supplied float-model training cell for Team 24, saved the baseline archive, and generated comparison figures from saved measurements. |
| Measurer | Recorded held-out accuracy, class-wise results, parameter count/size, runtime, settings, artifact hashes, and layer parameter breakdown. |
| Skeptic | Checked training-only normalization, balanced held-out split, confusion counts, parameter concentration, and single-split limitations. |
| Scribe | Recorded the method, plot interpretations, evidence links, and audit trail. |

## 5. Observations

| Measure | Result |
|---|---:|
| Held-out accuracy | 114/120 = 95.0% |
| Idle | 20/20 correct |
| Wave | 19/20 correct |
| Circle | 20/20 correct |
| Shake | 18/20 correct |
| Knock | 17/20 correct |
| Tilt | 20/20 correct |
| Parameters | 40,742 |
| Float32 parameter storage | 162,968 bytes |
| `model_float.npz` archive | 165,446 bytes |
| Training-cell runtime | 2.655 s on this CPU environment |

The six held-out errors were one wave predicted as shake, two shakes predicted as circle, and three knocks predicted as idle.

![Held-out confusion matrix and per-class recall for the float model.](../../artifacts/target_2/plots/confusion_and_class_recall.png)

Rows in the confusion matrix are true classes and columns are predictions. Recall is 100% for idle, circle, and tilt; 95% for wave; 90% for shake; and 85% for knock. The errors cluster in knock-to-idle, shake-to-circle, and wave-to-shake, consistent with the six error counts above. Because there are only 20 held-out windows per class, each example changes class recall by five percentage points.

![Parameter count by dense layer, including weights and biases.](../../artifacts/target_2/plots/parameter_breakdown.png)

The first layer holds 38,464 of 40,742 parameters (94.4%); the second holds 2,080 (5.1%), and the output layer holds 198 (0.5%). This relationship means most parameter storage and multiply-accumulate work sits in the input-to-hidden layer. The bar chart counts parameters; it does not include runtime buffers or firmware overhead.

### Supporting data

- Baseline model: [model_float.npz](../../artifacts/models/model_float.npz)
- Measurements and settings: [float_baseline_metrics.json](../../artifacts/target_2/float_baseline_metrics.json)
- Confusion matrix (rows=true, columns=predicted): [confusion_matrix.csv](../../artifacts/target_2/confusion_matrix.csv)
- Layer parameter counts: [parameter_breakdown.csv](../../artifacts/target_2/parameter_breakdown.csv)
- Plot data and output index: [plot_manifest.json](../../artifacts/target_2/plot_manifest.json)

## 6. Analysis

### Prediction -> measurement -> gap

| Stage | Record |
|---|---|
| Prediction | At least 95.0% (at least 114/120 correct), forecast before training. |
| Measurement | 114/120 correct = 95.0% on the fixed held-out split. |
| Gap | The forecast threshold was met exactly, with zero percentage-point margin; six cases were misclassified. |

The error pattern is concentrated in knock-to-idle, shake-to-circle, and wave-to-shake confusions. The parameter comparison shows a strong relationship between network width and resource share: the 600-to-64 layer dominates stored parameters, while later layers are much smaller. The held-out set uses the same Team 24 generator style as training, and the pre-run 95% forecast was not a team-registered prediction, so the exact match is not independent prediction evidence. See the [Skeptic analysis](skeptic.md) for uncertainty and unresolved deployment checks.

## 7. What we learnt

The float model provides a reproducible Team 24 synthetic-data baseline and a saved parameter archive for later quantisation and deployment targets. Its 95.0% score is specific to one fixed 120-window split; later targets should compare against this saved model and preserve the same held-out examples.


