# Team 24 Final Project Report

## The Doorbell That Reads Your Hand

**Project:** Six-gesture IMU recognition on ESP32-S3  
**Team:** 24  
**Report date:** 13 December 2026  
**Evaluation set:** 120 deterministic synthetic held-out windows

### Executive summary

This report combines the nine target reports, their Measurer and Skeptic analyses, the notebook outputs, all reported plots, answers to Q1-Q13, and plain-language explanations of the four notebook TODO blocks. The model is a 600 -> 64 -> 32 -> 6 MLP trained on two-second windows of six accelerometer and gyroscope channels.

The strongest measured deployment candidate is **QAT8 in SRAM with the ESP-NN SIMD kernel**: 115/120 correct (95.8%), 753.38 microseconds warm inference, 41,048 firmware model bytes, and 120/120 agreement with the C reference. This is the best result on the supplied fixed synthetic split; it is not evidence of performance on unseen physical gestures.

| Recommended model | Memory placement | Kernel | Board accuracy | Warm latency | Firmware model bytes |
|---|---|---|---:|---:|---:|
| QAT8 | SRAM | SIMD | 115/120 (95.8%) | 753.38 us | 41,048 |

### Notebook execution record

The project notebook was executed on 13 December 2026 with Team 24. All 17 code cells completed and 21 output records were saved into `notebook/doorbell_gesture.ipynb`. Runtime: CPython 3.13.5, NumPy 2.1.2, and PyTorch 2.15.0+cpu. The notebook recreated the PTQ and QAT metrics in the target reports. A post-run verification compared the regenerated predictions from all eleven model archives with their saved board C-reference predictions: every model matched on 120/120 windows.

The first execution exposed a real notebook bug. A PTQ SVG plotting loop used the module-level name `y` for a chart coordinate, replacing the class-label vector `y`. QAT then tried to index a scalar label tensor and stopped with an `IndexError`. The chart coordinate is now named `plot_y`; the complete notebook rerun succeeded. No board result JSON was overwritten by the notebook.

### Four required notebook plots

The following four notebook figures are included here and again in their target analyses. The remaining generated comparison plots appear with their full interpretations in the target reports.

![One synthetic acceleration and gyroscope window for each gesture.](../artifacts/target_1/gestures.png)

The six traces show the class examples used to introduce the signal: idle stays near a gravity baseline; wave and circle have repeated, coordinated motion; shake oscillates rapidly; knock has short impact-like events; tilt changes the gravity direction as the sensor rotates. These are generated samples, not physical-sensor recordings.

![Notebook comparison of PTQ and QAT accuracy by nominal weight width.](../artifacts/target_5/ptq_vs_qat.png)

PTQ loses most accuracy at two bits (69/120); QAT2 recovers to 107/120. Each archive still stores weights in int8 slots, so nominal width does not reduce the current archive size.

![Notebook task 7 warm and cold C-kernel latency by placement for the four original board models.](../artifacts/target_7/placement.png)

This notebook panel compares flash, SRAM, and PSRAM for the original four board models. The later Target 7 report adds warm/cold, capacity, and all-eleven-model comparisons. In these measurements, SRAM is fastest; the observed latency does depend on placement.

![Notebook task 9 accuracy against packed-size estimate and fastest board latency for the original four board models.](../artifacts/target_9/verdict.png)

This original notebook view compares the first four board candidates. The final Target 9 deployment plot and table extend the comparison to all eleven models and use actual stored archive and firmware sizes.

<!-- PAGEBREAK -->
# Answers to Notebook Questions Q1-Q13

## Q1. Gesture traces

**Answer.** Idle is mostly a steady gravity baseline with small tremor; wave has periodic side-to-side acceleration and angular-rate changes; circle coordinates movement across multiple axes; shake produces sustained rapid oscillations; knock has a few separated, sharp spikes with short rebounds; tilt produces a smooth change in the gravity vector with a rotation-rate pulse. Knock is distinguished from shake by brief impacts rather than continuous oscillation. Tilt changes the gravity projection as the sensor rotates. A stationary accelerometer still measures gravity, along with sensor bias, noise, and small tremor, so idle acceleration is not zero.

## Q2. Scale and zero point

**Answer.** An affine quantizer represents a real value approximately as `real = scale * (integer - zero_point)`. The scale sets the real-valued step size; the zero point says which integer code represents real zero. For symmetric weights centered around zero, `zero_point = 0` is natural and keeps the integer range balanced around zero. ReLU activations are nonnegative and asymmetric, so an affine encoding with an offset can use more of an integer range when its configured endpoints do not center on zero. The notebook uses a simpler signed activation range of 0..127 and zero point 0; changing that would also require the firmware requantization and ReLU thresholds to use the offset consistently.

## Q3. Why is the bias int32?

**Answer.** Each dot product accumulates many int8-by-int8 products. The bias must be converted into the accumulator's units: `bias_scale = input_scale * weight_scale` and `bias_q = round(bias / bias_scale)`. Adding this quantized bias to the accumulator keeps the entire layer calculation integer-valued. Int32 provides enough range for the sum and avoids the overflow that would occur if the dot product and bias were accumulated in int8.

## Q4. Where did PTQ break?

**Answer.** PTQ broke most at two weight bits. With `qmax = 2^(bits-1)-1`, two-bit symmetric quantization has `qmax = 1`, so the quantized weights use only -1, 0, or +1 before scaling. That coarse grid discards useful magnitude detail. PTQ2 reached 69/120 (57.5%), especially struggling on circle, shake, and tilt.

## Q5. Why does QAT recover accuracy, and what does the STE expression do?

**Answer.** QAT applies fake quantization during training, so gradient updates can adapt the weights to the rounding and clipping they will face at inference. In `x + (q - x).detach()`, the forward value equals `q`, the quantized value. During backpropagation the detached correction contributes no gradient, so the derivative is treated as the identity through `x`. This straight-through estimator is a useful optimization approximation, not the true derivative of rounding. QAT2 improved from 69/120 to 107/120 on the same split, a 31.7 percentage-point gain.

## Q6. Does the board C kernel match `int_forward`?

**Answer.** Yes. The original float, PTQ8, PTQ2, and QAT2 C-kernel runs matched the corresponding host reference on 120/120 windows. The later notebook rerun also regenerated model predictions that match all eleven saved board C-reference vectors on 120/120 windows apiece. This is possible because both implementations use the same quantized weights, scales, int32 accumulation, clipping, and rounding. Floating-point implementations can differ at the last bit because of instruction ordering and platform-specific rounding; this C reference deliberately mirrors the board's defined arithmetic.

## Q7. Warm/cold timing, cache, and weight size

**Answer.** The ESP32-S3 datasheet lists 32 KB or 64 KB data-cache configurations, while the ESP-IDF build configuration exposes cache-size choices. The board `INFO` response did not report the active data-cache setting, so this project cannot claim which size was active. The measured int8 firmware model is 41,048 bytes and the float model is 162,968 bytes: the int8 model is larger than 32 KB, and the float model exceeds either cache size. Repeated accesses can benefit from cache, while a cold run starts with more external-memory fetches. However, the question's premise that warm time hardly depends on placement was not supported by our numbers: for the original int8 C runs, warm averages were about 3,882 us in flash, 3,261 us in SRAM, and 3,702 us in PSRAM. Within a placement, cold-minus-warm changes were much smaller. The active cache configuration and exact cache state were not recorded, so cache effects should not be isolated as the only explanation.

## Q8. SRAM fit and a 2 MB model

**Answer.** All eleven measured models fit in flash, SRAM, and PSRAM. The largest reported free SRAM block was 270,324 bytes. The float firmware model used 162,968 bytes plus a 96-byte alignment allowance (about 60.3% of that block); each int8 model used 41,048 bytes plus alignment (about 15.2%). A 2 MB model would not fit in this SRAM block. It would need flash or external PSRAM; the board reported 8 MB PSRAM and a largest free block of 7,995,380 bytes. PSRAM provides capacity but was slower than SRAM in these measurements.

## Q9. SIMD speedup and ANSI

**Answer.** At SRAM placement for the original quantized board models, SIMD took about 753.4 us versus about 3,261 us for C, or roughly 4.33x faster. ANSI took about 2,239 us, roughly 1.46x faster than C. The portable ANSI kernel improves the plain loop through optimized implementation; SIMD adds the S3 vector instructions. These ratios compare kernels at the same model and placement.

## Q10. Why does ESP-NN disagree on some answers?

**Answer.** The C reference requantizes with float32 multipliers and half-up rounding, while ESP-NN uses a fixed-point integer multiplier and shift and rounds at intermediate steps. Small numerical differences can move near-boundary activations or class scores across a rounding or argmax boundary. Low-bit models have coarser weights and more quantization error, so more values can sit near such boundaries. A changed answer can become either correct or incorrect; parity and accuracy therefore need separate reporting.

## Q11. Why can't ESP-NN run the float model?

**Answer.** The ESP-NN kernels in this project accept int8 layers and activations. The float model has float32 weights and uses float arithmetic, so it runs on the plain C path. The runner skips ESP-NN for float rather than treating the missing kernel as a measurement failure.

## Q12. How could 2-bit weights be packed?

**Answer.** Four 2-bit codes fit in one byte. The 40,640 weights would then require about 10,160 bytes instead of 40,640 one-byte weight slots. The 102 int32 biases still require 408 bytes, in addition to scales, metadata, and alignment. Unpacking would need shifts, masks, and sign/code conversion before arithmetic, adding instructions and implementation complexity. A specialized packed kernel might avoid a full unpack buffer, but its speed and memory trade-off would need board measurements.

## Q13. Which version would you ship?

**Answer.** Based on the available measurements, ship QAT8 in SRAM with SIMD. It reached 115/120 (95.8%) on every board kernel, matched the host C reference on 120/120 windows, occupied 41,048 firmware model bytes, and had the lowest measured warm latency at 753.38 us. QAT3 tied its C accuracy but reached 95.0% on ANSI/SIMD and matched the C reference on 119/120. The recommendation is specific to this fixed synthetic split and board configuration.

**Cache references:** [Espressif ESP32-S3 Series Datasheet v2.2, Section 4.1.2.3](https://documentation.espressif.com/esp32_s3_datasheet_en.pdf#page=39); [ESP-IDF ESP32-S3 cache-size configuration](https://docs.espressif.com/projects/esp-idf/en/v5.3/esp32s3/api-reference/kconfig.html#config-esp32s3-data-cache-size).

<!-- PAGEBREAK -->
# The Four Notebook TODO Blocks - Plain-language walkthrough

The assignment has four TODO blocks. Together they define six helper functions: `quantise_tensor`, `calibrate`, `quantise`, `quantise_input`, `int_forward`, and `fake_quant`.

## TODO 1 - `quantise_tensor(W, bits)`

1. Convert the incoming weight matrix to float32 so scale calculations use a consistent dtype.
2. Reject bit widths outside 2 through 8; this keeps the quantizer inside the tested integer formats.
3. Reject an empty tensor or non-finite weights so `max` and division cannot silently produce invalid values.
4. Set `qmax` to `2^(bits-1)-1`; the symmetric range is `-qmax` through `+qmax`, deliberately excluding the asymmetric int8 code -128.
5. Find the largest absolute weight. This is the value that must map to the largest signed quantized magnitude.
6. Compute `scale = maxabs/qmax`. If all weights are zero, use scale 1 to avoid division by zero while preserving zero weights.
7. Divide each weight by the scale, add 0.5 and floor for the project's board-matched rounding rule, clip to the legal symmetric range, and cast to int8.
8. Return both the integer weights and their scale; the scale is needed to interpret the integer values later.

## TODO 2 - `calibrate(params, Xcal)` and `quantise(params, act_max, bits)`

### `calibrate`

1. Reject a model with no layers.
2. Convert calibration inputs to float32.
3. Require a non-empty, two-dimensional, finite batch. The rows are windows and columns are flattened features.
4. Create a list to hold one activation bound for each layer input.
5. For each layer, record the largest absolute value currently flowing into it. Replace a zero bound with 1 so a later scale remains valid.
6. Run the float affine layer `A @ W.T + b`, explicitly converting weights and bias to float32.
7. Apply ReLU after hidden layers only. The resulting activations become the next layer's calibration input.
8. Return the per-layer maxima. The notebook uses 300 training windows for this step, not held-out labels.

### `quantise`

1. Require one calibration maximum per layer and a supported weight width.
2. Start an empty layer list.
3. Pair each weight/bias layer with its input activation bound.
4. Convert the activation bound to float32 and reject non-finite or non-positive values.
5. Quantize the weights with `quantise_tensor`, getting integer weights and their scale.
6. Set the int8 activation input scale to `largest/127`.
7. Set the bias scale to `in_scale * w_scale`, the real-world value represented by one accumulator unit.
8. Divide the float bias by that scale and round with the same half-up rule.
9. Check the quantized bias is finite and within int32 limits. Raise an overflow error instead of wrapping a bad bias.
10. Store `Wq`, `w_scale`, `in_scale`, and int32 `bq` in a dictionary for that layer.
11. Return the ordered layer dictionaries; the inference function consumes them in order.

## TODO 3 - `quantise_input(A, in_scale)` and `int_forward(layers, Xq)`

### `quantise_input`

1. Divide real input features by the first layer's input scale.
2. Round using `floor(value + 0.5)` to match the board's half-up convention.
3. Clip to -127 through +127 so zero stays symmetric and the value fits the chosen signed activation range.
4. Cast to int8 for the first layer.

### `int_forward`

1. Convert the supplied input batch to an array; reject a non-2-D batch or an empty layer list.
2. Require integer inputs within -127..127, then view/cast them as int8.
3. For each layer, fetch quantized weights and bias.
4. Require int8 weights and int32 biases, then check the input width and bias shape match that layer.
5. Cast both activation and weights to int32 before matrix multiplication. This prevents int8 products from overflowing before the sum.
6. Add int32 bias to the int32 dot product.
7. For a hidden layer, compute the multiplier `in_scale * w_scale / next_in_scale` in float32.
8. Requantize the accumulator using half-up rounding, apply ReLU by clipping to 0..127, and cast to int8 for the next layer.
9. For the output layer, convert accumulator units back to float scores with `in_scale * w_scale` and return them for argmax/accuracy.
10. Raise a runtime error if the layer list never reaches an output layer.

## TODO 4 - `fake_quant(x, maxabs, bits)`

1. Reject bit widths outside 2..8.
2. Require a floating-point tensor; fake quantization simulates deployment rounding while keeping values trainable.
3. Convert `maxabs` to a scalar tensor with the same dtype and device as `x`, then detach it so training does not differentiate through calibration.
4. Require one finite, non-negative bound.
5. Compute the symmetric integer bound `qmax`.
6. Set the quantization step `scale = bound/qmax`; if the bound is zero, use scale 1 to avoid division by zero.
7. Round, clip, and rescale `x` to form the quantized forward value `q`.
8. Return `x + (q-x).detach()`: the forward pass evaluates to `q`, while the backward pass follows the identity gradient through `x`.

<!-- PAGEBREAK -->
# What broke and how it was fixed

### Notebook QAT execution

The first end-to-end notebook run failed at the first QAT training batch. The PTQ SVG plotting loop assigned a chart coordinate to global `y`, replacing the vector of training labels. Training then tried to index a scalar tensor. Renaming the local plot variable to `plot_y` preserved the labels; the full rerun completed all 17 code cells and saved the outputs. The regenerated eleven models each matched the saved board C-reference answers on all 120 windows.

### USB CDC board transfer

During Target 6, the first full-size USB CDC write was truncated by the receive path. The team isolated transfer size as the cause and changed `src/board_link.py` to send paced 64-byte writes with a 5 ms interval. The four 120-window board runs then completed without stream or placement errors.

### Two-bit PTQ accuracy

PTQ2 fell to 69/120 (57.5%) because two-bit symmetric weights use only -1, 0, and +1 before scaling. QAT used fake quantization during training and recovered to 107/120 (89.2%) on the same split. The archive still stores int8 slots; QAT improved accuracy but did not implement sub-byte storage.

<!-- PAGEBREAK -->
# All Target Reports and Plot Analyses


<!-- PAGEBREAK -->
# Target 1 - The sensor

Module 3/4: The Doorbell That Reads Your Hand

**Plot analyses:** [Measurer report](target_1/measurer.md) · [Skeptic report](target_1/skeptic.md)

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

![Six-panel view of one synthetic sensor window per gesture.](../artifacts/target_1/gestures.png)

![Class median acceleration and gyro motion profiles with interquartile bands.](../artifacts/target_1/plots/class_motion_profiles.png)

The class profiles compare median dynamic acceleration and gyro magnitude across the full two-second window; shaded bands show the middle half of generated windows. Shake has the strongest recurring motion, while idle stays near baseline. The bands also show within-class variation, so the selected traces above are not representative guarantees.

![Per-class activity across the six accelerometer and gyroscope channels.](../artifacts/target_1/plots/class_channel_activity.png)

This comparison shows that gestures distribute activity differently across axes. Shake is high across several channels; tilt has pronounced rotational activity; knock concentrates energy into shorter, sharper events. These are descriptive patterns in the generator and do not establish a physical sensor signature.

![Distributions of dynamic acceleration and gyro RMS features by gesture.](../artifacts/target_1/plots/window_feature_distributions.png)

The window-level distributions separate idle from the more active gestures, while active classes overlap. Circle and knock can have similar acceleration RMS despite different time profiles, illustrating why a single aggregate feature cannot identify a gesture reliably.

![Within-window six-channel correlations, shown separately by gesture.](../artifacts/target_1/plots/channel_correlation_by_gesture.png)

The correlation panels compare channel relationships by class. Correlation describes co-movement in these generated windows, not causation, and a relationship in this synthetic training split need not hold for a mounted IMU.


- **Idle:** mostly steady gravity baseline with small tremor and variation.
- **Wave:** periodic side-to-side acceleration and angular-rate changes.
- **Circle:** coordinated multi-axis acceleration and gyro movement.
- **Shake:** sustained rapid oscillations.
- **Knock:** a few separated, sharp impact spikes with short rebounds.
- **Tilt:** a smooth change in gravity direction across axes, with a rotation-rate pulse.

### Supporting data

The selected trace chart is [gestures.png](../artifacts/target_1/gestures.png); comparison figures are in [artifacts/target_1/plots](../artifacts/target_1/plots). The 600-window feature table is [window_features.csv](../artifacts/target_1/window_features.csv), and plot inputs/outputs are indexed in [plot_manifest.json](../artifacts/target_1/plot_manifest.json). The selected raw windows were generated from the notebook and were not saved as separate files in `data/`.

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



<!-- PAGEBREAK -->
## Target 1 - Measurer report

Module 3/4: The Doorbell That Reads Your Hand  
Role: Measurer — R John Niranjan

### 1. Aim

Describe one window per gesture and measure class-level differences across the synthetic training windows.

### 2. Method and measurement basis

Set TEAM=24 and generated the deterministic (600, 100, 6) int16 training set. The original trace figure selects one shuffled training example per class. Additional comparison plots summarize class profiles, per-axis activity, dynamic acceleration/gyro RMS distributions, and within-window channel correlations across all 600 training windows. Accelerometer and gyroscope counts use 8192 counts/g and 65.5 counts/(degree/s); feature rows are in [window_features.csv](../artifacts/target_1/window_features.csv).

### 3. Plot-by-plot observations and interpretation

[View `gestures.png`](../artifacts/target_1/gestures.png)

#### 3.1 Idle

The trace stays near a gravity baseline with small tremor and variation.

#### 3.2 Wave

The trace shows periodic side-to-side acceleration and angular-rate changes.

#### 3.3 Circle

The trace shows coordinated movement across acceleration and gyroscope axes.

#### 3.4 Shake

The trace has sustained rapid oscillations.

#### 3.5 Knock

The trace has a few separated, sharp impact spikes with short rebounds.

#### 3.6 Tilt

The trace shows a smooth gravity-direction change with a rotation-rate pulse.

#### 3.7 Cross-window class comparisons

The median motion profiles and channel activity show the strongest typical motion for shake and the lowest for idle. Window-level RMS distributions show broad separation of idle from active gestures but overlap among circle, knock, and tilt. The per-gesture correlation panels compare co-movement among six channels; they are descriptive relationships, not causal or physical-sensor claims. All four figures are embedded in the [Target 1 report](target_1/target_1.md).

### 4. Prediction → measurement → gap

| Stage | Record |
|---|---|
| Prediction | No advance prediction was recorded. |
| Measurement | Six selected traces plus four class comparison plots generated; features computed from 600 windows, data shape `(600, 100, 6)`, dtype int16. |
| Gap | Qualitative observations available; no preregistered numerical gap can be calculated. |

### 5. Measurer's finding

The selected windows show recognizable patterns; the cross-window summaries show class-level tendencies and overlap. These remain descriptive synthetic-data measurements, not classifier-accuracy results.

### 6. Measurement limitations

Synthetic deterministic data only; no physical IMU or independent generator seed. The trace plot uses one selected example per gesture, while summary plots use 100 windows per class; overlapping distributions and channel correlations do not establish separability or causation.

<!-- PAGEBREAK -->
## Target 1 - Skeptic report

Module 3/4: The Doorbell That Reads Your Hand  
Role: Skeptic — Ram Charan Ravulapalli

### 1. Aim

Review whether the target's evidence supports its claims and identify missing checks.

### 2. Scope of the evidence

The trace figure contains one deterministic synthetic training example per class. Four new summary plots use all 600 training windows (100 per class), supporting descriptive comparisons of generated class tendencies, not generalization or real-world recognition.

### 3. Plot-by-plot skeptical review

#### 3.1 Idle baseline

A nonzero acceleration baseline is expected because gravity projects onto the sensor axes; bias, noise, and tremor add small changes.

#### 3.2 Periodic gestures

Wave and circle show coordinated changes across axes. Shake has sustained rapid oscillation. These are visual patterns in the chosen examples, not class-wide statistics.

#### 3.3 Knock and tilt

Knock shows a few discrete impact transients, unlike the continuous shake pattern. Tilt changes the gravity direction across axes during rotation.

#### 3.4 Cross-window summary limits

The RMS and channel-profile distributions still overlap among active gestures; a difference in group medians does not prove reliable separability. Correlation panels show co-movement within the simulated windows and do not imply one channel causes another. All rows come from the same Team 24 generator and style.

#### 3.5 Selection limits

The plot selects one example per class from a shuffled training list. It cannot quantify within-class variability or model performance.

### 4. Prediction → measurement → gap

| Claim | Evidence | Gap / limitation |
|---|---|---|
| Knock differs from shake | Discrete spikes vs sustained oscillation in the selected traces; distribution/profile plots add class-level context. | Synthetic generator only; active-class feature distributions overlap. |
| Shake shows more activity | Highest typical motion in the generated profile and channel-activity plots. | This is a generator-specific pattern, not a real-world measured threshold. |
| Tilt changes gravity direction | Smooth axis shift in the selected trace. | No physical sensor trial. |

### 5. Skeptic's finding

The descriptions match the displayed examples, and the added statistics broaden the comparison to 100 windows per class. The evidence remains synthetic and exploratory; it is too narrow for deployment or real-world recognition claims.

### 6. Unresolved checks

- Record predictions before inspecting future plots or measurements.
- Compare independent generator seeds or other team styles to quantify synthetic variation.
- Repeat with physical IMU data before making real-world claims.

<!-- PAGEBREAK -->
# Target 2 - The float model

Module 3/4: The Doorbell That Reads Your Hand

**Plot analyses:** [Measurer report](target_2/measurer.md) · [Skeptic report](target_2/skeptic.md)

## 1. Aim

Train the provided 600 -> 64 -> 32 -> 6 MLP and record a held-out accuracy baseline for later quantisation and board comparisons.

## 2. Background

Team 24's deterministic synthetic split contains 600 training windows (100 per gesture) and 120 held-out windows (20 per gesture). Each window has 100 samples and six int16 channels. The model has two ReLU hidden layers and six output classes; its 40,742 parameters are stored as float32.

## 3. Prediction

Pre-run forecast: at least 95.0% held-out accuracy (at least 114 of 120 windows correct). The forecast expected the generator's distinct gesture patterns to be learnable from 100 training windows per class. It was recorded before training and was not submitted by the team.

## 4. Method

Executed the provided notebook's training cell with Team 24. Per-channel mean and standard deviation were calculated from the training split only and used to normalize both splits. The 600 -> 64 -> 32 -> 6 network used ReLU, 0.3 dropout after the first hidden layer, Adam at 0.001, batch size 32, and 60 epochs. The notebook seeds model initialization and training with 24 and sets PyTorch to two CPU threads. Runtime: Python 3.12.10, NumPy 2.5.5, PyTorch 2.15.0+cpu.

Saved the baseline archive at [model_float.npz](../artifacts/models/model_float.npz). Its schema matches the notebook's float-model export arrays and the downstream exporter. Metrics and the confusion matrix are stored under `artifacts/target_2/`.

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

![Held-out confusion matrix and per-class recall for the float model.](../artifacts/target_2/plots/confusion_and_class_recall.png)

Rows in the confusion matrix are true classes and columns are predictions. Recall is 100% for idle, circle, and tilt; 95% for wave; 90% for shake; and 85% for knock. The errors cluster in knock-to-idle, shake-to-circle, and wave-to-shake, consistent with the six error counts above. Because there are only 20 held-out windows per class, each example changes class recall by five percentage points.

![Parameter count by dense layer, including weights and biases.](../artifacts/target_2/plots/parameter_breakdown.png)

The first layer holds 38,464 of 40,742 parameters (94.4%); the second holds 2,080 (5.1%), and the output layer holds 198 (0.5%). This relationship means most parameter storage and multiply-accumulate work sits in the input-to-hidden layer. The bar chart counts parameters; it does not include runtime buffers or firmware overhead.

### Supporting data

- Baseline model: [model_float.npz](../artifacts/models/model_float.npz)
- Measurements and settings: [float_baseline_metrics.json](../artifacts/target_2/float_baseline_metrics.json)
- Confusion matrix (rows=true, columns=predicted): [confusion_matrix.csv](../artifacts/target_2/confusion_matrix.csv)
- Layer parameter counts: [parameter_breakdown.csv](../artifacts/target_2/parameter_breakdown.csv)
- Plot data and output index: [plot_manifest.json](../artifacts/target_2/plot_manifest.json)

## 6. Analysis

### Prediction -> measurement -> gap

| Stage | Record |
|---|---|
| Prediction | At least 95.0% (at least 114/120 correct), forecast before training. |
| Measurement | 114/120 correct = 95.0% on the fixed held-out split. |
| Gap | The forecast threshold was met exactly, with zero percentage-point margin; six cases were misclassified. |

The error pattern is concentrated in knock-to-idle, shake-to-circle, and wave-to-shake confusions. The parameter comparison shows a strong relationship between network width and resource share: the 600-to-64 layer dominates stored parameters, while later layers are much smaller. The held-out set uses the same Team 24 generator style as training, and the pre-run 95% forecast was not a team-registered prediction, so the exact match is not independent prediction evidence. See the [Skeptic analysis](target_2/skeptic.md) for uncertainty and unresolved deployment checks.

## 7. What we learnt

The float model provides a reproducible Team 24 synthetic-data baseline and a saved parameter archive for later quantisation and deployment targets. Its 95.0% score is specific to one fixed 120-window split; later targets should compare against this saved model and preserve the same held-out examples.



<!-- PAGEBREAK -->
## Target 2 - Measurer report

Module 3/4: The Doorbell That Reads Your Hand  
Role: Measurer — R John Niranjan

### 1. Aim

Measure the float baseline's held-out accuracy, parameter count, and storage size.

### 2. Method and measurement basis

Used the provided notebook training cell on the Team 24 synthetic split: 600 training windows and 120 held-out windows, 20 per class. Normalization statistics were fitted on training windows only. The MLP used 60 epochs, Adam at 0.001, batch size 32, dropout 0.3, initialization/training seed 24, and two CPU threads. The fixed held-out labels were compared with the float model's argmax predictions.

### 3. Plot-by-plot observations and interpretation

The confusion/recall and parameter-breakdown figures are generated from the saved matrix and architecture; full settings and metrics are in [`float_baseline_metrics.json`](../artifacts/target_2/float_baseline_metrics.json), with layer counts in [`parameter_breakdown.csv`](../artifacts/target_2/parameter_breakdown.csv). Both figures are embedded in the [Target 2 report](target_2/target_2.md).

#### 3.1 Held-out accuracy

The model classified 114 of 120 held-out windows correctly: 95.0%. Idle, circle, and tilt were 20/20; wave was 19/20; shake was 18/20; knock was 17/20.

#### 3.2 Confusion matrix

The six errors were wave -> shake (1), shake -> circle (2), and knock -> idle (3). No other off-diagonal counts occurred.

#### 3.3 Model size

The architecture contains 40,742 trainable parameters, corresponding to 162,968 bytes for float32 parameters. The first layer has 38,464 (94.4%), the second 2,080 (5.1%), and output 198 (0.5%). The saved `model_float.npz` archive is 165,446 bytes, including archive metadata and normalization arrays.

### 4. Prediction → measurement → gap

| Stage | Record |
|---|---|
| Prediction | At least 95.0%, recorded before the run; no team prediction was submitted. |
| Measurement | 114/120 = 95.0% held-out accuracy. |
| Gap | Threshold met exactly; six held-out cases remain incorrect. |

### 5. Measurer's finding

The saved float model meets the pre-run forecast threshold and establishes a 40,742-parameter, 162,968-byte float32 baseline for subsequent targets. The archive itself is 165,446 bytes.

### 6. Measurement limitations

The score is from one fixed synthetic split with 20 held-out windows per class. It does not estimate physical-sensor performance or run-to-run variation across training seeds. Training time is environment-specific and was measured on CPU.

<!-- PAGEBREAK -->
## Target 2 - Skeptic report

Module 3/4: The Doorbell That Reads Your Hand  
Role: Skeptic — Ram Charan Ravulapalli

### 1. Aim

Check whether the baseline result supports its stated accuracy claim, whether the data handling is sound, and what the result cannot establish.

### 2. Scope of the evidence

The evidence is one fixed Team 24 split from the synthetic generator: 600 training windows and 120 held-out windows, 20 per class. The 95.0% forecast was not a team-registered prediction, so meeting it is not independent validation of a team forecast. No physical IMU or board measurement was made.

The train and test lists use separate ordering keys, and `get_window` adds distinct `train`/`test` keys even when numeric window IDs overlap. That prevents reuse of the same generated window. Both sets still share the Team 24 `_style` factors (amplitude, speed, tremor, and noise) and the same simulator, so the score is conditional on that generator and style.

### 3. Plot-by-plot skeptical review

The generated confusion/recall and layer-parameter plots were checked against [`confusion_matrix.csv`](../artifacts/target_2/confusion_matrix.csv) and [`parameter_breakdown.csv`](../artifacts/target_2/parameter_breakdown.csv). Both are embedded in the [Target 2 report](target_2/target_2.md).

#### 3.1 Accuracy resolution and uncertainty

The score is 114/120. One held-out window changes overall accuracy by 1/120, or about 0.83 percentage points; one window changes a per-class score by 5 points. A pooled Wilson interval is approximately 89.5%–97.7% if these 120 windows are treated as independent Bernoulli draws from the same generator. This interval is illustrative and does not account for generator shift or physical-sensor performance.

The 95.0% result meets the recorded pre-run threshold exactly. Since the forecast was not a team prediction, the zero-point gap should not be presented as evidence of predictive skill.

#### 3.2 Error concentration and consequence

Three of 20 knocks were predicted as idle (85% knock accuracy), two of 20 shakes as circle (90%), and one of 20 waves as shake (95%). Knock-to-idle is half of all errors and could mean a missed knock gesture; shake-to-circle could assign the wrong action. The 20/20 results for idle, circle, and tilt are based on only 20 synthetic examples per class and do not establish perfect class performance.

#### 3.3 Split and normalization

The generator provides 100 training and 20 held-out examples per class. The notebook computes `MU` and `SD` from `Xraw` only, then applies those training statistics to both `X` and `Xt`; this avoids fitting normalization on held-out examples. The separate generation keys reduce exact sample leakage, but the shared Team 24 style keeps the train and held-out domains closely matched.

Seed 24 is recorded for initialization and training, and the parameter archive hash is recorded. No second training run or alternate seed was used, so deterministic reproducibility across environments has not been demonstrated.

#### 3.4 Size is not board performance

The architecture count is internally consistent: `(600×64+64) + (64×32+32) + (32×6+6) = 40,742` parameters, or 162,968 bytes for float32 parameters. The 165,446-byte NPZ archive also contains normalization arrays and format headers. Neither value measures the compiled firmware image, board memory availability, inference latency, or whether the model has been accepted by the exporter.

### 4. Prediction → measurement → gap

| Claim | Evidence | Skeptical assessment |
|---|---|---|
| Baseline reaches at least 95% | 114/120 = 95.0% on the fixed held-out split. | Threshold met exactly; the forecast is not an independent team prediction. |
| Errors are evenly distributed | Six errors: three knock→idle, two shake→circle, one wave→shake. | Half the mistakes are knocks missed as idle; aggregate accuracy masks this class-specific weakness. |
| Split is held out | Separate train/test list and window-generation keys; training-only normalization. | No exact window reuse is indicated, but both splits share the same Team 24 simulator/style. |
| Archive size predicts deployment fit | 162,968 parameter bytes; 165,446-byte NPZ. | Neither is a measurement of board fit, flash use, SRAM use, or inference time. |

### 5. Skeptic's finding

This is a valid baseline measurement for the specified synthetic split, with training-only normalization and a traceable model archive. The supported claim is 95.0% on these 120 Team 24 held-out windows. The result does not establish reliability on real visitors, other team styles, other seeds, or the ESP32-S3.

### 6. Unresolved checks

- Compare quantised predictions against this float model on the identical 120 windows and inspect the knock-to-idle cases.
- Repeat training with another seed and, if the project permits, other team styles to quantify run and generator variation.
- Exercise the archive through the exporter using a separate output file before any board upload; then measure actual board memory and latency under Targets 6–8.
- Collect physical IMU examples before making real-world recognition claims.

<!-- PAGEBREAK -->
# Target 3 - Your quantiser

Module 3/4: The Doorbell That Reads Your Hand

**Plot analyses:** [Measurer report](target_3/measurer.md) · [Skeptic report](target_3/skeptic.md)

## 1. Aim

Implement symmetric per-tensor weight quantisation, calibrated activation ranges, int32 bias quantisation, and the board-matched int8/int32 inference path; compare 8-bit predictions with the float baseline on the same held-out windows.

## 2. Background

Weights use zero point 0 and the range -(2^(bits-1)-1) through +(2^(bits-1)-1). Activations are calibrated from training windows and represented as int8. Each bias is quantised in accumulator units, input_scale * weight_scale, and stored as int32. Layers use int32 accumulation; hidden-layer requantisation uses a float32 multiplier and floor rounding, and final scores are scaled to float32. This matches the firmware's plain C kernel, but it is not a strictly integer-only end-to-end path.

## 3. Prediction

Pre-run analyst forecast, recorded before measurement and not submitted by the team: the 8-bit PTQ model will reach at least 95% held-out accuracy and agree with the float model's top-1 prediction on at least 95% of the same 120 windows. The largest absolute dequantised weight error will be no greater than half a quantisation step for finite weights.

## 4. Method

Loaded the saved Team 24 float model from [model_float.npz](../artifacts/models/model_float.npz) and regenerated its deterministic training and held-out windows with src/team_motion.py. The regenerated training mean and standard deviation matched the saved model normalization exactly; the regenerated float predictions reproduced the saved Target 2 confusion matrix. Used the notebook's fixed 300-window training-only calibration sample (default_rng(0)), quantised all three layers, and ran int8 inputs, int32 accumulations, and float32 requantisation over all 120 held-out windows. The measurement interpreter was CPython 3.11.18 with NumPy 2.2.6; the archived model had been trained in the Target 2 environment. The full notebook training cell and hardware board run were not repeated.

### Target 3 role actions

| Role | Work carried out |
|---|---|
| Builder | Implemented tensor, model, and bias quantisation plus the reproducible plot/data generator in tests/test_plot.py. |
| Measurer | Checked dtypes, scales, ranges, weight reconstruction error, held-out accuracy, float agreement, and the plotted evidence. |
| Skeptic | Reproduced the Target 2 split and reviewed calibration coverage, quantisation residuals, confusion counts, and the lone 8-bit answer change. |
| Scribe | Embedded and explained all Target 3 figures and linked their underlying CSV/JSON data and audit records. |

## 5. Observations

The float model scored 114/120 (95.0%). The 8-bit integer model scored 113/120 (94.2%) and matched the float model's top-1 answer on 119/120 windows (99.2%). The per-layer ranges and scales were:

| Layer | Activation maximum | Input scale | Weight scale | Max absolute weight error | Max quantised weight |
|---:|---:|---:|---:|---:|---:|
| 0 | 9.21491 | 0.0725583 | 0.00231531 | 0.00115764 | 127 |
| 1 | 32.98832 | 0.259751 | 0.00346252 | 0.00173095 | 127 |
| 2 | 38.05218 | 0.299623 | 0.00426738 | 0.00213344 | 127 |

All Wq arrays are int8 and all bq arrays are int32. In the 2-bit check, the only values used were [-1, 0, 1]. The 8-bit answer mismatch was held-out sequence position 101 (window ID 21, true shake): float predicted shake, while PTQ predicted knock; the float top-two score margin was 0.223 and the PTQ margin was 0.060.

### Plots and interpretation

The weight scatter samples each layer's float weights against their dequantized PTQ8 values. The points track the identity line closely; because the weight range is much wider than one 8-bit step, the residual plots below make the quantisation error easier to inspect.

![Float weights versus dequantized PTQ8 weights for each layer.](../artifacts/target_3/plots/weights_float_vs_ptq8.png)

The normalized error chart shows each layer's mean and maximum reconstruction error relative to half a quantisation step. The dashed line is the rounding bound; every maximum stays at or just below it.

![PTQ8 weight reconstruction error relative to the half-step bound.](../artifacts/target_3/plots/weight_error_vs_half_step.png)

These histograms show reconstruction residuals in weight-step units. Errors remain within the half-step limits; the histograms describe weight reconstruction, not prediction confidence.

![PTQ8 reconstruction error distributions for the three layers.](../artifacts/target_3/plots/weight_error_distribution.png)

The range chart compares each float activation's maximum absolute value in the 300-window calibration set with the held-out set. Nine input elements exceed the first-layer calibration range; none of the later-layer float activations exceed their calibrated maxima. This is a range-coverage diagnostic, not a claim that those values caused the changed answer.

![Calibration range maxima compared with held-out activation maxima.](../artifacts/target_3/plots/activation_calibration_coverage.png)

Float and PTQ8 accuracy differ by one correct window. The second panel shows PTQ8 top-1 agreement with float separately from task accuracy.

![Float and PTQ8 held-out accuracy and prediction agreement.](../artifacts/target_3/plots/accuracy_and_agreement.png)

The confusion matrices show the single changed answer in context: the PTQ8 model changes one true shake from the float model's shake prediction to knock.

![Float and PTQ8 confusion matrices on the same 120 windows.](../artifacts/target_3/plots/confusion_float_vs_ptq8.png)

### Supporting data

- [Quantisation summary](../artifacts/target_3/quantization_summary.json) and [per-layer metrics](../artifacts/target_3/layer_quantization_metrics.csv)
- [Calibration coverage](../artifacts/target_3/activation_calibration_coverage.csv), [per-window predictions](../artifacts/target_3/per_window_predictions.csv), and [plot manifest](../artifacts/target_3/plot_manifest.json)
- Rebuild all six figures with [tests/test_plot.py](../tests/test_plot.py).
- [8-bit model archive](../artifacts/models/model_ptq8.npz) and [8-bit confusion matrix](../artifacts/target_4/confusion_matrix_ptq8.csv)
- The complete five-bit-width measurements are in the [Target 4 results](../artifacts/target_4/ptq_results.csv).

## 6. Analysis

### Prediction -> measurement -> gap

| Stage | Record |
|---|---|
| Prediction | At least 95% accuracy, at least 95% float top-1 agreement, and maximum weight error at most half a scale step. |
| Measurement | 94.2% accuracy, 99.2% float top-1 agreement, and each layer's maximum error was just below half its scale. |
| Gap | Accuracy missed the forecast by 0.8 percentage points; prediction agreement exceeded it by 4.2 points; the error bound was met. |

The 8-bit pass closely preserves the float decisions, but one low-margin shake example changes to knock and the accuracy is one example below the float baseline. The calibration maxima came from training data only. Nine of the 72,000 held-out normalized input values were outside the calibration maximum; neither hidden layer saturated at its upper int8 limit. The reviewed scales, rounding, int32 biases, and matrix dimensions follow the firmware's documented integer path. This supports a quantisation-related boundary change, not a claim of perfect answer identity. No ESP32-S3 board comparison was performed.

## 7. What we learnt

The implementation produces the required symmetric int8 weight arrays, calibrated int8 activations, int32 biases, and int32 accumulations. At 8 bits it preserves 119 of 120 float decisions, while one narrow-margin case changes held-out accuracy from 95.0% to 94.2%. This is close agreement, not exact equivalence; the hidden-layer requantisation still uses float32, and board parity remains unmeasured.



<!-- PAGEBREAK -->
## Target 3 - Measurer report

Module 3/4: The Doorbell That Reads Your Hand  
Role: Measurer — R John Niranjan (proposed rotation; team confirmation pending)

### 1. Aim

Measure 8-bit quantisation error and compare int8/int32-accumulation predictions with the saved float model on the fixed 120-window held-out split.

### 2. Method and measurement basis

Loaded the saved Team 24 float archive, regenerated the deterministic training and held-out windows, and verified that the float confusion matrix exactly matched the Target 2 artifact. Calibrated activation maxima on the notebook's seeded 300-window training-only sample. Applied per-tensor symmetric weights, int32 biases in input_scale * weight_scale units, int32 accumulations, and the float32 requantisation formula documented for the firmware's plain C kernel. Measurement environment: CPython 3.11.18, NumPy 2.2.6.

### 3. Plot-by-plot observations and interpretation

The [accuracy/agreement chart](../artifacts/target_3/plots/accuracy_and_agreement.png) shows 113/120 (94.2%) correct for PTQ8 versus 114/120 (95.0%) for float, with 119/120 matching float predictions. The [confusion matrices](../artifacts/target_3/plots/confusion_float_vs_ptq8.png) isolate the one differing answer: held-out sequence position 101 (window ID 21, true shake), where float predicted shake and PTQ predicted knock.

The [weight comparison](../artifacts/target_3/plots/weights_float_vs_ptq8.png) shows the dequantized values along the float identity line. Its residual distribution and [half-step chart](../artifacts/target_3/plots/weight_error_vs_half_step.png) show the rounding error remains bounded; the [residual histograms](../artifacts/target_3/plots/weight_error_distribution.png) show its distribution in step units. Maximum absolute errors were 0.00115764, 0.00173095, and 0.00213344 for layers 0, 1, and 2. The [calibration coverage plot](../artifacts/target_3/plots/activation_calibration_coverage.png) shows the nine held-out input values beyond the calibration maximum and no later-layer range exceedance. Detailed values are in [layer_quantization_metrics.csv](../artifacts/target_3/layer_quantization_metrics.csv).

### 4. Prediction → measurement → gap

| Stage | Record |
|---|---|
| Prediction | At least 95% accuracy, at least 95% float answer agreement, and max weight error no more than half a scale step; forecast recorded before measurement, not submitted by the team. |
| Measurement | 94.2% accuracy, 99.2% answer agreement, and all three max errors below the half-scale bound. |
| Gap | Accuracy was 0.8 percentage points below forecast; agreement exceeded forecast by 4.2 points; weight error stayed within forecast. |

### 5. Measurer's finding

The int8 path is close to the float baseline but differs on one low-margin held-out decision. It meets the answer-agreement and rounding-error forecasts, but not the 95% accuracy floor. Hidden-layer requantisation uses float32 multipliers, so the measured path is integer-accumulation inference rather than a strictly integer-only computation.

### 6. Measurement limitations

This is one deterministic synthetic split, not a physical sensor or board measurement. The saved Target 2 model was reused rather than retrained in the temporary measurement runtime. The regenerated normalization and confusion matrix matched the saved evidence exactly. See [quantization_summary.json](../artifacts/target_3/quantization_summary.json) and the [audit log](target_3/audit_log.md).

<!-- PAGEBREAK -->
## Target 3 - Skeptic report

Module 3/4: The Doorbell That Reads Your Hand  
Role: Skeptic — Ram Charan Ravulapalli (proposed rotation; team confirmation pending)

### 1. Aim

Check the quantiser and integer-forward claims against the implementation, calibration data, held-out outputs, and exporter contract.

### 2. Scope of the evidence

The same saved float archive, normalization arrays, Team 24 training windows, and 120 held-out windows were used. The regenerated held-out confusion matrix matches Target 2 exactly. Calibration used 300 training windows and did not use held-out labels or values to select its ranges.

### 3. Plot-by-plot skeptical review

The [confusion comparison](../artifacts/target_3/plots/confusion_float_vs_ptq8.png) confirms 119/120 top-1 matches and one change at held-out sequence position 101 (window ID 21), a true shake classified as knock by PTQ8. The plotted output margin is only a diagnostic: quantized logits are approximate and are not calibrated confidence.

The [weight residual plots](../artifacts/target_3/plots/weight_error_vs_half_step.png) and [error distributions](../artifacts/target_3/plots/weight_error_distribution.png) support the half-step bound. The [calibration coverage chart](../artifacts/target_3/plots/activation_calibration_coverage.png) shows only nine normalized held-out input elements above the training calibration maximum and no later-layer float activation exceedance. The code uses symmetric zero-point-0 weights, int8 inputs and weights, int32 operands and biases, and the documented layer requantisation order. The reviewed path uses float32 multipliers for hidden-layer requantisation and float32 final scores; describe it as int32-accumulation inference, not a strictly integer-only end-to-end path. Its arithmetic mirrors the firmware's plain C kernel; the ESP-NN kernels use a different fixed-point requantisation and remain untested.

### 4. Prediction → measurement → gap

| Stage | Record |
|---|---|
| Prediction | At least 95% accuracy and at least 95% float answer agreement; forecast recorded before measurement. |
| Evidence | 94.2% accuracy and 99.2% float answer agreement; one low-margin decision changed. |
| Gap | The accuracy floor was missed by one held-out example; the agreement floor was exceeded. |

### 5. Skeptic's finding

The implementation and evidence support near-equivalence at 8 bits, not exact equivalence. The single disagreement lowers held-out accuracy by 0.8 percentage points relative to float. Its output margin is a diagnostic only; quantised logits are approximate and are not calibrated confidence. The fixed split and repeated use of its labels for Targets 2–4 also make the observed best bit width unsuitable as an unbiased final model-selection estimate.

The pooled Wilson 95% intervals are 89.5–97.7% for float accuracy and 88.4–97.1% for 8-bit PTQ accuracy; they overlap substantially. The 119/120 answer-agreement interval is approximately 95.4–99.9%. These are descriptive pooled-binomial intervals only; the fixed, class-balanced synthetic split limits population interpretation.

### 6. Recommended improvements and unresolved checks

- Keep the calibration training-only, then compare a few predeclared 300-window calibration samples or the full training set as a sensitivity analysis. Report held-out clipping, but do not choose a range based on held-out results.
- Add boundary checks for all-zero tensors, rounding ties, invalid bit widths, activation clipping, and int32 bias/accumulator bounds.
- For a strict integer-only claim, replace float32 requantisation with a fixed-point multiplier/shift path and test it against the current plain C kernel.
- Run the exported model on the ESP32-S3 and compare its plain C kernel answers with this host path; separately measure ESP-NN kernel differences.
- Retain the fixed split for assignment comparability, then use another split or Team style for final model selection and generalization claims.
- Rebuild the charts and checks with [tests/test_plot.py](../tests/test_plot.py) after changing model or calibration artifacts.

<!-- PAGEBREAK -->
# Target 4 - How low can you go?

Module 3/4: The Doorbell That Reads Your Hand

**Plot analyses:** [Measurer report](target_4/measurer.md) · [Skeptic report](target_4/skeptic.md)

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

![Notebook PTQ held-out accuracy by nominal weight width.](../artifacts/target_4/ptq_accuracy.svg)

The notebook line chart shows accuracy across the same 120 held-out windows. The curve is non-monotonic: 6-bit scored 95.0%, above 8-bit at 94.2%, while 2-bit fell to 57.5%. These point estimates do not establish a stable ranking or an actual storage reduction.

Accuracy and float-prediction agreement move differently at some widths: 6-bit matches every float answer, while 2-bit agreement drops to 55%. The Wilson intervals are pooled descriptive intervals; overlap at 8, 6, 4, and 3 bits means those point estimates do not demonstrate a stable ranking.

![Held-out accuracy with pooled Wilson intervals and agreement with float predictions across weight widths.](../artifacts/target_4/plots/accuracy_and_float_agreement.png)

Per-class accuracy exposes class-specific losses hidden by the aggregate score. Circle is especially weak at 2 bits (5/20); each class has only 20 examples, so each error changes its class score by five percentage points.

![Per-gesture held-out accuracy by PTQ weight width.](../artifacts/target_4/plots/per_class_accuracy.png)

The confusion matrices show which gestures each width confuses. At 2 bits, the weakness is spread across several classes, while the higher-bit matrices remain closer to the float baseline.

![Rows are true classes and columns are predicted classes for all five bit widths.](../artifacts/target_4/plots/confusion_matrices_by_bits.png)

Reducing bits increases the dequantized weight error in each layer and changes the fraction of weights rounded to zero. These are weight-distribution measurements; they do not by themselves predict classification accuracy.

![Mean and maximum weight reconstruction error, plus the percent of weights quantized to zero by layer and width.](../artifacts/target_4/plots/weight_error_and_sparsity.png)

The archive and int8 weight-array sizes stay constant because this implementation stores every quantized weight in an int8 slot. The lower dashed values are theoretical packed-weight-only counts, excluding biases, scales, and metadata; they are not realized savings.

![Measured archive/array storage compared with theoretical packed weight-only sizes.](../artifacts/target_4/plots/storage_by_weight_bits.png)

Against actual archive size, accuracy is plotted at the same x coordinate for every width, so no size/accuracy tradeoff is realized in the current format. Against theoretical packed size, the points illustrate a possible tradeoff only if packing and decoding are implemented.

![Accuracy versus measured archive bytes and theoretical packed weight-only bytes.](../artifacts/target_4/plots/accuracy_vs_storage.png)

Agreement with the float model is not equivalent to task accuracy: two models can change different answers while obtaining similar agreement. The 6-bit point matches all float decisions, but the best point estimate on this shared split is not an independent model-selection result.

![Task accuracy against top-1 prediction agreement with the float model.](../artifacts/target_4/plots/accuracy_vs_float_agreement.png)

### Supporting data

- [Full results CSV](../artifacts/target_4/ptq_results.csv) and [measurement JSON](../artifacts/target_4/ptq_results.json)
- [Per-bit confusion matrices](../artifacts/target_4)
- [Per-class accuracy](../artifacts/target_4/per_class_accuracy.csv), [weight errors](../artifacts/target_4/weight_error_by_bits.csv), and [storage comparison](../artifacts/target_4/storage_comparison.csv)
- [Plot manifest](../artifacts/target_4/plot_manifest.json) and reproducible generator/check [tests/test_plot.py](../tests/test_plot.py)
- Exportable model archives: [ptq8](../artifacts/models/model_ptq8.npz), [ptq6](../artifacts/models/model_ptq6.npz), [ptq4](../artifacts/models/model_ptq4.npz), [ptq3](../artifacts/models/model_ptq3.npz), [ptq2](../artifacts/models/model_ptq2.npz)
- [Target 3 per-layer scales and errors](../artifacts/target_3/layer_quantization_metrics.csv)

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

<!-- PAGEBREAK -->
## Target 4 - Measurer report

Module 3/4: The Doorbell That Reads Your Hand  
Role: Measurer — Ram Charan Ravulapalli (proposed rotation; team confirmation pending)

### 1. Aim

Measure PTQ held-out accuracy and storage for 8-, 6-, 4-, 3-, and 2-bit weights.

### 2. Method and measurement basis

Used the saved Team 24 float archive, the fixed 120 held-out windows, and the same activation ranges calibrated on 300 training windows for Target 3. Applied the same int32-accumulation path at each bit width; its hidden-layer requantisation uses float32 multipliers. Saved one int8-container model archive and a true/predicted confusion matrix for every width. All five model archives passed src/export_model.py validation with output headers directed to the temporary folder.

### 3. Plot-by-plot observations and interpretation

The [accuracy/agreement chart](../artifacts/target_4/plots/accuracy_and_float_agreement.png) shows measured accuracies of 94.2%, 95.0%, 91.7%, 93.3%, and 57.5% at 8, 6, 4, 3, and 2 bits. The curve is not monotonic: 6-bit outscored 8-bit and 3-bit outscored 4-bit. The intervals are descriptive and overlap for the first four settings.

![Target 4 accuracy and float agreement.](../artifacts/target_4/plots/accuracy_and_float_agreement.png)

The [per-class chart](../artifacts/target_4/plots/per_class_accuracy.png) and [confusion matrices](../artifacts/target_4/plots/confusion_matrices_by_bits.png) show that the 2-bit model's losses include circle (5/20 correct), shake (9/20), and tilt (9/20).

![Per-class accuracy at each weight width.](../artifacts/target_4/plots/per_class_accuracy.png)

![True-versus-predicted counts for all five PTQ models.](../artifacts/target_4/plots/confusion_matrices_by_bits.png)

The [weight error/sparsity plot](../artifacts/target_4/plots/weight_error_and_sparsity.png) compares dequantized error and the percent rounded to zero by layer. Every saved NPZ archive is 45,296 bytes. Each contains 40,640 int8 weight bytes and 408 int32 bias bytes, regardless of nominal weight bits. The [storage plot](../artifacts/target_4/plots/storage_by_weight_bits.png) separates these measured sizes from theoretical packed-weight-only estimates, which fall from 40,640 bytes at 8 bits to 10,160 bytes at 2 bits.

![Weight reconstruction error and zero-valued weight percentage by layer.](../artifacts/target_4/plots/weight_error_and_sparsity.png)

![Measured archive/array storage and theoretical packed weight-only sizes.](../artifacts/target_4/plots/storage_by_weight_bits.png)

The [accuracy versus storage plot](../artifacts/target_4/plots/accuracy_vs_storage.png) shows no actual size reduction with the current int8-container archives; the theoretical axis is an estimate for a not-yet-implemented packed representation. The [agreement-versus-accuracy plot](../artifacts/target_4/plots/accuracy_vs_float_agreement.png) shows that answer agreement with float and correctness against labels are separate outcomes.

![Accuracy against actual and hypothetical weight storage.](../artifacts/target_4/plots/accuracy_vs_storage.png)

![Held-out task accuracy against float-model prediction agreement.](../artifacts/target_4/plots/accuracy_vs_float_agreement.png)

### 4. Prediction → measurement → gap

| Weight bits | Forecast floor | Measurement | Gap |
|---:|---:|---:|---|
| 8 | 95% | 94.2% | Missed by 0.8 percentage points. |
| 6 | 90% | 95.0% | Exceeded by 5.0 points. |
| 4 | 80% | 91.7% | Exceeded by 11.7 points. |
| 3 | 60% | 93.3% | Exceeded by 33.3 points. |
| 2 | 30% | 57.5% | Exceeded by 27.5 points. |

The forecast was recorded before measurement and was not submitted by the team.

### 5. Measurer's finding

On this split, 6-bit preserved every float-model top-1 decision; 4-bit and 3-bit remained above 90% accuracy; and 2-bit accuracy fell to 57.5%. The lower-bit archives did not shrink because the current file format stores each weight as int8.

### 6. Measurement limitations

Only one deterministic synthetic held-out split was used. The model was not tested on the ESP32-S3. The packed byte counts are estimates that exclude biases, scales, and metadata; no sub-byte packer or unpacker was implemented. Supporting measurements are in [ptq_results.csv](../artifacts/target_4/ptq_results.csv), [ptq_results.json](../artifacts/target_4/ptq_results.json), [per_class_accuracy.csv](../artifacts/target_4/per_class_accuracy.csv), [weight_error_by_bits.csv](../artifacts/target_4/weight_error_by_bits.csv), [storage_comparison.csv](../artifacts/target_4/storage_comparison.csv), the [plot manifest](../artifacts/target_4/plot_manifest.json), and the [audit log](target_4/audit_log.md). Rebuild and validate plots using [tests/test_plot.py](../tests/test_plot.py).

<!-- PAGEBREAK -->
## Target 4 - Skeptic report

Module 3/4: The Doorbell That Reads Your Hand  
Role: Skeptic — Shlok Chaudhary (proposed rotation; team confirmation pending)

### 1. Aim

Check that PTQ comparisons use identical data and settings, that the plot matches the result files, and that storage claims distinguish the actual format from hypothetical bit packing.

### 2. Scope of the evidence

All five settings use the same saved float model, the same 300 training-only calibration windows, and the same 120 held-out windows. Their model archives contain int8 weight arrays and int32 biases. Each archive passed the existing exporter checks for model shape, bit-range, dtype, and scale requirements.

### 3. Plot-by-plot skeptical review

The [accuracy and agreement plot](../artifacts/target_4/plots/accuracy_and_float_agreement.png) matches the result table: 94.2%, 95.0%, 91.7%, 93.3%, and 57.5% accuracy at 8, 6, 4, 3, and 2 bits. The scores are not monotonic: the 6-bit model is one answer better than 8-bit, and 3-bit is two answers better than 4-bit. These differences are measured on only 120 synthetic examples and may reflect boundary changes rather than a stable ranking.

![Held-out PTQ accuracy and agreement with float predictions.](../artifacts/target_4/plots/accuracy_and_float_agreement.png)

The [confusion matrices](../artifacts/target_4/plots/confusion_matrices_by_bits.png) and [per-class chart](../artifacts/target_4/plots/per_class_accuracy.png) support the class-wise account of the 2-bit loss. Class granularity is coarse: with 20 examples per class, one answer changes class accuracy by five percentage points.

![Confusion matrices for 8-, 6-, 4-, 3-, and 2-bit PTQ.](../artifacts/target_4/plots/confusion_matrices_by_bits.png)

The measured NPZ size is 45,296 bytes for each setting. The weight arrays alone occupy 40,640 bytes because Wq remains int8. The lower “packed weight” values are theoretical bit counts only; they do not include bias/scales and are not the size used by the exporter or firmware.

![Measured storage versus theoretical packed weight-only counts.](../artifacts/target_4/plots/storage_by_weight_bits.png)

The [error/sparsity comparison](../artifacts/target_4/plots/weight_error_and_sparsity.png) is a property of quantized tensors, not evidence of model robustness. The [accuracy/storage scatter](../artifacts/target_4/plots/accuracy_vs_storage.png) must be read with the same distinction: the actual archive size is constant, so only the theoretical packed-size axis describes a hypothetical tradeoff. The [agreement/accuracy relationship](../artifacts/target_4/plots/accuracy_vs_float_agreement.png) also cannot substitute for independent correctness evidence.

The 2-bit model's class counts are 14/20 idle, 17/20 wave, 5/20 circle, 9/20 shake, 15/20 knock, and 9/20 tilt. This pattern makes the aggregate 57.5% loss more informative than a single total.

As a rough uncertainty check, pooled 95% Wilson intervals are 88.4–97.1% (8-bit), 89.5–97.7% (6-bit), 85.3–95.4% (4-bit), 87.4–96.6% (3-bit), and 48.6–66.0% (2-bit). The first four overlap substantially, so the point estimates do not establish a reliable ranking among those widths. These intervals use a simple binomial approximation; the fixed, class-balanced synthetic split limits their population interpretation.

### 4. Prediction → measurement → gap

| Weight bits | Forecast | Evidence | Gap |
|---:|---:|---:|---|
| 8 | At least 95% | 94.2% | Below forecast by 0.8 percentage points. |
| 6 | At least 90% | 95.0% | Above forecast. |
| 4 | At least 80% | 91.7% | Above forecast. |
| 3 | At least 60% | 93.3% | Above forecast. |
| 2 | At least 30% | 57.5% | Above forecast. |

### 5. Skeptic's finding

The sweep supports a sharp loss at 2 bits on this split, not a smooth or monotonic accuracy curve. It establishes no real storage savings because the current archives retain int8 values. It does not establish board accuracy, latency, or behavior on physical-sensor data. The 6-bit model is the best point estimate here, but the evidence is too small and split-specific to call it a robust winner.

### 6. Recommended improvements and unresolved checks

- Use the 6-bit score as the leading candidate, not a settled winner. Keep a separate final test split or use additional Team styles/seeds for selection; this same 120-window set was reused across Targets 2–4.
- Complete Target 5 QAT and compare it on the same split for coursework continuity, then confirm the choice on independent data.
- Measure the required models on the ESP32-S3 in Target 6. If feasible, add PTQ6 as an extra board candidate because it led this host sweep; keep the assignment's required four-model comparison intact.
- If sub-byte storage is a goal, implement and verify an actual packer, unpacker, and model-size calculation. Do not count the theoretical packed bytes as realized savings.
- Track class-wise accuracy and per-class uncertainty; each class has only 20 held-out examples, so a single answer changes its score by 5 percentage points.
- Rebuild the evidence with [tests/test_plot.py](../tests/test_plot.py); it recomputes predictions from the saved model artifacts and rejects mismatches against the recorded confusion matrices and summary counts.

<!-- PAGEBREAK -->
# Target 5 - The rescue

Module 3/4: The Doorbell That Reads Your Hand

**Plot analyses:** [Measurer report](target_5/measurer.md) · [Skeptic report](target_5/skeptic.md)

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

![Target 5 PTQ and QAT accuracy by weight width compared with the float baseline.](../artifacts/target_5/ptq_vs_qat.png)

![Accuracy, prediction agreement, and saved archive size across PTQ and QAT widths.](../artifacts/target_5/plots/ptq_qat_accuracy_agreement_storage.png)

This comparison relates three outcomes: QAT preserves or improves held-out accuracy at each width, prediction agreement with float varies separately from accuracy, and the saved NPZ archive size is unchanged across nominal bit widths. The archive is 45,296 bytes for each quantized model because weights still occupy int8 slots; nominal 2-bit or 3-bit values are not packed into smaller storage.

![Per-class change in correct predictions from PTQ to QAT.](../artifacts/target_5/plots/classwise_qat_gain.png)

The largest gains are at 2 bits: circle improves by 12/20, tilt by 11/20, idle by 6/20, knock by 4/20, shake by 3/20, and wave by 2/20. At 3 bits, shake and knock each lose one correct example while other gains offset them. QAT's aggregate improvement therefore does not mean every class or width benefits.

![Held-out confusion matrices comparing PTQ and QAT at each weight width.](../artifacts/target_5/plots/qat_confusion_matrices.png)

Across these panels, the largest structural change is the 2-bit recovery: PTQ2 mistakes are concentrated in circle, shake, and tilt, while QAT2 raises those class counts. The plotted matrices use the same 120 examples for every model, so the cells are paired outcomes rather than independent samples.

### Supporting data

- [PTQ/QAT summary](../artifacts/target_5/qat_results.json) and [CSV table](../artifacts/target_5/qat_results.csv)
- [Plot manifest](../artifacts/target_5/plot_manifest.json) and [notebook implementation](../notebook/doorbell_gesture.ipynb)
- [QAT confusion matrices](../artifacts/target_5) and exportable [QAT2 model](../artifacts/models/model_qat2.npz)
- [Classwise PTQ-to-QAT counts](../artifacts/target_5/classwise_comparison.csv), plot manifest, and new comparison figures are in [artifacts/target_5](../artifacts/target_5).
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

<!-- PAGEBREAK -->
## Target 5 - Measurer report

Module 3/4: The Doorbell That Reads Your Hand  
Role: Measurer — Shlok Chaudhary (proposed rotation; team confirmation pending)

### 1. Aim

Measure QAT against PTQ on the fixed 120-window held-out split at five weight widths.

### 2. Method and measurement basis

Started from the saved Team 24 float archive after reproducing its normalization and Target 2 accuracy. Recomputed the seeded 300-window training-only calibration and matched Target 3. Fine-tuned a copy of the float model for 15 epochs per bit width using Adam at 0.0003, batch size 32, dropout 0.3, and seed 1024. Activation fake quantization used 8 bits; weight fake quantization and final quantization used the tested width. Evaluated the final quantized models with the notebook int32-accumulation function. Runtime: CPython 3.11.18, PyTorch 2.15.0+cpu, NumPy 2.2.6.

### 3. Plot-by-plot observations and interpretation

The plot compares PTQ and QAT accuracy against nominal weight width and includes the 95.0% float baseline. QAT improves 8-bit by 1.7 pp, 4-bit and 3-bit by 2.5 pp each, and 2-bit by 31.7 pp; 6-bit ties PTQ. At 2 bits QAT reaches 107/120 (89.2%), 38 more correct windows than PTQ.

Each QAT archive remains 45,296 bytes because the current exporter stores each weight in an int8 slot; QAT does not implement sub-byte packing.

The new multi-panel comparison relates accuracy, float-answer agreement, and actual archive size. QAT2 gains are concentrated in circle (+12/20), tilt (+11/20), and idle (+6/20); the heatmap shows small negative changes for shake and knock at 3 bits. Confusion matrices show that aggregate accuracy can conceal those classwise changes. These figures are embedded with explanations in the [Target 5 report](target_5/target_5.md).

![Held-out PTQ, QAT, and float accuracy by weight width.](../artifacts/target_5/ptq_vs_qat.png)

### 4. Prediction → measurement → gap

| Stage | Record |
|---|---|
| Prediction | QAT floors: 95%, 95%, 90%, 85%, and 70% for 8/6/4/3/2 bits; QAT2 gain at least 10 pp. Forecast recorded before measurement, not submitted by the team. |
| Measurement | 95.8%, 95.0%, 94.2%, 95.8%, and 89.2%; QAT2 gained 31.7 pp over PTQ2. |
| Gap | Every accuracy floor and the QAT2 gain forecast were met; 6-bit did not improve. |

### 5. Measurer's finding

QAT's largest benefit was at 2 bits, where host accuracy rose from 57.5% to 89.2%. Target 6 later measured the selected QAT2 archive on the ESP32-S3: its C path matched the NumPy reference on all 120 windows and reached 107/120; ANSI/SIMD reached 108/120. These results still use one fixed synthetic split. The other QAT bit widths remain host-only.

### 6. Measurement limitations

The five widths share one held-out split and a fixed training seed. Results are sensitive to that split and seed; repeated tuning against the same test labels risks overfitting model selection. The 6-bit tie shows QAT is not guaranteed to improve each width. See [qat_results.json](../artifacts/target_5/qat_results.json), [qat_results.csv](../artifacts/target_5/qat_results.csv), and the [audit log](target_5/audit_log.md).

<!-- PAGEBREAK -->
## Target 5 - Skeptic report

Module 3/4: The Doorbell That Reads Your Hand  
Role: Skeptic — Rafi Sojan S (proposed rotation; team confirmation pending)

### 1. Aim

Review whether the QAT method, accuracy plot, and reported recovery are supported by the source data.

### 2. Scope of the evidence

Each width starts from the saved float model, uses the same 120 held-out windows, and follows the same 15-epoch Adam schedule. The regenerated normalization and 300-window calibration match Targets 2 and 3. The accuracy plot, classwise gain chart, and confusion panels agree with the saved result table and [`classwise_comparison.csv`](../artifacts/target_5/classwise_comparison.csv). The largest aggregate change is not uniform: at 2 bits, circle and tilt account for 23 of the 38 added correct windows. Identical archive sizes across widths confirm the current int8 container does not realize sub-byte storage.

### 3. Plot-by-plot skeptical review

QAT2 reached 107/120 (89.2%) versus PTQ2's 69/120 (57.5%), a 31.7 percentage-point increase. QAT6 tied PTQ6 at 114/120. QAT2 class counts are idle 20, wave 19, circle 17, shake 12, knock 19, and tilt 20 correct out of 20 each.

![PTQ/QAT accuracies and float baseline.](../artifacts/target_5/ptq_vs_qat.png)

The STE expression `x + (q - x).detach()` returns `q` in the forward pass, while autograd differentiates through the undetached `x` term with derivative 1. This is a surrogate gradient; clipping and rounding do not have this derivative mathematically.

### 4. Prediction → measurement → gap

| Stage | Record |
|---|---|
| Prediction | Pre-run forecast floors 95/95/90/85/70% at 8/6/4/3/2 bits and at least +10 pp for QAT2. |
| Evidence | 95.8/95.0/94.2/95.8/89.2%; QAT2 improved by 31.7 pp. |
| Gap | All listed thresholds were met. The forecast was an analyst estimate, not a team-submitted prediction. |

### 5. Skeptic's finding

The evidence supports a large 2-bit recovery on this fixed split, not generalization beyond it. Target 6 later established that the selected QAT2 model's C-kernel board answers match the NumPy reference 120/120; ANSI/SIMD match the C outputs on 119/120. Independent data or multiple generator seeds are still needed before choosing a deployment width. QAT does not reduce the current NPZ archive because weights remain stored as int8.

### 6. Unresolved checks

- Repeat QAT with predeclared seeds and calibration sensitivities, then evaluate on a new held-out seed before declaring a robust low-bit result.
- Repeat evaluation with predeclared seeds and new held-out data before treating the QAT2 board score as representative.
- Keep STE limitations explicit: it passes identity gradients through a clipped, rounded forward operation.

<!-- PAGEBREAK -->
# Target 6 - Onto the board

Module 3/4: The Doorbell That Reads Your Hand

**Plot analyses:** [Measurer report](target_6/measurer.md) · [Skeptic report](target_6/skeptic.md)

## 1. Aim

Export the Team 24 float, PTQ8, PTQ2, and QAT2 models to ESP32-S3 firmware; stream the same 120 held-out windows through the board; compare its C-kernel answers with the NumPy `int_forward` reference; and preserve board accuracy and timing evidence.

## 2. Background

The ESP32-S3 runs a 600 → 64 → 32 → 6 MLP over six-axis, 100-sample windows. The board runner sends deterministic Team 24 test windows over USB CDC, then records board predictions and timing measurements. This is a replay of synthetic sensor windows, not a live MPU6050 capture. The runner also records placement and kernel data for Targets 7 and 8.

## 3. Prediction

Pre-board analyst forecast, recorded before measurement and not submitted by the team: the C-kernel int8 models would match the laptop `int_forward` answers on 120/120 windows; float would match on at least 119/120. Board accuracy would match the corresponding host accuracy when answers match.

## 4. Method

Exported `model_float.npz`, `model_ptq8.npz`, `model_ptq2.npz`, and `model_qat2.npz` into `src/doorbell_gesture/model.h`, compiled and uploaded each in Arduino IDE 2.3.6, then confirmed the reported model identity through COM7 before measurement. The board was configured as ESP32-S3 Dev Module with USB CDC On Boot enabled, OPI PSRAM, 16 MB flash, and 240 MHz CPU. Board INFO reported 8 MB PSRAM. For each model, `src/run_on_board.py --team 24 --port COM7` streamed the ordered 120-window Team 24 test split and benchmarked supported kernels and flash/SRAM/PSRAM placements. The NumPy reference predictions were computed from the exact model archive and same windows using the firmware C-kernel arithmetic, then saved alongside each result.

The first full-size USB write was truncated by the native CDC receive path. A diagnostic isolated the issue to transfer size; pacing 64-byte writes with a 5 ms interval produced complete valid frames. `src/board_link.py` now uses that paced-write path. All four 120-window runs and placement benchmarks then completed without stream or placement errors.

### Target 6 role actions

| Role | Work carried out |
|---|---|
| Builder | Exported each candidate, compiled and uploaded the firmware, confirmed the model identity, and added paced USB CDC frame writes to the board link. |
| Measurer | Ran all four models on 120 held-out windows, computed NumPy C-reference parity, and preserved the board’s accuracy and timing output. |
| Skeptic | Checked each board-reported model, verified the C-kernel reference match, separated ESP-NN kernel differences, and reviewed the fixed synthetic split and low-bit class errors. |
| Scribe | Updated the report, plot, result index, preflight record, README checklist, and audit trail. Proposed rotation: Builder Shlok Chaudhary, Measurer Rafi Sojan S, Skeptic R John Niranjan, Scribe Ram Charan Ravulapalli; team confirmation remains pending. |

## 5. Observations

| Model | Board C accuracy | ANSI accuracy | SIMD accuracy | C vs NumPy reference | Stored model bytes |
|---|---:|---:|---:|---:|---:|
| Float | 114/120 (95.0%) | — | — | 120/120 | 162,968 |
| PTQ8 | 113/120 (94.2%) | 113/120 (94.2%) | 113/120 (94.2%) | 120/120 | 41,048 |
| PTQ2 | 69/120 (57.5%) | 75/120 (62.5%) | 75/120 (62.5%) | 120/120 | 41,048 |
| QAT2 | 107/120 (89.2%) | 108/120 (90.0%) | 108/120 (90.0%) | 120/120 | 41,048 |

PTQ8 answers were identical across C, ANSI, and SIMD. PTQ2 ANSI/SIMD each differed from C on 11 windows; QAT2 ANSI/SIMD each differed on one. The C path matched the NumPy reference for every model on all 120 windows. The int8 archives use one-byte weight slots at all nominal bit widths, so the 2-bit models do not yet have packed 2-bit storage.

![ESP32-S3 held-out accuracy by model and kernel, with per-class C-kernel correct counts.](../artifacts/target_6/board_accuracy.png)

![Agreement between each board kernel and the host NumPy C-reference predictions.](../artifacts/target_6/plots/kernel_reference_agreement.png)

All four C paths and all three PTQ8 kernels match their corresponding NumPy reference on 120/120 windows. PTQ2 ANSI/SIMD match on 109/120, while QAT2 ANSI/SIMD match on 119/120. The plot separates answer parity from accuracy: PTQ2 can have only 90.8% agreement with the C reference and still gain accuracy under ANSI/SIMD because some changed answers happen to be correct.

![Board C-kernel confusion matrices for float, PTQ8, PTQ2, and QAT2.](../artifacts/target_6/plots/board_confusion_matrices.png)

These matrices compare class error structure across the four board model builds on the same 120 held-out windows. Float and PTQ8 retain strong class-level performance; PTQ2 loses circle, shake, and tilt cases, while QAT2 recovers much of that loss. QAT2 still has 8 shake errors, so its overall 89.2% should not obscure this class-specific weakness.

![Top-score margin distributions grouped by correct and incorrect board C-kernel predictions.](../artifacts/target_6/plots/score_margin_vs_correctness.png)

Within each model, the chart compares the gap between the top and second score for correct versus incorrect answers. These score margins are model-specific raw units, not calibrated probabilities, so compare the two groups within a panel only. Overlap between groups shows that a large margin is not a guarantee of correctness.

### Supporting data

- Board outputs: [float](../artifacts/target_6/results_float.json), [PTQ8](../artifacts/target_6/results_ptq8.json), [PTQ2](../artifacts/target_6/results_ptq2.json), and [QAT2](../artifacts/target_6/results_qat2.json)
- [Board accuracy CSV](../artifacts/target_6/board_accuracy.csv) and [board preflight/hardware record](../artifacts/target_6/preflight.json)
- [Kernel/reference parity table](../artifacts/target_6/kernel_reference_agreement.csv) and [long-form confusion data](../artifacts/target_6/board_confusion_long.csv)
- [Board runner](../src/run_on_board.py), [model exporter](../src/export_model.py), [serial link](../src/board_link.py), and [ESP32-S3 sketch](../src/doorbell_gesture/doorbell_gesture.ino)

## 6. Analysis

### Prediction → measurement → gap

| Stage | Record |
|---|---|
| Prediction | C-kernel int8 parity 120/120 and float parity at least 119/120. Analyst forecast, not submitted by the team. |
| Measurement | Float, PTQ8, PTQ2, and QAT2 each matched the NumPy C reference on 120/120 windows. |
| Gap | Parity forecasts were met. The hardware accuracy and kernel outcomes differ by model and kernel, especially for PTQ2. |

Float achieved the baseline 114/120. PTQ8 lost one correct prediction (113/120), while QAT2 recovered 38 correct predictions over PTQ2 with the plain C path (107 vs 69). On this split, QAT2 remained seven correct windows below float. Its weakest C-kernel classes were shake (12/20) and circle (17/20); PTQ2 fell to 5/20 circle, 9/20 shake, and 9/20 tilt. The ANSI and SIMD paths raised PTQ2 to 75/120 and QAT2 to 108/120. Their answers differ because ESP-NN applies fixed-point requantization, while the C path uses float32 requantization; they are not parity failures against the C reference.

These results establish deterministic replay parity and performance for this firmware/model build. They do not establish live sensor behavior or generalization beyond the same synthetic held-out split used in the earlier host targets. The saved JSON also contains warm/cold timing by placement for analysis under Targets 7 and 8.

## 7. What we learnt

COM7 exposed the ESP32-S3 as a USB Serial Device. The float, PTQ8, PTQ2, and QAT2 firmware uploads were verified and their board results were saved before changing model headers. Paced 64-byte writes resolved native USB CDC frame truncation. All C-kernel predictions matched the exact NumPy reference, while low-bit ESP-NN requantization changed a small number of top-1 answers and, for PTQ2, improved fixed-split accuracy relative to C.

<!-- PAGEBREAK -->
## Target 6 - Measurer report

Module 3/4: The Doorbell That Reads Your Hand  
Role: Measurer — Rafi Sojan S (proposed rotation; team confirmation pending)

### 1. Aim

Measure board accuracy and C-kernel parity for the float, PTQ8, PTQ2, and QAT2 models on the ordered Team 24 120-window test split.

### 2. Method and measurement basis

The ESP32-S3 appeared as COM7 (USB Serial Device) and reported 240 MHz CPU, 8 MB PSRAM, a 100 × 6 input window, and the requested model identity before each run. Arduino IDE 2.3.6 uploaded each generated model header with ESP32-S3 Dev Module, USB CDC On Boot enabled, OPI PSRAM, and 16 MB flash. `src/run_on_board.py` sent each deterministic int16 window over USB CDC, collected predictions for all available kernels, then measured 200 warm and 100 cold inferences for each supported placement. A separate NumPy implementation of the notebook C reference loaded the same archive and windows; its answers and per-kernel parity counts are preserved in each JSON result. The windows were streamed from the host; no live motion-sensor capture was made.

The initial large serial write was truncated. A diagnostic counted a partial 699-byte receive, and 64-byte writes paced at 5 ms then produced complete frames and valid predictions. The host link now sends frames using that paced pattern.

### 3. Plot-by-plot observations and interpretation

The first panel compares accuracy across model and kernel; the second shows per-class correct C-kernel answers (20 windows per gesture). PTQ8 remained at 113/120 (94.2%) for all three kernels. PTQ2 C reached 69/120 (57.5%), while ANSI and SIMD each reached 75/120 (62.5%). QAT2 C reached 107/120 (89.2%); ANSI and SIMD each reached 108/120 (90.0%). The C predictions matched the NumPy reference on 120/120 windows for all four models.

PTQ2 C was especially weak on circle (5/20), shake (9/20), and tilt (9/20). QAT2 raised those to 17/20, 12/20, and 20/20, respectively. The result suggests QAT2 is the strongest measured 2-bit option on this fixed split, while its shake recall still needs attention.

![ESP32-S3 held-out accuracy by model and kernel, with per-class C-kernel correct counts.](../artifacts/target_6/board_accuracy.png)

The additional plots compare kernel/reference parity, C-kernel confusion matrices across model versions, and within-model score margins for correct versus incorrect cases. The parity chart separates matching from accuracy; the score-margin chart uses raw model-specific score units and should only be compared within each model panel. See the figures and explanations in the [Target 6 report](target_6/target_6.md).

### 4. Prediction → measurement → gap

| Stage | Record |
|---|---|
| Prediction | C-kernel int8 parity 120/120 and float parity at least 119/120. Forecast recorded before measurement; it was not submitted by the team. |
| Measurement | Float, PTQ8, PTQ2, and QAT2 C-kernel outputs each matched the NumPy reference on 120/120 windows. Board accuracies were 95.0%, 94.2%, 57.5%, and 89.2%. |
| Gap | Parity forecasts were met. ANSI/SIMD changed 11 PTQ2 and one QAT2 answer relative to C, and increased their measured accuracy to 62.5% and 90.0%. |

### 5. Measurer's finding

The full board comparison completed for the four requested models. QAT2 recovered 38 correct windows over PTQ2 on the C path and reached 90.0% on the ESP-NN paths. PTQ8 matched across kernels. All model placements succeeded. Raw per-model results, accuracy summary, and the plot are in [artifacts/target_6](../artifacts/target_6).

### 6. Measurement limitations

The 120 windows are deterministic synthetic examples streamed from the host, not physical IMU readings. The same held-out split supports earlier targets, so these measurements are not an independent generalization estimate. Each benchmark used the runner's fixed 200 warm and 100 cold iterations at the current 240 MHz board setting; repeat runs would quantify timing variability. Int8 model archives store one byte per nominal 2-bit weight, so board model size does not reflect packed 2-bit storage. See the [result JSON files](../artifacts/target_6), [accuracy CSV](../artifacts/target_6/board_accuracy.csv), and [audit log](target_6/audit_log.md).

<!-- PAGEBREAK -->
## Target 6 - Skeptic report

Module 3/4: The Doorbell That Reads Your Hand  
Role: Skeptic — R John Niranjan (proposed rotation; team confirmation pending)

### 1. Aim

Check whether the hardware accuracy, archive identity, NumPy parity, and kernel comparisons are supported by saved board evidence.

### 2. Scope of the evidence

Each result JSON records Team 24, model name and bit width, CPU/memory details, board answers, accuracy by kernel, host-reference answers/parity, benchmark rows, and placement errors. The measured board reported float, PTQ8, PTQ2, and QAT2 before their respective runs. All four placement-error maps are empty, and all four host C-reference comparisons match 120/120.

### 3. Plot-by-plot skeptical review

The left panel shows a 95.0% float baseline; PTQ8 at 94.2%; PTQ2 at 57.5% for C and 62.5% for ANSI/SIMD; and QAT2 at 89.2% for C and 90.0% for ANSI/SIMD. The right panel shows PTQ2's largest losses in circle, shake, and tilt. QAT2 improves those class counts, but shake remains 12/20. The plot includes every class at an equal count of 20 examples, which makes those recall comparisons directly readable.

![ESP32-S3 held-out accuracy by model and kernel, with per-class C-kernel correct counts.](../artifacts/target_6/board_accuracy.png)

The saved host-reference checks use the same 120 ordered windows and exported archive as the board. The C path matches exactly for all models. ANSI and SIMD also match each other on all 120 windows; for PTQ2 they differ from C on 11 windows, and for QAT2 on one. These alternate answers are an expected consequence of ESP-NN fixed-point requantization, not a data-order or model-upload mismatch.

The added confusion panels make classwise losses visible but remain based on 20 examples per class. The score-margin plot cannot be used as a calibrated confidence comparison because score magnitudes differ across model versions. The parity chart correctly displays PTQ2's and QAT2's changed answers rather than treating them as serial or export errors.

### 4. Prediction → measurement → gap

| Stage | Record |
|---|---|
| Prediction | C-kernel int8 parity on 120/120; float parity on at least 119/120. |
| Evidence | All four C paths match the NumPy reference on 120/120; each result reports the intended board model. |
| Gap | None for the stated identity and C-reference parity checks. Accuracy remains model- and kernel-dependent, and a synthetic replay does not establish live-sensor performance. |

### 5. Skeptic's finding

The C-kernel board results are supported by the saved ordered answers, host reference, and identity fields. PTQ8 and QAT2 track the float baseline closely on this split. PTQ2's poor C accuracy is supported rather than masked; ANSI/SIMD improve it by 6/120 correct windows but still trail PTQ8 and QAT2 substantially. QAT2's 90.0% is the highest int8 result measured here, but it remains five percentage points below float's 95.0% and has only 12/20 shake examples correct.

### 6. Remaining limitations

- The test set is a fixed synthetic split reused across Targets 2–6; it is not an independent real-sensor test.
- The 2-bit archives are stored in int8 arrays, so the reported 41,048-byte model size is not a packed 2-bit size.
- Timing results are one run per model/configuration at 240 MHz; repeat measurements would quantify run-to-run variation.
- A live MPU6050 capture, field test, and deployment robustness check remain outside this replay measurement.

<!-- PAGEBREAK -->
# Target 7 - Where does the model live?

Module 3/4: The Doorbell That Reads Your Hand

**Plot analyses:** [Measurer report](target_7/measurer.md) · [Skeptic report](target_7/skeptic.md)

## 1. Aim

Measure model weights in flash, internal SRAM, and PSRAM under warm and cold cache conditions; record fits and timings.

## 2. Background

The placement experiment compares flash, internal SRAM, and external PSRAM; warm and cold runs probe cache effects.

## 3. Prediction

No numerical prediction was recorded before the board timing data were collected. The README's placement/kernel prediction clue was reviewed after the results were already available; its retrospective expectation is recorded in [the LLM log](llm_log.md), not presented as a preregistered forecast.

## 4. Method

Loaded the four original Target 6 result JSON files for Team 24. The ESP32-S3 reported 240 MHz CPU, 8 MB PSRAM, and 16 MB flash. The runner measured warm and cold inference at flash, SRAM, and PSRAM placements; each row represents the runner's saved average over its benchmark repetitions. The later Target 9 sweep repeated these placement benchmarks for the remaining seven models. Float supports the C kernel; int8 models also support ANSI and SIMD. Placement errors and available memory were checked in all eleven result files. To follow the README timing clue, I then ran the QAT8 board runner twice consecutively on COM7, saving each pass separately; each pass used 200 warm and 100 cold repetitions.

### Target 7 role actions

| Role | Work carried out |
|---|---|
| Builder | Assembled placement, capacity, and cold/warm comparisons; saved two additional QAT8 runner passes separately. |
| Measurer | Verified all placements succeeded; compared warm/cold averages and memory capacity; calculated paired run-to-run timing differences from both QAT8 result JSONs. |
| Skeptic | Checked settings and units; noted that two back-to-back passes on one model do not establish variation across independent sessions or all models. |
| Scribe | Embedded four plots, interpreted placement and cache relationships, and recorded repeat-run limits and evidence links. Role rotation follows Target 3: Builder Rafi Sojan S, Measurer R John Niranjan, Skeptic Ram Charan Ravulapalli, Scribe Shlok Chaudhary; team confirmation remains pending. |

## 5. Observations

| Model / kernel | Fastest warm placement | Warm latency | Cold latency | SRAM / PSRAM fit |
|---|---|---:|---:|---|
| Float / C | SRAM | 2,241.66 µs | 2,244.18 µs | Yes / Yes |
| PTQ8 / SIMD | SRAM | 753.46 µs | 755.93 µs | Yes / Yes |
| PTQ2 / SIMD | SRAM | 753.45 µs | 756.01 µs | Yes / Yes |
| QAT2 / SIMD | SRAM | 753.40 µs | 755.98 µs | Yes / Yes |

All eleven measured models fit in flash, SRAM, and PSRAM. The largest SRAM free block was 270,324 bytes; the float model used 162,968 bytes plus a 96-byte alignment allowance (60.3% of that block), while each int8 model used 41,048 bytes plus alignment (15.2%). The largest PSRAM block was 7,995,380 bytes. All placement error maps were empty. The table and four detailed plots below show the original Target 6 candidates; the seven added runs confirm the same fit and SRAM speed ordering. Their full rows are in [Target 9 board results](../artifacts/target_9/board).

![Warm inference latency by model, kernel, and memory placement.](../artifacts/target_7/plots/placement_warm_latency.png)

![Cold inference latency by model, kernel, and memory placement.](../artifacts/target_7/plots/placement_cold_latency.png)

SRAM is fastest for every measured model/kernel combination; PSRAM is generally intermediate and flash is slowest. SIMD substantially reduces int8 latency at each placement. These panels compare the same model/kernel across placements and show absolute time in microseconds.

![Percentage change from warm to cold inference for each placement and kernel.](../artifacts/target_7/plots/cold_warm_percentage_change.png)

Across the original and added model runs, cold-minus-warm changes range from -0.06% to +0.34%. The changes are just a few microseconds and overlap the observed min/max ranges; this single session does not support a meaningful cache penalty claim.

The README timing check used two consecutive QAT8 passes with the same held-out windows. Accuracy stayed at 95.83% for C, ANSI, and SIMD, and all three kernels matched the host reference on 120/120 windows in both passes. The largest absolute difference among the 18 paired placement/kernel/warm/cold averages was 0.07 µs (0.0056%); SRAM/SIMD warm latency was 753.45 µs in both. These files capture the repeat evidence: [pass 1](../artifacts/target_9/repeat_1/results_qat8.json) and [pass 2](../artifacts/target_9/repeat_2/results_qat8.json). The near-identical back-to-back averages describe this model and session only; they do not quantify independent-session variability.

![Model footprint relative to the available largest SRAM and PSRAM blocks.](../artifacts/target_7/plots/placement_capacity.png)

All candidates fit the reported SRAM and PSRAM blocks. Float consumes a much larger fraction of SRAM capacity than int8 candidates, while all models use a small fraction of the available PSRAM block. Fit and latency are separate: PSRAM offers much more capacity, but SRAM is faster in these measurements.

### Supporting data

Raw measurements: [four original Target 6 results](../artifacts/target_6), [seven additional Target 9 results](../artifacts/target_9/board), and the two [QAT8 repeat passes](../artifacts/target_9/repeat_1/results_qat8.json) and [pass 2](../artifacts/target_9/repeat_2/results_qat8.json), with [paired timing deltas](../artifacts/target_9/repeat_comparison.csv). Original-candidate summaries: [placement_summary.csv](../artifacts/target_7/placement_summary.csv), [cold_warm_change.csv](../artifacts/target_7/cold_warm_change.csv), and [placement_capacity.csv](../artifacts/target_7/placement_capacity.csv). Plot source and output list: [plot_manifest.json](../artifacts/target_7/plot_manifest.json). Generator: [test_plot.py](../tests/test_plot.py).

## 6. Analysis

### Prediction -> measurement -> gap

| Stage | Record |
|---|---|
| Prediction | No pre-measurement numeric forecast was recorded. |
| Measurement | SRAM was fastest; all eleven fit each placement; cold/warm deltas ranged -0.06% to +0.34%. |
| Gap | A numeric prediction gap cannot be computed. Measurements show little cold/warm difference in this session. |

Latency depends jointly on kernel and placement. SRAM's lower measured latency does not mean it is the only viable location: all candidates fit in flash, SRAM, and PSRAM. The small cold/warm deltas suggest cache state had little effect under this benchmark, but single-run variability and cache-control details limit that interpretation. SRAM offers the best observed speed; PSRAM provides substantially more capacity with a latency cost.

## 7. What we learnt

The available board evidence shows a consistent SRAM speed advantage and adequate capacity for all eleven measured candidates. The float model uses about four times the firmware model bytes of an int8 candidate, but still fits. Two back-to-back QAT8 passes produced nearly identical averages, with at most 0.07 µs difference; independent sessions, other models, and live-sensor workloads are still needed to quantify broader timing variability and application-level memory pressure.

<!-- PAGEBREAK -->
## Target 7 - Measurer report

Module 3/4: The Doorbell That Reads Your Hand  
Role: Measurer — R John Niranjan

### 1. Aim

Measure model weights in flash, internal SRAM, and PSRAM under warm and cold cache conditions; record fits and timings.

### 2. Method and measurement basis

Read the four saved Team 24 ESP32-S3 result JSON files and the later seven-model Target 9 sweep. Benchmarks were captured at 240 MHz for flash, SRAM, and PSRAM; each result contains warm and cold average, minimum, maximum, fit, and memory-capacity fields. To follow the README timing clue, I also triggered two consecutive QAT8 runner passes on COM7, each with 200 warm and 100 cold repetitions, and compared their saved JSON measurements.

### 3. Plot-by-plot observations and interpretation

The original four-model warm/cold and capacity plots show SRAM fastest, small cold/warm deltas, and every placement fitting. The seven Target 9 runs confirm all eleven versions fit and SRAM remains fastest; across the full sweep, cold-minus-warm ranged from -0.06% to +0.34%. Float uses 60.3% of the largest reported SRAM block after alignment; int8 candidates use 15.2%. Two back-to-back QAT8 passes both measured 95.83% accuracy and exact 120/120 host-reference matches for each kernel. The largest paired latency-average difference was 0.07 µs (0.0056%) across 18 cells; SRAM/SIMD warm averaged 753.45 µs in both. See the figures in the [Target 7 report](target_7/target_7.md), original [Target 9 board results](../artifacts/target_9/board), the [repeat JSONs](../artifacts/target_9/repeat_1/results_qat8.json) and [second pass](../artifacts/target_9/repeat_2/results_qat8.json), and [timing deltas](../artifacts/target_9/repeat_comparison.csv).

### 4. Prediction → measurement → gap

| Stage | Record |
|---|---|
| Prediction | No numerical prediction recorded before the existing board run. |
| Measurement | All eleven placements succeeded; SRAM was fastest; cold/warm delta was -0.06–+0.34%. |
| Gap | No pre-run numeric gap is available. |

### 5. Measurer's finding

SRAM provides the lowest measured latency while all candidates also fit in flash and PSRAM. The two QAT8 repeat passes were nearly identical, but they were back-to-back runs of a single model and do not establish timing variation across sessions or candidates.

### 6. Measurement limitations

Only one board session is represented, with two back-to-back timing passes for QAT8 only; independent-session variation remains unmeasured. Small cold/warm differences may be within timing variation. The run measures model placement and inference, not total application memory contention. Source rows are in [placement_summary.csv](../artifacts/target_7/placement_summary.csv), original [Target 6 results](../artifacts/target_6), [additional Target 9 results](../artifacts/target_9/board), and the [QAT8 repeat files](../artifacts/target_9/repeat_1/results_qat8.json) and [second pass](../artifacts/target_9/repeat_2/results_qat8.json). No physical sensor stream was used.

<!-- PAGEBREAK -->
## Target 7 - Skeptic report

Module 3/4: The Doorbell That Reads Your Hand  
Role: Skeptic — Ram Charan Ravulapalli

### 1. Aim

Review whether the target's evidence supports its claims and identify missing checks.

### 2. Scope of the evidence

The placement experiment compares flash, internal SRAM, and external PSRAM; warm and cold runs probe cache effects.

### 3. Plot-by-plot skeptical review

The four original Target 7 plots were checked against the saved benchmark/capacity CSVs and Target 6 result JSONs. The seven Target 9 model results confirm the same placement fit and SRAM speed ordering across all eleven. Cold-minus-warm changes range from -0.06% to +0.34%; that is too small in one session to establish a reliable cache effect. Two consecutive QAT8 passes differed by at most 0.07 µs across the 18 paired timing averages, but both came from one board session. Capacity percentages use the board-reported largest free blocks, not nominal total memory.

### 4. Prediction → measurement → gap

| Stage | Record |
|---|---|
| Prediction | No pre-run numerical forecast was recorded. |
| Evidence | All eleven fit error maps are empty; SRAM is fastest; cold/warm changes are small. |
| Gap | There is no registered forecast to evaluate. |

### 5. Skeptic's finding

The saved evidence supports fit and relative latency claims for this board configuration. The two QAT8 passes show highly stable averages back-to-back, but do not support a general claim that timing variation is negligible or that cache state has no effect across sessions, models, or firmware builds.

### 6. Unresolved checks

- Repeat across independent sessions and additional models to estimate variability beyond two back-to-back QAT8 passes.
- Measure total application memory if sensor, serial, and inference buffers will coexist.
- Recheck fit and speed after changing firmware, clock, or board configuration.

<!-- PAGEBREAK -->
# Target 8 - Faster maths

Module 3/4: The Doorbell That Reads Your Hand

**Plot analyses:** [Measurer report](target_8/measurer.md) · [Skeptic report](target_8/skeptic.md)

## 1. Aim

Compare the c, ansi, and simd kernels for int8 models, including timing and answer agreement.

## 2. Background

The board offers a plain C kernel and ESP-NN portable C/S3 SIMD kernels for int8 hidden layers.

## 3. Prediction

No numerical speed or answer-agreement prediction was recorded before the board measurements. The saved Target 6 board run supplies the evidence; this report does not treat a retrospective expectation as a pre-run prediction.

## 4. Method

Analyzed the original Target 6 results for PTQ8, PTQ2, and QAT2, then included the Target 9 board sweep for the other seven int8 candidates. All ten quantized models were run through the C, ESP-NN ANSI, and ESP-NN SIMD paths at flash, SRAM, and PSRAM, using the same 120 held-out windows for accuracy and host-reference agreement. Speed-up is C latency divided by the corresponding ANSI or SIMD latency at the same model and placement. Float is excluded because its board path is C-only.

### Target 8 role actions

| Role | Work carried out |
|---|---|
| Builder | Assembled kernel speed, accuracy, and host-reference comparisons from saved board measurements. |
| Measurer | Verified warm latency and answer counts for C/ANSI/SIMD at each supported placement. |
| Skeptic | Separated parity against the C reference from test accuracy and reviewed fixed-point requantization as the source of changed answers. |
| Scribe | Embedded comparison plots, explained speed/answer relationships, and recorded the fixed-split limits. Role rotation follows Target 4: Builder R John Niranjan, Measurer Ram Charan Ravulapalli, Skeptic Shlok Chaudhary, Scribe Rafi Sojan S; team confirmation remains pending. |

## 5. Observations

| Model | C accuracy | ANSI accuracy | SIMD accuracy | ANSI/SIMD vs C reference |
|---|---:|---:|---:|---:|
| PTQ8 | 113/120 (94.2%) | 113/120 (94.2%) | 113/120 (94.2%) | 120/120 each |
| PTQ2 | 69/120 (57.5%) | 75/120 (62.5%) | 75/120 (62.5%) | 109/120 each |
| QAT2 | 107/120 (89.2%) | 108/120 (90.0%) | 108/120 (90.0%) | 119/120 each |

ANSI and SIMD agreed with one another on all 120 windows for each of the original three models. At warm settings, ANSI speed-up over C was about 1.36× in flash, 1.46× in SRAM, and 1.38× in PSRAM. SIMD speed-up was about 1.86×, 4.33×, and 2.96×, respectively.

Across all ten int8 versions, SRAM/SIMD was the fastest measured setting at 753.38–753.46 µs. PTQ6 and QAT8 matched the host reference across kernels; PTQ4, PTQ3, PTQ2, QAT3, and QAT2 had one or more ANSI/SIMD answer changes. The [Target 9 table](target_9/target_9.md) compares all kernel accuracies and parity counts.

![Warm inference speed-up of ANSI and SIMD relative to C by placement.](../artifacts/target_8/plots/kernel_speedups.png)

SIMD is fastest at every measured placement. Its relative benefit is largest in SRAM, where the int8 SIMD path takes about 0.753 ms versus about 3.26 ms for C. The speed-up compares kernels at the same placement; it does not compare memory placements to one another.

![Kernel accuracy and agreement with the host C reference by model.](../artifacts/target_8/plots/kernel_accuracy_and_agreement.png)

PTQ8 preserves both accuracy and host-reference answers across kernels. PTQ2 ANSI/SIMD change 11 C-reference answers and gain six correct predictions on this split; QAT2 changes one and gains one correct prediction. Matching ANSI and SIMD outputs do not imply matching C answers, because the ESP-NN fixed-point multiplier/shift and rounding path differs from C's float32 requantization.

### Supporting data

The original four results are in [Target 6](../artifacts/target_6); the seven additional models are in [Target 9 board results](../artifacts/target_9/board). The detailed plots and CSV under Target 8 show the original PTQ8/PTQ2/QAT2 comparison; the [Target 9 CSV](../artifacts/target_9/deployment_comparison.csv) includes all models. Plot list and inputs are in [plot_manifest.json](../artifacts/target_8/plot_manifest.json). Generator: [test_plot.py](../tests/test_plot.py).

## 6. Analysis

### Prediction -> measurement -> gap

| Stage | Record |
|---|---|
| Prediction | No pre-measurement numerical forecast was recorded. |
| Measurement | SIMD was fastest at all placements; PTQ8 retained exact answers; PTQ2 and QAT2 changed 11 and one answer against C. |
| Gap | A numerical prediction gap cannot be computed. Measured speed and answer changes are recorded above. |

The latency comparison shows SIMD's speed advantage; the answer comparison shows that speed does not guarantee identical arithmetic. PTQ8, PTQ6, and QAT8 preserve all answers across their available kernels, while several lower-bit models produce changed answers under ESP-NN. Those changes can raise or lower accuracy on this held-out split, and the direction may not persist on new data. Host-reference agreement, board accuracy, and runtime are distinct measures and should remain separate in the verdict.

## 7. What we learnt

The S3 SIMD kernel offers the highest measured speed-up, especially with SRAM placement. Across all eleven board-tested models, QAT8/SRAM/SIMD is the strongest measured configuration at 95.8% accuracy, 753.38 µs, and exact host-reference parity. Timing was collected in one board session, and answer comparisons use the same synthetic held-out windows, so repeat timing runs and real sensor data remain necessary.

<!-- PAGEBREAK -->
## Target 8 - Measurer report

Module 3/4: The Doorbell That Reads Your Hand  
Role: Measurer — Ram Charan Ravulapalli (proposed rotation; team confirmation pending)

### 1. Aim

Compare the c, ansi, and simd kernels for int8 models, including timing and answer agreement.

### 2. Method and measurement basis

Analyzed saved ESP32-S3 results for PTQ8, PTQ2, and QAT2 at 240 MHz. Warm latency was compared at matching model and placement; speed-up is C latency divided by ANSI or SIMD latency. The same 120-window Team 24 held-out split supplied board accuracy and host-reference comparison.

### 3. Plot-by-plot observations and interpretation

SIMD was fastest for all ten int8 variants at each placement. Across the full sweep, SRAM/SIMD latencies ranged from 753.38 to 753.46 µs. The original three-model comparison found ANSI speed-ups of about 1.36× flash, 1.46× SRAM, 1.38× PSRAM; SIMD speed-ups were about 1.86×, 4.33×, and 2.96×. The expanded board accuracy and parity counts are in the [Target 9 table](target_9/target_9.md); the original comparison plots are embedded in the [Target 8 report](target_8/target_8.md).

### 4. Prediction → measurement → gap

| Stage | Record |
|---|---|
| Prediction | No pre-measurement numeric speed or parity prediction was recorded. |
| Measurement | SIMD fastest; PTQ8 unchanged; PTQ2 changed 11 and QAT2 one answer relative to C. |
| Gap | No registered forecast gap; measured outcomes are recorded above. |

### 5. Measurer's finding

SRAM/SIMD gives the fastest observed int8 inference. Speed and reference parity are separate: low-bit ESP-NN kernels change answers, with small accuracy gains on this fixed split.

### 6. Measurement limitations

The timing is from one board session, and the accuracy changes are evaluated on the same synthetic split used by earlier targets. The per-placement source is in [Target 6 JSON results](../artifacts/target_6); speedups are summarized in [kernel_summary.csv](../artifacts/target_8/kernel_summary.csv).

<!-- PAGEBREAK -->
## Target 8 - Skeptic report

Module 3/4: The Doorbell That Reads Your Hand  
Role: Skeptic — Shlok Chaudhary (proposed rotation; team confirmation pending)

### 1. Aim

Review whether the target's evidence supports its claims and identify missing checks.

### 2. Scope of the evidence

The board offers a plain C kernel and ESP-NN portable C/S3 SIMD kernels for int8 hidden layers.

### 3. Plot-by-plot skeptical review

The original speed-up plot agrees with the saved per-model warm timings, and its accuracy/parity plot agrees with the board JSON. The expanded Target 9 run shows exact parity across kernels for PTQ6 and QAT8; ANSI/SIMD parity is lower for PTQ4, PTQ3, PTQ2, QAT3, and QAT2. ESP-NN fixed-point requantization differs from the C float32 path, so parity is not an accuracy metric. See the full per-kernel data in the [Target 9 report](target_9/target_9.md).

### 4. Prediction → measurement → gap

| Stage | Record |
|---|---|
| Prediction | No numerical pre-run forecast was recorded. |
| Evidence | SIMD has the lowest latency; PTQ2 and QAT2 differ from the C reference despite faster execution. |
| Gap | There is no registered forecast to evaluate. |

### 5. Skeptic's finding

The speed advantage is supported for this board build. Accuracy gains for PTQ2/QAT2 are outcomes on the reused synthetic split and should not be generalized; the changed answers may be worse on new examples.

### 6. Unresolved checks

- Repeat measurements before claiming stable speed-up magnitudes.
- Evaluate changed kernel answers on a fresh held-out set and real sensor windows.
- Preserve the distinction between board/C parity, kernel-to-kernel agreement, and classification accuracy.

<!-- PAGEBREAK -->
# Target 9 - The verdict

Module 3/4: The Doorbell That Reads Your Hand

**Plot analyses:** [Measurer report](target_9/measurer.md) · [Skeptic report](target_9/skeptic.md)

## 1. Aim

Create a measured size/speed/accuracy table and plot, then justify the model, placement, and kernel to ship.

## 2. Background

The final choice should trade accuracy, stored size, inference time, memory placement, and kernel using measured board results.

## 3. Prediction

No numerical deployment choice was registered before the available results were reviewed. The recommendation below is an evidence-based synthesis, not a forecast made before measurement.

## 4. Method

Joined the saved host results for all 11 float/PTQ/QAT variants with the original four Target 6 runs and seven new ESP32-S3 runs. For each model, exported its archive to the firmware header, compiled and verified an upload over COM7 with USB CDC, OPI PSRAM, 16 MB flash, and 240 MHz settings, then ran the same 120 held-out Team 24 windows through C and available ESP-NN kernels. Each run benchmarked 200 warm and 100 cold inferences across flash, SRAM, and PSRAM. The comparison uses actual archive and firmware bytes, host and board accuracy, host-reference parity, and fastest measured warm latency. Raw results and compile/upload logs are saved under `artifacts/target_9/`.

### Target 9 role actions

| Role | Work carried out |
|---|---|
| Builder | Exported, compiled, and uploaded the seven remaining model variants; ran board accuracy/parity and placement/kernel benchmarks; extended the comparison plot and table to all 11 candidates. |
| Measurer | Verified all board-reported model identities, recorded C/ANSI/SIMD accuracy and host-reference counts, and checked fastest warm latencies against each JSON result. |
| Skeptic | Compared the full board sweep with host scores, flagged PTQ3/PTQ4/QAT3 kernel-reference mismatches, and reviewed fixed-split, storage, and timing limits. |
| Scribe | Updated the verdict, role reviews, README status, project report, commitment memo, and audit trail with the measured result. Role rotation follows Target 5: Builder Ram Charan Ravulapalli, Measurer Shlok Chaudhary, Skeptic Rafi Sojan S, Scribe R John Niranjan; team confirmation remains pending. |

## 5. Observations

Each int8 archive is 45,296 bytes and each int8 firmware model is 41,048 bytes, regardless of nominal weight width. The table lists the board accuracy for all available kernels and the fastest warm setting per model. Host-reference columns show matches out of 120 for C/ANSI/SIMD.

| Model | Host accuracy | NPZ / firmware bytes | Board accuracy C / ANSI / SIMD | Fastest setting: accuracy / latency | Host-reference matches C / ANSI / SIMD |
|---|---:|---:|---:|---:|---:|
| Float | 95.0% | 165,446 / 162,968 | 95.0 / — / —% | SRAM / C: 95.0% / 2,241.66 µs | 120 / — / — |
| PTQ8 | 94.2% | 45,296 / 41,048 | 94.2 / 94.2 / 94.2% | SRAM / SIMD: 94.2% / 753.46 µs | 120 / 120 / 120 |
| PTQ6 | 95.0% | 45,296 / 41,048 | 95.0 / 95.0 / 95.0% | SRAM / SIMD: 95.0% / 753.39 µs | 120 / 120 / 120 |
| PTQ4 | 91.7% | 45,296 / 41,048 | 91.7 / 91.7 / 91.7% | SRAM / SIMD: 91.7% / 753.42 µs | 120 / 119 / 119 |
| PTQ3 | 93.3% | 45,296 / 41,048 | 93.3 / 91.7 / 91.7% | SRAM / SIMD: 91.7% / 753.40 µs | 120 / 118 / 118 |
| PTQ2 | 57.5% | 45,296 / 41,048 | 57.5 / 62.5 / 62.5% | SRAM / SIMD: 62.5% / 753.45 µs | 120 / 109 / 109 |
| QAT8 | 95.8% | 45,296 / 41,048 | 95.8 / 95.8 / 95.8% | SRAM / SIMD: 95.8% / 753.38 µs | 120 / 120 / 120 |
| QAT6 | 95.0% | 45,296 / 41,048 | 95.0 / 95.0 / 95.0% | SRAM / SIMD: 95.0% / 753.42 µs | 120 / 120 / 120 |
| QAT4 | 94.2% | 45,296 / 41,048 | 94.2 / 94.2 / 94.2% | SRAM / SIMD: 94.2% / 753.39 µs | 120 / 120 / 120 |
| QAT3 | 95.8% | 45,296 / 41,048 | 95.8 / 95.0 / 95.0% | SRAM / SIMD: 95.0% / 753.38 µs | 120 / 119 / 119 |
| QAT2 | 89.2% | 45,296 / 41,048 | 89.2 / 90.0 / 90.0% | SRAM / SIMD: 90.0% / 753.40 µs | 120 / 119 / 119 |

![Host accuracy and archive size for all 11 saved models, with board latency, board accuracy, and firmware size for all 11 measured versions.](../artifacts/target_9/plots/deployment_tradeoffs.png)

The left panel compares host accuracy; the center compares actual NPZ archive size; the right lists every model's fastest measured warm board latency, colors the markers by board accuracy, and scales marker area by firmware bytes. QAT8 and QAT3 tie for highest host accuracy at 95.8%, but QAT8 retains 95.8% on all board kernels while QAT3's ANSI/SIMD paths score 95.0%. PTQ3 also loses 1.6 percentage points on ANSI/SIMD relative to its C path. The full kernel-specific values and parity counts are in the CSV.

The recommendation is **QAT8 in SRAM with the SIMD kernel**: 115/120 (95.8%) board accuracy on every kernel, 120/120 agreement with the host C reference, 41,048 firmware model bytes, and 753.38 µs warm inference. It is one correct window above float, about four times smaller in firmware model bytes, and about three times faster at the measured settings. QAT3 reaches the same C-path accuracy but its fastest SIMD path is 95.0% and its host-reference agreement is 119/120. This is the strongest measured option on the fixed split, not proof of better real-world generalization.

### Supporting data

Unified measurements: [deployment_comparison.csv](../artifacts/target_9/deployment_comparison.csv), [all seven new board result JSONs](../artifacts/target_9/board), [compile/upload and runner logs](../artifacts/target_9/logs), original [Target 6 results](../artifacts/target_6), and [plot manifest](../artifacts/target_9/plot_manifest.json). Plot generator: [test_plot.py](../tests/test_plot.py).

## 6. Analysis

### Prediction -> measurement -> gap

| Stage | Record |
|---|---|
| Prediction | No pre-review numerical recommendation was recorded. |
| Measurement | QAT8/SRAM/SIMD measured 95.8% at 753.38 µs and 41,048 firmware bytes; float/SRAM/C measured 95.0% at 2,241.66 µs and 162,968 bytes. |
| Gap | No forecast gap can be calculated. QAT8 is one window more accurate on this fixed split, about 4× smaller in firmware model bytes, and about 3× faster than float. |

QAT8 is the strongest of all eleven board-measured versions at the fastest measured setting. It leads with 115/120 correct, has exact host-reference parity across kernels, and shares the same int8 firmware size and sub-millisecond SRAM/SIMD latency as the other quantized variants. QAT3 ties its C-path accuracy, but not its fastest-kernel accuracy or parity. All nominal widths still occupy the same int8-container size. Because the candidates were compared on a reused synthetic split, the ranking does not establish which model generalizes best to live gestures or a new sensor placement.

## 7. What we learnt

The full board sweep changes the recommendation from PTQ8 to QAT8 in SRAM with SIMD. All eleven versions were uploaded and measured with the same board configuration, and QAT8 retained its top host score on hardware. The verdict is complete for the supplied synthetic data and board configuration; repeat measurements and independent physical-sensor evaluation are still needed before field deployment.

<!-- PAGEBREAK -->
## Target 9 - Measurer report

Module 3/4: The Doorbell That Reads Your Hand  
Role: Measurer — Shlok Chaudhary (proposed rotation; team confirmation pending)

### 1. Aim

Create a measured size/speed/accuracy table and plot, then justify the model, placement, and kernel to ship.

### 2. Method and measurement basis

Measured the seven additional candidates after rechecking the original four Target 6 runs. Each of the eleven board result files records board identity, all available kernel accuracies, host-reference counts, placement results, and 200-warm/100-cold timing summaries for each supported placement and kernel. The comparison table and plot join those results with host accuracy and NPZ archive size; fastest warm latency is selected per model. The new uploads used the ESP32-S3 at 240 MHz with OPI PSRAM and USB CDC on COM7.

### 3. Plot-by-plot observations and interpretation

Every PTQ/QAT variant's NPZ archive is 45,296 bytes and firmware model is 41,048 bytes; the float archive/firmware model are 165,446/162,968 bytes. QAT8/SRAM/SIMD leads with 95.8% (115/120), exact 120/120 host-reference agreement, and 753.38 µs. Float/SRAM/C is 95.0% (114/120) at 2,241.66 µs. All quantized variants are fastest at SRAM/SIMD, with latency between 753.38 and 753.46 µs. Kernel accuracies and host-reference counts are tabulated in the [Target 9 report](target_9/target_9.md) and [CSV](../artifacts/target_9/deployment_comparison.csv).

### 4. Prediction → measurement → gap

| Stage | Record |
|---|---|
| Prediction | No pre-review numerical recommendation was recorded. |
| Measurement | QAT8/SRAM/SIMD: 95.8%, 41,048 bytes, 753.38 µs; Float/SRAM/C: 95.0%, 162,968 bytes, 2,241.66 µs. |
| Gap | No forecast gap is available. QAT8 gains one correct window on this split with about 4× smaller firmware weights and 3× lower latency. |

### 5. Measurer's finding

QAT8/SRAM/SIMD is the strongest measured size/latency/accuracy option across all eleven candidates. It preserves the highest host score on every board kernel and has exact host-reference agreement. QAT3 ties its C accuracy but reaches 95.0% on SIMD; float is larger and slower while scoring 0.8 percentage points lower on this split.

### 6. Measurement limitations

All eleven versions were measured in one board session on the same synthetic split; this does not estimate independent real-world performance or timing variance. Results for the seven additional variants, compile/upload transcripts, and runner logs are under [artifacts/target_9](../artifacts/target_9); the original four are in [Target 6 artifacts](../artifacts/target_6).

<!-- PAGEBREAK -->
## Target 9 - Skeptic report

Module 3/4: The Doorbell That Reads Your Hand  
Role: Skeptic — Rafi Sojan S (proposed rotation; team confirmation pending)

### 1. Aim

Review whether the target's evidence supports its claims and identify missing checks.

### 2. Scope of the evidence

The final choice should trade accuracy, stored size, inference time, memory placement, and kernel using measured board results.

### 3. Plot-by-plot skeptical review

The unified plot/CSV now include all eleven board-tested versions. Every board-reported model identity was checked against the exported version; the C path matches the host C reference on 120/120 windows for all eleven. ANSI/SIMD parity is lower for PTQ4 (119), PTQ3 (118), PTQ2 (109), QAT3 (119), and QAT2 (119); the corresponding kernels can change top-1 predictions and accuracy. The archive/firmware byte difference must not be interpreted as sub-byte packing: all nominal int8, 6-, 4-, 3-, and 2-bit variants use the same 45,296-byte NPZ and 41,048-byte firmware model.

### 4. Prediction → measurement → gap

| Stage | Record |
|---|---|
| Prediction | No pre-review numerical verdict was recorded. |
| Evidence | QAT8/SRAM/SIMD reached 115/120 and 753.38 µs at 41,048 bytes; float reached 114/120 at 2,241.66 µs and 162,968 bytes. |
| Gap | No pre-registered verdict exists. The measured recommendation is for the fixed synthetic split and this board configuration. |

### 5. Skeptic's finding

QAT8 is the best measured option on this split: its 115 correct windows are one more than float and its fastest kernel matches the reference exactly. That is a one-window difference, not evidence of a robust superiority. The same held-out set was used to train, compare, and select models, which creates selection bias. Board C-reference parity is exact, but ANSI/SIMD change some predictions for low-bit variants; the parity reduction and score increase do not guarantee better behavior on new data.

### 6. Unresolved checks

- Repeat board timings to quantify session-to-session variability.
- Evaluate QAT8 and the alternatives on a new held-out seed and physical IMU recordings before field deployment.
- Test packed sub-byte storage only after implementing and verifying the format end to end.

<!-- PAGEBREAK -->
# Project-wide summary, commitments, and LLM log

<!-- PAGEBREAK -->
# Target Report - The Doorbell That Reads Your Hand

Module 3/4: The Doorbell That Reads Your Hand

**Target reports:** [Target 1](target_1/target_1.md) · [Target 2](target_2/target_2.md) · [Target 3](target_3/target_3.md) · [Target 4](target_4/target_4.md) · [Target 5](target_5/target_5.md) · [Target 6](target_6/target_6.md) · [Target 7](target_7/target_7.md) · [Target 8](target_8/target_8.md) · [Target 9](target_9/target_9.md)

## 1. Aim

Complete the nine motion-gesture targets: inspect the sensor data, train a float baseline, implement and compare quantization methods, measure all eleven saved model versions on the ESP32-S3, compare placement and kernel effects, and make an evidence-based deployment recommendation.

## 2. Background

The current attached README is a Module 2 audio-acquisition assignment; this repository is the Module 3/4 motion-gesture project. Its audio missions, measurements, and board protocol do not apply here. The Team 24 threshold-analysis repository supplies the documentation model: numbered mission reports, separate Measurer and Skeptic reports, role-action tables, supporting plots/data, and audit logs. Its audio results are not reused.

Role assignments and any rotation are recorded in [commitment_memo.md](commitment_memo.md).

## 3. Prediction

Target 1 has no advance prediction recorded. Target 2 had a pre-run forecast of at least 95.0%, recorded before training but not submitted by the team. Targets 3–5 have separate pre-run analyst forecasts in their reports; none was submitted by the team. Target 6's board-parity forecast is recorded before hardware measurement. Targets 7–9 did not have numerical forecasts recorded before the available measurements; no retrospective forecast is presented as preregistered.

## 4. Method

Each target has a numbered `target_N.md` record with the reference report structure, linked `measurer.md` and `skeptic.md`, plus `plots/`, `data/`, and `audit_log.md`. Generated files live in the repository-level `artifacts/` folder, grouped by target; reusable model archives live in `artifacts/models/`.

### Project role actions

| Role | Work carried out |
|---|---|
| Builder | Created the target documentation structure, implemented the quantisation and QAT work, exported and uploaded the four Target 6 models, and fixed USB CDC frame pacing. |
| Measurer | Recorded sensor/window facts, host and board accuracy, host-board parity, per-class results, model sizes, and placement/kernel timings. |
| Skeptic | Reviewed calibration, arithmetic, prediction changes, QAT recovery/STE limits, split reuse, board identity, kernel differences, and storage claims. |
| Scribe | Organized the reports, embedded and interpreted target plots, updated board evidence and project status, and maintained the audit trail. |

## 5. Observations

| Target | Status | Evidence |
|---|---|---|
| 1. The sensor | Complete | Original gesture traces plus four cross-class motion, channel, RMS, and correlation comparisons across 600 synthetic training windows. |
| 2. The float model | Complete | 95.0% (114/120); confusion/recall and parameter-breakdown plots; 40,742 parameters. [Model](../artifacts/models/model_float.npz) and [metrics](../artifacts/target_2/float_baseline_metrics.json). |
| 3. Your quantiser | Complete with one documented answer change | 8-bit: 113/120 (94.2%); float top-1 agreement 119/120; [summary](../artifacts/target_3/quantization_summary.json). |
| 4. How low can you go? | Complete | PTQ 8/6/4/3/2-bit accuracy: 94.2/95.0/91.7/93.3/57.5%; [results](../artifacts/target_4/ptq_results.csv), [plot](../artifacts/target_4/ptq_accuracy.svg). |
| 5. The rescue | Complete on host | QAT2 reached 107/120 (89.2%), up from PTQ2's 69/120; accuracy/agreement/storage, classwise-gain, and confusion plots are in [artifacts](../artifacts/target_5). |
| 6. Onto the board | Complete | Float/PTQ8/PTQ2/QAT2 C outputs matched the NumPy reference 120/120; board accuracy, parity, confusion, and score-margin plots are in [artifacts](../artifacts/target_6). |
| 7. Where does the model live? | Complete | All eleven models fit in the tested placements; SRAM was fastest; cold/warm deltas ranged -0.06% to +0.34%. See [placement plots and summary](../artifacts/target_7). |
| 8. Faster maths | Complete | SIMD was fastest for all int8 models; kernel speed, accuracy, and reference parity are compared in [kernel plots](../artifacts/target_8). |
| 9. The verdict | Complete for the measured synthetic-data scope | All eleven models have board results. QAT8/SRAM/SIMD leads at 95.8%, 753.38 µs, and 41,048 firmware bytes. See [the comparison](../artifacts/target_9). |

Target 1's trace view uses one synthetic window per gesture; its added summary plots use 100 training windows per class. Target 2's float MLP reached 95.0% on 114 of 120 held-out windows and has 40,742 parameters. Targets 3–6 use the same synthetic split. Target 6 established board replay accuracy/parity and captured placement/kernel timing data; it did not use a live IMU. The project-wide generator produces 32 figures from saved synthetic data and board outputs; three existing comparisons (Target 1 traces, Target 5 PTQ/QAT accuracy, and Target 6 board accuracy) are retained as well.

### Supporting data

Target 1: [original traces](../artifacts/target_1/gestures.png), [four class-comparison figures](../artifacts/target_1/plots), and [window features](../artifacts/target_1/window_features.csv). Target 2: [confusion/recall and parameter plots](../artifacts/target_2/plots), [model](../artifacts/models/model_float.npz), and [metrics](../artifacts/target_2/float_baseline_metrics.json). Targets 3/4: [quantisation evidence](../artifacts/target_3), [PTQ results](../artifacts/target_4), and [plot generator with evidence checks](../tests/test_plot.py). Target 5: [QAT results and plots](../artifacts/target_5), [QAT8 archive](../artifacts/models/model_qat8.npz). Target 6: [preflight](../artifacts/target_6/preflight.json), [original four board results and plots](../artifacts/target_6). Targets 7/8: [placement summaries/plots](../artifacts/target_7) and [kernel summaries/plots](../artifacts/target_8). Target 9: [all eleven board result files, comparison data, logs, and plots](../artifacts/target_9). Rebuild all target plots with [tests/test_plot.py](../tests/test_plot.py).

## 6. Analysis

### Prediction -> measurement -> gap

| Target | Prediction | Measurement | Gap |
|---|---|---|---|
| 1 | Not recorded before plotting. | Qualitative traces generated and inspected. | No pre-registered prediction gap can be calculated. |
| 2 | At least 95.0% (at least 114/120). | 114/120 = 95.0%. | Threshold met exactly; six errors. |
| 3 | At least 95% accuracy and at least 95% float answer agreement. | 94.2% accuracy; 99.2% answer agreement. | Accuracy missed by 0.8 percentage points; agreement threshold met. |
| 4 | Accuracy floors of 95%, 90%, 80%, 60%, and 30% from 8-bit through 2-bit; expect an overall decline at lower bits. | 94.2%, 95.0%, 91.7%, 93.3%, and 57.5%. | 8-bit floor missed; others met; measured curve is non-monotonic. |
| 5 | Analyst thresholds: QAT 95/95/90/85/70% from 8 to 2 bits; QAT2 at least +10 pp over PTQ2. | 95.8/95.0/94.2/95.8/89.2%; QAT2 gained 31.7 pp. | All forecast floors were met; the forecast was not submitted by the team. |
| 6 | C-kernel int8 parity 120/120 and float parity at least 119/120. Analyst forecast, not submitted by the team. | All four models matched the NumPy C reference on 120/120; accuracy was 95.0/94.2/57.5/89.2% for float/PTQ8/PTQ2/QAT2. | Parity forecast met; kernel accuracy differs for PTQ2 and QAT2. |
| 7 | No numerical prediction recorded before the saved board run. | All four models fit; SRAM fastest; warm/cold delta 0.00–0.34%. | No numeric gap; small differences may be benchmark variation. |
| 8 | No numerical prediction recorded before the saved board run. | SIMD fastest; PTQ8 exact across kernels; PTQ2/QAT2 changed 11/1 answers vs C. | No numeric gap; latency and prediction parity are separate outcomes. |
| 9 | No pre-review numerical verdict recorded. | QAT8/SRAM/SIMD: 95.8%, 41,048 bytes, 753.38 µs; float: 95.0%, 162,968 bytes, 2,241.66 µs. | All eleven were measured; one-window lead is specific to the reused synthetic split. |

The report follows the reference repository's evidence style: link the data/plot, state settings and units, separate observation from interpretation, and preserve limitations in the Skeptic report and audit log. The plots represent available synthetic training/test data and one ESP32-S3 measurement session with eleven model uploads; no live MPU6050 data were captured.

## 7. What we learnt

The Target 1 trace examples support qualitative descriptions only; its added summary plots expose generated class variation but do not establish physical sensor behavior. Targets 2–9 provide host and board replay evidence on the same synthetic split. The full board sweep supports QAT8/SRAM/SIMD as the strongest measured configuration, but its 115/120 result is only one correct window above float and is not independent real-world validation. No live IMU capture was made.

## 8. LLM log

Project-wide prompts, response summaries, and verification notes are in [`llm_log.md`](llm_log.md). Target-specific use is noted in the applicable target report. Check claims against project outputs.

<!-- PAGEBREAK -->
# Client Commitment Memo — The Doorbell That Reads Your Hand

**To:** Team 24 and the course instructor  
**Subject:** Gesture-recognition targets, evidence, team commitments, and next gates  
**Status:** Targets 1–9 have reports and saved evidence. The Target 9 board sweep measured all eleven model variants and selected QAT8/SRAM/SIMD as the strongest result on the supplied synthetic split. The GitHub-hosted workflow run, independent physical-sensor evaluation, and final review remain pending.

This memo records the team's project commitments alongside the evidence gathered for Targets 1–9. Target 1 characterizes the supplied synthetic sensor signals. Target 2 establishes the float model's held-out baseline. Targets 3 and 4 compare integer-weight post-training quantisation with int32 accumulation at several weight widths on the same held-out split; Target 5 compares QAT with those PTQ models. Target 6 measures float, PTQ8, PTQ2, and QAT2 on the ESP32-S3 using streamed synthetic windows. Targets 7 and 8 analyze placement and kernel effects. Target 9 measures the remaining seven models and compares all eleven candidates. QAT8/SRAM/SIMD reached 115/120 at 753.38 µs with 41,048 firmware model bytes and exact host-reference parity. The repeated synthetic split does not establish physical-sensor performance or generalization to new data.

### Project and team

Team 24, named Quatro, is completing AI255TBD Edge AI Assignments 3 and 4. The project recognizes six gestures from six-axis accelerometer and gyroscope windows sampled at 50 Hz, then evaluates a compact neural network for ESP32-S3 deployment. The submission deadline is 13 December 2026 at 11:59 PM.

The shared commitments are to keep the notebook, model files, board results, and reports consistent with Team 24 and the measured model version; store generated plots, models, metrics, and board results under `artifacts/`; record predictions before measurement; preserve settings, results, and unexpected outcomes; review the final plots, explanations, video, and repository; and run the repository workflow checks before submission.

### Target 1 — sensor characterization

The supplied deterministic dataset contains synthetic two-second IMU windows sampled at 50 Hz, with 100 samples and six channels per window. One training window from each of the six gesture classes was plotted. Accelerometer values were converted using 8,192 counts/g and gyroscope values using 65.5 counts/(degree/s). The six-panel chart is available at [gestures.png](../artifacts/target_1/gestures.png), with the full method and observations in the [Target 1 report](target_1/target_1.md).

The examples show distinct patterns: periodic motion for wave, coordinated multi-axis motion for circle, rapid oscillation for shake, sharp impacts for knock, and a smooth gravity-direction change for tilt. Idle remains near a gravity baseline with small variation. No prediction was recorded before plotting. The examples are illustrative: only one synthetic window per class was inspected, and no physical IMU was measured.

### Target 2 — float-model baseline

The provided 600 → 64 → 32 → 6 MLP was trained on the Team 24 synthetic split and evaluated on its fixed 120-window held-out split. It achieved **114/120 correct (95.0%)**, meeting the recorded 95.0% forecast exactly, with no margin. The six errors were one wave classified as shake, two shakes as circle, and three knocks as idle.

The float model has 40,742 float32 parameters (162,968 bytes); the exported [model archive](../artifacts/models/model_float.npz) is 165,446 bytes. Training took 2.655 seconds in the recorded CPU environment. The [baseline metrics](../artifacts/target_2/float_baseline_metrics.json) and [confusion matrix](../artifacts/target_2/confusion_matrix.csv) preserve the measurements and class counts; the [Target 2 report](target_2/target_2.md) records the training settings and analysis.

This is a reproducible baseline on one fixed synthetic split, not an independent estimate of real-world accuracy. Training and held-out examples come from the same Team 24 generator style. The pre-run forecast was not submitted by the team, and the exact 95.0% match should not be treated as independent prediction evidence. Later targets should preserve this held-out split when comparing models.

### Target 3 — quantisation and int32 inference path

The 8-bit PTQ model scored 113/120 (94.2%) and matched the float model's top-1 answer on 119/120 windows (99.2%). The single changed answer was a low-margin shake classified as knock. The forecasted 95% accuracy floor was missed by one held-out example, while prediction agreement exceeded the 95% forecast. The 300-window activation calibration used training data only; layer scales, int32 biases, and per-layer weight errors are in the [quantisation evidence](../artifacts/target_3/quantization_summary.json). This host result does not verify board parity.

### Target 4 — PTQ precision sweep

Accuracy at 8, 6, 4, 3, and 2 bits was 94.2%, 95.0%, 91.7%, 93.3%, and 57.5%, respectively. The curve is not monotonic, and the 8-bit forecast floor was missed. Each saved NPZ archive is 45,296 bytes because the exporter keeps weights in int8 containers at every nominal precision. The smaller bit-packed counts are estimates only; no packed storage or board timing was measured. The [PTQ plot](../artifacts/target_4/ptq_accuracy.svg) and [results](../artifacts/target_4/ptq_results.csv) preserve the sweep.

### Target 5 — QAT recovery

The notebook's symmetric fake quantizer uses the project's half-up rounding and clipping with an identity straight-through gradient. On the fixed 120-window split, QAT accuracy at 8/6/4/3/2 bits was 95.8/95.0/94.2/95.8/89.2%. QAT2 reached 107/120 versus PTQ2's 69/120, a 31.7 percentage-point increase, but remained below the float model's 114/120. The [comparison plot](../artifacts/target_5/ptq_vs_qat.png), [measurement table](../artifacts/target_5/qat_results.csv), and [QAT2 archive](../artifacts/models/model_qat2.npz) retain the host evidence. Target 6 later ran QAT2 on the ESP32-S3; Target 9 measured the remaining QAT widths on the board. Across all measured candidates, QAT8 is the strongest deployment result: 115/120 board-correct at SRAM/SIMD, with 120/120 host-reference matches.

### Target 6 — board measurements

The ESP32-S3 appeared as COM7 and accepted hash-verified uploads for float, PTQ8, PTQ2, and QAT2. C-kernel board accuracies were 95.0%, 94.2%, 57.5%, and 89.2%; each matched its NumPy reference on 120/120 windows. ANSI/SIMD raised PTQ2 to 62.5% and QAT2 to 90.0%. The board replayed deterministic synthetic data over USB CDC; no live IMU capture was made. The [preflight record](../artifacts/target_6/preflight.json), [four result files](../artifacts/target_6), and [board accuracy plot](../artifacts/target_6/board_accuracy.png) preserve the evidence.

### Target 7 — memory placement

The four original Target 6 board models fit in flash, SRAM, and PSRAM; the Target 9 sweep confirmed the same fit for all eleven versions. SRAM was the fastest placement for every model/kernel combination. Across all eleven, cold-minus-warm changes ranged from -0.06% to +0.34%, too small to establish a robust cache effect without repeat sessions. The [placement report](target_7/target_7.md) and [Target 9 results](../artifacts/target_9/board) preserve the evidence.

### Target 8 — inference kernels

SIMD was the fastest measured int8 kernel at all placements. SRAM was the fastest placement for all eleven models; the float model uses its C-only kernel, and the ten int8 variants use SIMD at their fastest measured setting. PTQ8, PTQ6, and QAT8 preserved host-reference answers across available kernels; ANSI/SIMD changed some PTQ4, PTQ3, PTQ2, QAT3, and QAT2 answers. Those changed predictions raised or lowered accuracy depending on the model. The [kernel report](target_8/target_8.md) separates speed, reference agreement, and classification accuracy.

### Target 9 — deployment comparison

All eleven variants have host and board accuracy, actual archive/firmware sizes, host-reference counts, and placement/kernel timings. QAT8 in SRAM/SIMD leads: 95.8% board accuracy, 41,048 firmware model bytes, 753.38 µs warm latency, and 120/120 reference matches. Float reaches 95.0% at 162,968 bytes and 2,241.66 µs. See the [Target 9 report](target_9/target_9.md) and [comparison data](../artifacts/target_9/deployment_comparison.csv).

### Team roles and target rotation

The reference role mapping assigns Rafi Sojan S as Builder, R John Niranjan as Measurer, Ram Charan Ravulapalli as Skeptic, and Shlok Chaudhary as Scribe. Named role assignments were not recorded for Targets 1 and 2. Starting with Target 3, the proposed rotation moves the previous Measurer to Builder, Skeptic to Measurer, Scribe to Skeptic, and Builder to Scribe; the four-person cycle then repeats. The team should confirm this proposed rotation before relying on it.

- Target 3: Builder Rafi Sojan S; Measurer R John Niranjan; Skeptic Ram Charan Ravulapalli; Scribe Shlok Chaudhary.
- Target 4: Builder R John Niranjan; Measurer Ram Charan Ravulapalli; Skeptic Shlok Chaudhary; Scribe Rafi Sojan S.
- Target 5: Builder Ram Charan Ravulapalli; Measurer Shlok Chaudhary; Skeptic Rafi Sojan S; Scribe R John Niranjan.
- Target 6: Builder Shlok Chaudhary; Measurer Rafi Sojan S; Skeptic R John Niranjan; Scribe Ram Charan Ravulapalli.
- Targets 7–9 repeat the Target 3–5 role assignments, respectively.

### Commitment signatures

Rafi Sojan S provided direct commitment signatures for Targets 1 and 2, dated 2026-12-10. Rafi reports that R John Niranjan, Ram Charan Ravulapalli, and Shlok Chaudhary authorized proxy attestations for both targets. Rafi recorded those proxy attestations on 2026-12-10. They are identified as proxy attestations rather than direct signatures from those members; their authorization dates were not provided.

At the target level, the recorded commitments are:

- **Target 1:** Rafi Sojan S directly; Rafi Sojan S as reported proxy for R John Niranjan, Ram Charan Ravulapalli, and Shlok Chaudhary.
- **Target 2:** Rafi Sojan S directly; Rafi Sojan S as reported proxy for R John Niranjan, Ram Charan Ravulapalli, and Shlok Chaudhary.

The separate team-wide role and commitment sign-off remains to be completed by the team.

### Principal risks and next gates

Target 1's single-example plots do not establish class-wide variation. Targets 2–6 use one synthetic split and do not establish performance on physical sensor data or new examples. Target 3 has one 8-bit answer change against float, Target 4's measured accuracy is non-monotonic, and Target 5's QAT result uses a straight-through gradient approximation. The board C path matched the NumPy reference, but the 2-bit ANSI/SIMD kernels change some answers because of fixed-point requantization. Later comparisons must retain the fixed held-out examples, record predictions before testing, and preserve model versions and settings.

Targets 1–9 have documented measurements and plot analyses. QAT8/SRAM/SIMD is the measured recommendation for this synthetic split. Independent physical-sensor evaluation, the GitHub-hosted workflow run, and final review remain pending.

<!-- PAGEBREAK -->
# LLM Log

Record each meaningful use of an LLM for this assignment. Keep the prompt, summarize the response, and note how the team checked it and what needed correction.

| Date | Target | Prompt / task | Response used | Verification or correction |
|---|---|---|---|---|
| 2026-12-12 | Targets 7–8 | two board-runner passes and an LLM prediction of placement/kernel outcomes before viewing their results. | Retrospective expectation: SRAM will be fastest; for int8, SIMD will be faster than ANSI, which will be faster than C; cold/warm timing differences will be small; low-bit arithmetic may change some kernel answers. Ran the Team 24 QAT8 board runner twice. Both passes measured 95.83% accuracy and 120/120 host-reference matches for C, ANSI, and SIMD. Across 18 paired warm/cold placement/kernel averages, the largest run-to-run difference was 0.07 µs (0.0056%); SRAM/SIMD warm was 753.45 µs in both passes. | Confirmed COM7 and QAT8 firmware with `INFO`; compared `artifacts/target_9/repeat_1/results_qat8.json` and `repeat_2/results_qat8.json`; saved paired values in `artifacts/target_9/repeat_comparison.csv`. No notebook, model, or inference-source changes were made in this pass, so the README's conditional instruction to re-export and remeasure the original four models was not triggered. Correction: Target 7/8 results were already present before this forecast, so it is explicitly retrospective and is not a preregistered prediction. Only one model and two back-to-back passes were repeated; this does not estimate variation across sessions or models. |

