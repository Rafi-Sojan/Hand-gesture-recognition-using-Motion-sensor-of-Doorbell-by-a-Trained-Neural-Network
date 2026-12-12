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

The ESP32-S3 appeared as COM7 and accepted hash-verified uploads for float, PTQ8, PTQ2, and QAT2. C-kernel board accuracies were 95.0%, 94.2%, 57.5%, and 89.2%; each matched its NumPy reference on 120/120 windows. ANSI/SIMD raised PTQ2 to 62.5% and QAT2 to 90.0%. The board replayed deterministic synthetic data over USB CDC; no live IMU capture was made. The [preflight record](../artifacts/target_6/preflight.json), [four result files](../artifacts/target_6/), and [board accuracy plot](../artifacts/target_6/board_accuracy.png) preserve the evidence.

### Target 7 — memory placement

The four original Target 6 board models fit in flash, SRAM, and PSRAM; the Target 9 sweep confirmed the same fit for all eleven versions. SRAM was the fastest placement for every model/kernel combination. Across all eleven, cold-minus-warm changes ranged from -0.06% to +0.34%, too small to establish a robust cache effect without repeat sessions. The [placement report](target_7/target_7.md) and [Target 9 results](../artifacts/target_9/board/) preserve the evidence.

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
