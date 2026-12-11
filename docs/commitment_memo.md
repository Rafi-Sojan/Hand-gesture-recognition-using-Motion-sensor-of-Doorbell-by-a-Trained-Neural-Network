# Client Commitment Memo — The Doorbell That Reads Your Hand

**To:** Team 24 and the course instructor  
**Subject:** Gesture-recognition targets, evidence, team commitments, and next gates  
**Status:** Targets 1–4 have been measured. Target 5 is next. Targets 5–9 and the GitHub-hosted workflow run remain pending.

This memo records the team's project commitments alongside the evidence gathered for the first four targets. Target 1 characterizes the supplied synthetic sensor signals. Target 2 establishes the float model's held-out baseline. Targets 3 and 4 compare integer-weight post-training quantisation with int32 accumulation at several weight widths on the same held-out split; hidden-layer requantisation uses float32 scaling in the plain C path. These results support the coursework sequence; they do not establish physical-sensor performance or board readiness.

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

Target 1's single-example plots do not establish class-wide variation. Target 2–4 scores use one synthetic split and do not establish performance on physical sensor data or the ESP32-S3. Target 3 also has one 8-bit answer change against float, while Target 4's measured accuracy is non-monotonic. Later comparisons must retain the fixed held-out examples, record predictions before testing, and preserve model versions and settings.

Target 5 is next: implement fake quantisation with a straight-through estimator and compare QAT with the measured PTQ baselines. The repository's local Python syntax and notebook/project-file checks passed after correcting the compileall option; the GitHub-hosted workflow run remains pending. Targets 5–9, board measurements, and the final review remain submission gates.
