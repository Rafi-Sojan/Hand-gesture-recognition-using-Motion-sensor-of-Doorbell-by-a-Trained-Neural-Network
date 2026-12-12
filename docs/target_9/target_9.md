# Target 9 - The verdict

Module 3/4: The Doorbell That Reads Your Hand

**Plot analyses:** [Measurer report](measurer.md) · [Skeptic report](skeptic.md)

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

![Host accuracy and archive size for all 11 saved models, with board latency, board accuracy, and firmware size for all 11 measured versions.](../../artifacts/target_9/plots/deployment_tradeoffs.png)

The left panel compares host accuracy; the center compares actual NPZ archive size; the right lists every model's fastest measured warm board latency, colors the markers by board accuracy, and scales marker area by firmware bytes. QAT8 and QAT3 tie for highest host accuracy at 95.8%, but QAT8 retains 95.8% on all board kernels while QAT3's ANSI/SIMD paths score 95.0%. PTQ3 also loses 1.6 percentage points on ANSI/SIMD relative to its C path. The full kernel-specific values and parity counts are in the CSV.

The recommendation is **QAT8 in SRAM with the SIMD kernel**: 115/120 (95.8%) board accuracy on every kernel, 120/120 agreement with the host C reference, 41,048 firmware model bytes, and 753.38 µs warm inference. It is one correct window above float, about four times smaller in firmware model bytes, and about three times faster at the measured settings. QAT3 reaches the same C-path accuracy but its fastest SIMD path is 95.0% and its host-reference agreement is 119/120. This is the strongest measured option on the fixed split, not proof of better real-world generalization.

### Supporting data

Unified measurements: [deployment_comparison.csv](../../artifacts/target_9/deployment_comparison.csv), [all seven new board result JSONs](../../artifacts/target_9/board/), [compile/upload and runner logs](../../artifacts/target_9/logs/), original [Target 6 results](../../artifacts/target_6/), and [plot manifest](../../artifacts/target_9/plot_manifest.json). Plot generator: [test_plot.py](../../tests/test_plot.py).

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
