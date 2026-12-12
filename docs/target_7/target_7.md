# Target 7 - Where does the model live?

Module 3/4: The Doorbell That Reads Your Hand

**Plot analyses:** [Measurer report](measurer.md) · [Skeptic report](skeptic.md)

## 1. Aim

Measure model weights in flash, internal SRAM, and PSRAM under warm and cold cache conditions; record fits and timings.

## 2. Background

The placement experiment compares flash, internal SRAM, and external PSRAM; warm and cold runs probe cache effects.

## 3. Prediction

No numerical prediction was recorded before the board timing data were collected. The README's placement/kernel prediction clue was reviewed after the results were already available; its retrospective expectation is recorded in [the LLM log](../llm_log.md), not presented as a preregistered forecast.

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

All eleven measured models fit in flash, SRAM, and PSRAM. The largest SRAM free block was 270,324 bytes; the float model used 162,968 bytes plus a 96-byte alignment allowance (60.3% of that block), while each int8 model used 41,048 bytes plus alignment (15.2%). The largest PSRAM block was 7,995,380 bytes. All placement error maps were empty. The table and four detailed plots below show the original Target 6 candidates; the seven added runs confirm the same fit and SRAM speed ordering. Their full rows are in [Target 9 board results](../../artifacts/target_9/board/).

![Warm inference latency by model, kernel, and memory placement.](../../artifacts/target_7/plots/placement_warm_latency.png)

![Cold inference latency by model, kernel, and memory placement.](../../artifacts/target_7/plots/placement_cold_latency.png)

SRAM is fastest for every measured model/kernel combination; PSRAM is generally intermediate and flash is slowest. SIMD substantially reduces int8 latency at each placement. These panels compare the same model/kernel across placements and show absolute time in microseconds.

![Percentage change from warm to cold inference for each placement and kernel.](../../artifacts/target_7/plots/cold_warm_percentage_change.png)

Across the original and added model runs, cold-minus-warm changes range from -0.06% to +0.34%. The changes are just a few microseconds and overlap the observed min/max ranges; this single session does not support a meaningful cache penalty claim.

The README timing check used two consecutive QAT8 passes with the same held-out windows. Accuracy stayed at 95.83% for C, ANSI, and SIMD, and all three kernels matched the host reference on 120/120 windows in both passes. The largest absolute difference among the 18 paired placement/kernel/warm/cold averages was 0.07 µs (0.0056%); SRAM/SIMD warm latency was 753.45 µs in both. These files capture the repeat evidence: [pass 1](../../artifacts/target_9/repeat_1/results_qat8.json) and [pass 2](../../artifacts/target_9/repeat_2/results_qat8.json). The near-identical back-to-back averages describe this model and session only; they do not quantify independent-session variability.

![Model footprint relative to the available largest SRAM and PSRAM blocks.](../../artifacts/target_7/plots/placement_capacity.png)

All candidates fit the reported SRAM and PSRAM blocks. Float consumes a much larger fraction of SRAM capacity than int8 candidates, while all models use a small fraction of the available PSRAM block. Fit and latency are separate: PSRAM offers much more capacity, but SRAM is faster in these measurements.

### Supporting data

Raw measurements: [four original Target 6 results](../../artifacts/target_6/), [seven additional Target 9 results](../../artifacts/target_9/board/), and the two [QAT8 repeat passes](../../artifacts/target_9/repeat_1/results_qat8.json) and [pass 2](../../artifacts/target_9/repeat_2/results_qat8.json), with [paired timing deltas](../../artifacts/target_9/repeat_comparison.csv). Original-candidate summaries: [placement_summary.csv](../../artifacts/target_7/placement_summary.csv), [cold_warm_change.csv](../../artifacts/target_7/cold_warm_change.csv), and [placement_capacity.csv](../../artifacts/target_7/placement_capacity.csv). Plot source and output list: [plot_manifest.json](../../artifacts/target_7/plot_manifest.json). Generator: [test_plot.py](../../tests/test_plot.py).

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
