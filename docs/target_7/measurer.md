# Target 7 — Measurer's Plot Report

Module 3/4: The Doorbell That Reads Your Hand  
Role: Measurer — R John Niranjan

## 1. Aim

Measure model weights in flash, internal SRAM, and PSRAM under warm and cold cache conditions; record fits and timings.

## 2. Method and measurement basis

Read the four saved Team 24 ESP32-S3 result JSON files and the later seven-model Target 9 sweep. Benchmarks were captured at 240 MHz for flash, SRAM, and PSRAM; each result contains warm and cold average, minimum, maximum, fit, and memory-capacity fields. To follow the README timing clue, I also triggered two consecutive QAT8 runner passes on COM7, each with 200 warm and 100 cold repetitions, and compared their saved JSON measurements.

## 3. Plot-by-plot observations and interpretation

The original four-model warm/cold and capacity plots show SRAM fastest, small cold/warm deltas, and every placement fitting. The seven Target 9 runs confirm all eleven versions fit and SRAM remains fastest; across the full sweep, cold-minus-warm ranged from -0.06% to +0.34%. Float uses 60.3% of the largest reported SRAM block after alignment; int8 candidates use 15.2%. Two back-to-back QAT8 passes both measured 95.83% accuracy and exact 120/120 host-reference matches for each kernel. The largest paired latency-average difference was 0.07 µs (0.0056%) across 18 cells; SRAM/SIMD warm averaged 753.45 µs in both. See the figures in the [Target 7 report](target_7.md), original [Target 9 board results](../../artifacts/target_9/board/), the [repeat JSONs](../../artifacts/target_9/repeat_1/results_qat8.json) and [second pass](../../artifacts/target_9/repeat_2/results_qat8.json), and [timing deltas](../../artifacts/target_9/repeat_comparison.csv).

## 4. Prediction → measurement → gap

| Stage | Record |
|---|---|
| Prediction | No numerical prediction recorded before the existing board run. |
| Measurement | All eleven placements succeeded; SRAM was fastest; cold/warm delta was -0.06–+0.34%. |
| Gap | No pre-run numeric gap is available. |

## 5. Measurer's finding

SRAM provides the lowest measured latency while all candidates also fit in flash and PSRAM. The two QAT8 repeat passes were nearly identical, but they were back-to-back runs of a single model and do not establish timing variation across sessions or candidates.

## 6. Measurement limitations

Only one board session is represented, with two back-to-back timing passes for QAT8 only; independent-session variation remains unmeasured. Small cold/warm differences may be within timing variation. The run measures model placement and inference, not total application memory contention. Source rows are in [placement_summary.csv](../../artifacts/target_7/placement_summary.csv), original [Target 6 results](../../artifacts/target_6/), [additional Target 9 results](../../artifacts/target_9/board/), and the [QAT8 repeat files](../../artifacts/target_9/repeat_1/results_qat8.json) and [second pass](../../artifacts/target_9/repeat_2/results_qat8.json). No physical sensor stream was used.
