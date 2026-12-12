# Target 7 — Skeptic's Plot Report

Module 3/4: The Doorbell That Reads Your Hand  
Role: Skeptic — Ram Charan Ravulapalli

## 1. Aim

Review whether the target's evidence supports its claims and identify missing checks.

## 2. Scope of the evidence

The placement experiment compares flash, internal SRAM, and external PSRAM; warm and cold runs probe cache effects.

## 3. Plot-by-plot skeptical review

The four original Target 7 plots were checked against the saved benchmark/capacity CSVs and Target 6 result JSONs. The seven Target 9 model results confirm the same placement fit and SRAM speed ordering across all eleven. Cold-minus-warm changes range from -0.06% to +0.34%; that is too small in one session to establish a reliable cache effect. Two consecutive QAT8 passes differed by at most 0.07 µs across the 18 paired timing averages, but both came from one board session. Capacity percentages use the board-reported largest free blocks, not nominal total memory.

## 4. Prediction → measurement → gap

| Stage | Record |
|---|---|
| Prediction | No pre-run numerical forecast was recorded. |
| Evidence | All eleven fit error maps are empty; SRAM is fastest; cold/warm changes are small. |
| Gap | There is no registered forecast to evaluate. |

## 5. Skeptic's finding

The saved evidence supports fit and relative latency claims for this board configuration. The two QAT8 passes show highly stable averages back-to-back, but do not support a general claim that timing variation is negligible or that cache state has no effect across sessions, models, or firmware builds.

## 6. Unresolved checks

- Repeat across independent sessions and additional models to estimate variability beyond two back-to-back QAT8 passes.
- Measure total application memory if sensor, serial, and inference buffers will coexist.
- Recheck fit and speed after changing firmware, clock, or board configuration.
