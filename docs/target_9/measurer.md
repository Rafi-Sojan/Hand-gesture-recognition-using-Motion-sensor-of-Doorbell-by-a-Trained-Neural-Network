# Target 9 — Measurer's Plot Report

Module 3/4: The Doorbell That Reads Your Hand  
Role: Measurer — Shlok Chaudhary (proposed rotation; team confirmation pending)

## 1. Aim

Create a measured size/speed/accuracy table and plot, then justify the model, placement, and kernel to ship.

## 2. Method and measurement basis

Measured the seven additional candidates after rechecking the original four Target 6 runs. Each of the eleven board result files records board identity, all available kernel accuracies, host-reference counts, placement results, and 200-warm/100-cold timing summaries for each supported placement and kernel. The comparison table and plot join those results with host accuracy and NPZ archive size; fastest warm latency is selected per model. The new uploads used the ESP32-S3 at 240 MHz with OPI PSRAM and USB CDC on COM7.

## 3. Plot-by-plot observations and interpretation

Every PTQ/QAT variant's NPZ archive is 45,296 bytes and firmware model is 41,048 bytes; the float archive/firmware model are 165,446/162,968 bytes. QAT8/SRAM/SIMD leads with 95.8% (115/120), exact 120/120 host-reference agreement, and 753.38 µs. Float/SRAM/C is 95.0% (114/120) at 2,241.66 µs. All quantized variants are fastest at SRAM/SIMD, with latency between 753.38 and 753.46 µs. Kernel accuracies and host-reference counts are tabulated in the [Target 9 report](target_9.md) and [CSV](../../artifacts/target_9/deployment_comparison.csv).

## 4. Prediction → measurement → gap

| Stage | Record |
|---|---|
| Prediction | No pre-review numerical recommendation was recorded. |
| Measurement | QAT8/SRAM/SIMD: 95.8%, 41,048 bytes, 753.38 µs; Float/SRAM/C: 95.0%, 162,968 bytes, 2,241.66 µs. |
| Gap | No forecast gap is available. QAT8 gains one correct window on this split with about 4× smaller firmware weights and 3× lower latency. |

## 5. Measurer's finding

QAT8/SRAM/SIMD is the strongest measured size/latency/accuracy option across all eleven candidates. It preserves the highest host score on every board kernel and has exact host-reference agreement. QAT3 ties its C accuracy but reaches 95.0% on SIMD; float is larger and slower while scoring 0.8 percentage points lower on this split.

## 6. Measurement limitations

All eleven versions were measured in one board session on the same synthetic split; this does not estimate independent real-world performance or timing variance. Results for the seven additional variants, compile/upload transcripts, and runner logs are under [artifacts/target_9](../../artifacts/target_9/); the original four are in [Target 6 artifacts](../../artifacts/target_6/).
