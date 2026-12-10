# Target 3 - Your quantiser

Module 3/4: The Doorbell That Reads Your Hand

**Plot analyses:** [Measurer report](measurer.md) · [Skeptic report](skeptic.md)

## 1. Aim

Implement symmetric per-tensor weight quantization, calibrated activations, int32 bias quantization, and integer-only inference.

## 2. Background

Symmetric per-tensor weights use zero point 0. Activations are calibrated and represented as int8; biases are int32 in accumulator units.

## 3. Prediction

Not recorded yet. Write a prediction (with a number where applicable) before running the measurement.

## 4. Method

Pending. Record the exact notebook/code revision, team number, configuration, and commands used.

### Target 3 role actions

| Role | Work carried out |
|---|---|
| Builder | Pending: implement tensor quantization, calibration, whole-model quantization, and integer inference. |
| Measurer | Pending: record dtypes/ranges, dequantized weight error, and 8-bit answer agreement. |
| Skeptic | Pending: verify bias units, int32 accumulation, clipping, and float comparison on identical inputs. |
| Scribe | Pending: document equations, code locations, checks, and failed attempts. |

## 5. Observations

Pending measurement. Record raw outputs, units, sample counts, and generated artifact paths.

### Supporting data

No target-specific data files have been generated yet. The `data/` directory is reserved for this target’s outputs.

## 6. Analysis

### Prediction -> measurement -> gap

| Stage | Record |
|---|---|
| Prediction | Pending; record before running the target. |
| Measurement | No target measurement recorded. |
| Gap | Pending; compare after measurement. |

Pending. Compare the observed result with the pre-measurement prediction and check alternative explanations.

## 7. What we learnt

Pending completion.

## 8. LLM log

No target-specific LLM use recorded yet. Log prompts, summaries, verification, and corrections in `../llm_log.md`.
