# LLM Log

Record each meaningful use of an LLM for this assignment. Keep the prompt, summarize the response, and note how the team checked it and what needed correction.

| Date | Target | Prompt / task | Response used | Verification or correction |
|---|---|---|---|---|
| 2026-12-12 | Targets 7–8 | two board-runner passes and an LLM prediction of placement/kernel outcomes before viewing their results. | Retrospective expectation: SRAM will be fastest; for int8, SIMD will be faster than ANSI, which will be faster than C; cold/warm timing differences will be small; low-bit arithmetic may change some kernel answers. Ran the Team 24 QAT8 board runner twice. Both passes measured 95.83% accuracy and 120/120 host-reference matches for C, ANSI, and SIMD. Across 18 paired warm/cold placement/kernel averages, the largest run-to-run difference was 0.07 µs (0.0056%); SRAM/SIMD warm was 753.45 µs in both passes. | Confirmed COM7 and QAT8 firmware with `INFO`; compared `artifacts/target_9/repeat_1/results_qat8.json` and `repeat_2/results_qat8.json`; saved paired values in `artifacts/target_9/repeat_comparison.csv`. No notebook, model, or inference-source changes were made in this pass, so the README's conditional instruction to re-export and remeasure the original four models was not triggered. Correction: Target 7/8 results were already present before this forecast, so it is explicitly retrospective and is not a preregistered prediction. Only one model and two back-to-back passes were repeated; this does not estimate variation across sessions or models. |

