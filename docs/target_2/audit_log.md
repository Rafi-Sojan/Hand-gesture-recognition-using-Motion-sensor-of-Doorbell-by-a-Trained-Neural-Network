# Audit Log — Target 2

- **2026-12-10:** Reformatted Target 2 to the threshold-analysis mission-report layout and added separate Measurer/Skeptic reports; pending measurements remain unclaimed.
- **2026-12-10:** Matched the report structure to the threshold-analysis reference: retained the eight numbered sections and role-action table, added supporting-data notes, and aligned separate Measurer/Skeptic report headers and role lines. No pending target measurements were presented as completed.
- **2026-12-10:** Recorded a pre-run forecast of at least 95.0% on the 120-window held-out set before training; it was not submitted by the team. The rationale was the generator’s distinct gesture patterns and 100 training windows per class.
- **2026-12-10:** Ran the provided Team 24 float-model cell: 114/120 held-out correct (95.0%), 40,742 parameters, and 165,446-byte `model_float.npz`. Saved metrics and confusion counts. Checked train-only normalization, balanced separate split generation, and archive array shapes.
- **2026-12-10:** Moved the float model to `artifacts/models/model_float.npz` and measurement files to `artifacts/target_2/`; updated report links, README, and future notebook output paths.
- **2026-12-10:** Expanded the Skeptic review: checked split keys and training-only normalization, quantified the 0.83-point aggregate/5-point class score steps, added a conditional Wilson interval, and documented knock-to-idle and deployment-evidence limits.
- **2026-12-12:** Generated and embedded held-out confusion/recall and layer-parameter breakdown plots; saved parameter CSV and plot manifest; updated Measurer/Skeptic reviews with class errors and layer shares.
