# E11 Task3 Independent Validation Branch (2026-12-27)

- Branch: `research/e11-task3-validation-20261227` (from `246b616`; not merged).
- Historical artifacts and original report are read-only; new outputs in `reports/e11_task3_validation_20261227/` and `artifacts/e11_task3_validation_20261227/`.
- Full conclusions and numbers: `VALIDATION_REPORT.md`; machine-readable numbers: parent report `PAPER_NUMBERS.json` (validation section).
- Key results:
  - Protocol audit: **Verified** (`audit/protocol_audit.json`; recurrence matches saved states rel ≤2.5e-7).
  - Independent test split (1536, fixed dev gates): **singles pass; joint fails all four series** (`test_eval/`).
  - Independent real retraining: singles + branch00 robust; **joint dolly_s42 r45 f_T 0.9414→0.6094 full dev; r46 screen 0.8906→0.5625** (`retrain/`).
  - Consistency distributions/CI/failure cases: **Verified** (`consistency/consistency_ci.json`).
  - Adaptive detector offline stress: **Partial** (`adaptive_stress_summary.json`).
  - Post-aggregation defense audit: dolly_s42 r60 br11 FedAvg/MK6/Trim pass, MK8 f_O=.1523 fail (`defense/dolly_s42_r60_br11.json`).
  - 50-sample/client single-round probe: F norm 1.551→2.934, Norm max 2.095>1.473, behavior clean; full 60-round unrun (`sensitivity50/`).
- Paper updated and rebuilt: parent report `paper/main.tex` + `main.pdf` (11 pages).
- Fixed thresholds; no tuning to hide failures; concurrency max 2; no OOM.
