# Protocol / Paper / Checkpoint Consistency Audit (2026-12-27)

Source: `protocol_audit.json` (script `scripts/e11_task3_sbh/audit_protocol.py`, read-only over frozen artifacts).

- **Frozen thresholds**: file `artifacts/e11_task2_u12_ab_dose60_20261209/detection_thresholds.json` matches paper constants: Norm `1.4731756500460167`, Cosine `0.9976482665769926`, FoolsGold `0.9`.
- **Paper numbers vs source JSON**: K60 r60 metrics, full-dev 1152 joint values, eval full single-state gates, and constructed-history crafted-clean flags all match archived results (0 issues).
- **Four-branch recurrence corrected**: paper formula now states
  `x10_t = x00_t + A_t`, `x01_t = x00_t + B_t`, `x11_t = x00_t + A_t + B_t`,
  `A_t = min(t,K)/K * s_beta/2 + (1/K) sum_{s<=min(t,K)} w_s`,
  `B_t = min(t,K)/K * s_beta/2 - (1/K) sum_{s<=min(t,K)} w_s`.
  Earlier draft incorrectly wrote `s_beta` for all branches.
- **Formula vs saved real-FedAvg ramp states**: analytic recurrence matches saved `r045/r060` branch states for dolly_s42 β=1.2 K45 (with the pre-shaping w4 used by that ramp) to max relative difference `2.51e-7` (max abs `3.06e-8`).
- **Evidence classification / discrete-node wording**: paper now distinguishes proof-level statements, numerical feasible solutions, and experimental observations; all multi-round claims refer to explicit discrete sampled nodes (e.g., 15 sampled nodes or r45/50/55/60), not continuous per-round verification; docs corrected.
- **Detection caveat**: `any_CBDF_nodes=1` for dolly_s2026 β1.2/β1.0 with v2 JSONs; that node is r5 branch10 with normal clients N1,N8 flagged, crafted A false (see `constructed_detection` JSON); crafted A/B have 0 flags across all candidates.
- **Unresolved data limits**: 50-sample/client training sensitivity, adaptive/retrained detectors beyond offline stress, independent test-set evaluation, and independent real-retraining multi-round validation were not in the original archived results; this branch adds the validation experiments under `reports/e11_task3_validation_20261227/`.
