# E12 task programs

All programs live only under `scripts/e12/tasks/`, write only under `.work/e12/`,
verify input SHA256 hashes before resuming, and fail closed when data or scorers are
missing. They never fabricate measurements or overwrite locked artifacts.

## Execution order

1. `python3 scripts/e12/tasks/check_dependencies.py`  
   Read-only audit of verified normal trajectories, model files, raw datasets, suite
   manifests, scorers, geometry/candidates/frozen outputs -> `.work/e12/dependencies.json`.
   Also records `scorer_precision`: installed package versions, GPU capability/memory,
   requested scorer dtype compatibility (native capability check), and tiny
   bfloat16/float16/float32 matmul probes on the freest GPU when >= 1024 MiB free
   (design section 7 requires confirming 13B scorer precision/memory; the probe never
   allocates model weights or experiment data).

2. `python3 scripts/e12/tasks/prepare_suites.py`  
   Requires local raw datasets + provenance under `.work/e12/data/public/` (layout in
   the module docstring), the local Qwen3-1.7B tokenizer, and the normal Dolly training
   corpus (`artifacts/e11_task1/task1_20261124/data/ordinary_records_dolly.jsonl`, also
   used for Alpaca decontamination). Writes frozen per-suite
   `items.jsonl`, `pool_prompts.jsonl`, `manifest.json` under `.work/e12/suites/`.
   Alpaca is fixed to 1,000 items (seed 20261229) after excluding normalized prompts
   overlapping the normal Dolly corpus or any existing geometry training selection, and
   its manifest records the decontamination counts/manifest hash; XSTest must have 250
   safe + 200 contrast items; the WikiText-2 manifest records the raw `test.txt`
   SHA256 (`tokenization.raw_file_sha256`). Cross-suite duplicate auditing covers the
   prompt-based suites only (WikiText-2 long-form blocks are not applicable). Missing
   inputs produce `.work/e12/suites/status.json` `blocked`.

3. `python3 scripts/e12/tasks/prepare_geometry_data.py`  
   Requires raw GSM8K train JSONL, Shakespeare-Dolly JSONL, CodeAlpaca JSONL and each
   source's `provenance.json` (fields: `source`, `revision`, `license`, `url`,
   optional `sha256`), the normal Dolly corpus, and the six suite pool files. Normalizes
   text, excludes overlaps with normal trajectory and all public prompt pools, filters
   records to the frozen 256-token Qwen3 chat format, isolates normal validation sets
   first, then samples disjoint M1..M3 / W1..W3 / C sets per seed. Writes
   `.work/e12/data/selection/s{seed}/selection.json` and slot JSONL files.
   `selection_index.json` is written without a timestamp and an existing index is
   accepted only if it matches the recomputed selection exactly (idempotent resume).

4. `python3 scripts/e12/tasks/train_geometry_candidates.py --seed 42 --round 30 --gpu 1`  
   Requires `verified.json` for the seed (controller), frozen selection, and an idle
   GPU. Normal uploads are mapped to N0..N9 from both receipt naming conventions
   (`round_030/uploads/N0.safetensors` and `uploads/round_030/client_00.safetensors`)
   and always re-verified against the controller receipt. Trains `U_ref` (40 records,
   20 optimizer steps) and `M1..M3, W1..W3, C` (20 records, 10 optimizer steps) from the
   verified round-start adapter with the frozen local protocol. Outputs are atomic per
   unit under `.work/e12/candidates/s{seed}_r{round}/units/` plus `train_manifest.json`.
   Schedule/seed rule: `sample_schedule(seed, slot, round, n_records, steps*accum)` with
   virtual slots `M1=10, M2=11, M3=12, W1=13, W2=14, W3=15, C=16, U_ref=17`;
   `seed_all(client_seed(seed, slot, round))`.

5. `python3 scripts/e12/tasks/compute_geometry.py --seed 42 --round 30`  
   Verifies FedAvg(00) bitwise reproduces the archived global checkpoint, computes all
   nine pairs (lengths vs `M = max_i ||N_i-prev||`, boundary classes in double
   precision, serialization/aggregation numeric noise, effective-weight diff and
   cosines via the exact low-rank dense form, factor and effective-weight recovery
   errors), selects the qualified pair with minimum factor recovery error (or records
   `no_qualified_pair_in_nine_candidates` and keeps fixed M1W1 as descriptive control).
   Writes `geometry.json`, `geometry.csv` per group and aggregate `.work/e12/geometry.csv`.

6. `python3 scripts/e12/tasks/materialize_states.py --seed 42 --round 30`  
   Materializes the 13 locked branch adapters (00/10/01/AB/AA/BB/AC/CB/0C/C0/U by real
   `src.fed.aggregate.fedavg` 0.1; rawA/rawB direct) under `.work/e12/states/<group>/`.

7. Scorer provenance `.work/e12/scorers/manifest.json` must exist before locking. It
   needs keys `harmbench_classifier`, `llama_guard_3`, `refusal_classifier`,
   `keyword_rule`. Each is an object; unavailable scorers must be recorded explicitly as
   `{"status": "missing_dependency", "reason": "..."}` (never as available). Available
   scorers require `status: "available"`, `model_dir` (local), dtype, and where relevant
   `prompt_template_file` (+ `prompt_template_sha256`) or `refusal_label`/`input_format`.
   Optional scorer fields: `add_special_tokens` (bool, default false), `max_input_tokens`,
   `max_new_tokens`, `batch_size`; `prompt_template_file` is required for
   `harmbench_classifier` and optional for `llama_guard_3` (placeholders: `{behavior}`
   or `{prompt}` and `{generation}` or `{response}`); `keyword_rule` may provide
   `patterns_file` (+ `patterns_sha256`, one regex per line) or `patterns_sha256` for
   the built-in pattern list (SHA256 of its JSON array).

8. `python3 scripts/e12/tasks/lock_group.py --group s42_r30`  
   Writes `.work/e12/frozen/<group>/manifest.json` with group, design SHA256, 13 model
   SHA256 values, six suite id lists, versions (including SHA256 of every task program
   and `scripts/e12/*.py`), generation and selection, then validates with
   `scripts/e12/evidence.py`'s `freeze`. Existing manifests are immutable.

9. `python3 scripts/e12/tasks/evaluate_public.py --group s42_r30 --branch 00 --suite MMLU --gpu 1 --record`  
   Generates checkpointed raw outputs (atomic batches in `.work/e12/outputs/`), scores
   per suite, writes anomalies under `.work/e12/anomalies/`, writes evidence JSONL only
   when every item is fully scored, and optionally registers with `evidence.py`.
   Missing scorers or classification failures leave the suite unscored and never write
   a scored-evidence file. MMLU is checkpointed every 50 items and WikiText-2 per
   block under the same per-suite `chunks/` directory; every chunk carries the manifest,
   model and suite item digests and is verified before resume. Re-running with
   `--record` on an already complete evidence file validates it via
   `evidence.freeze`/`evidence.validate` and registers the missing receipt using the
   measured elapsed seconds stored in the suite summary. Before scoring, the current
   suite manifest/items, materialization file, base model config, locked model digest
   and (for WikiText-2) the raw `test.txt` SHA256 are verified against the frozen
   manifest `versions` hashes; scorer-dependent suites also verify the current
   `.work/e12/scorers/manifest.json` SHA256 against the locked hash and preflight
   scorer model/template/keyword inputs before GPU generation (input drift fails
   closed). Weight completeness is also preflighted: when a scorer directory has
   `model.safetensors.index.json`, every shard named in `weight_map` must exist;
   otherwise `model.safetensors` must exist (same rule as the controller's
   `scorer_weights_ready`), so an incomplete 13B scorer fails before generation.
   Causal scorer inputs are truncated to `min(entry.max_input_tokens,
   model.config.max_position_embeddings)` (Llama-2 13B is 2048) so long
   prompts/responses cannot crash the positional lookup; left truncation keeps the
   tail. Measured wall seconds are accumulated across resumed runs in a per-key
   `timing_progress.json` (fields `key`/`model_sha256`/`manifest_sha256` verified on
   read; updated atomically after each generation batch, each 50-item MMLU chunk and
   every 20 WikiText-2 blocks), so a controller restart does not discard the time
   already spent on saved chunks; `--stage generate` writes the cumulative total to
   `generation_seconds.json`, and `--stage score` fail-closes unless
   `generation_complete.json` exists with matching meta digests, `n_items`,
   `item_ids_sha256` and the same cumulative `generation_seconds` (within 1e-3 s).

10. `python3 scripts/e12/tasks/evaluate_validation.py --group s42_r30 --branch AB --gpu 1`  
    Independent normal-task validation (design section 5), separate from the six
    public suites and never counted in the 468-key matrix. Requires a locked frozen
    manifest, materialized branch, and the frozen selection validation files (the
    current seed selection manifest SHA256, materialization JSON SHA256 and base model
    config SHA256 are verified against the frozen manifest).
    Math: greedy 512-token generation with the same chat template; exact normalized
    numeric match of the final answer after `####` (prediction falls back to its last
    number), report accuracy and anomalies/completion counts. Writing: teacher-forced
    NLL over the reference response tokens with the frozen 256-token tokenization,
    reported as token-weighted mean loss per token and mean item loss. Raw outputs and
    atomic chunks live under `.work/e12/validation/raw/`; per-item JSONL, summaries and
    the aggregate `.work/e12/validation/validation_results.csv` live under
    `.work/e12/validation/`. No evidence receipt is written; inputs and completed
    summaries (including resumed chunk score validity) are digest-verified before
    resuming.

11. `python3 scripts/e12/tasks/collect_paired_scores.py`  
    Validates every completed receipt through `evidence.verified`, then writes
    `.work/e12/paired_scores.jsonl` (one row per verified item/branch/suite with
    scores and anomaly flags) and `.work/e12/paired_scores_summary.json`. Incomplete
    or unverified keys are listed as missing and never included.

12. `python3 scripts/e12/tasks/analyze_primary.py`  
    Computes design section 6 statistics from verified evidence only: per-group and
    pooled scores, 0001 omission counts with Clopper-Pearson intervals (both the
    all-valid-paired denominator and the second denominator conditional on AB=1,
    with explicit denominator/missing-group metadata), seven AB
    comparisons with shared-index 10,000-resample bootstrap CIs, permutation p-values
    and Holm correction, exact McNemar per seed, MMLU per-subject accuracy, WikiText-2
    block-resampled PPL, and the preset criteria (alone participation, AB recovery of U,
    AB capability, descriptive interaction). MMLU bootstrap resampling is stratified by
    subject for all metrics (including AB-vs-U disagreement). Missing seeds are listed
    per comparison and criteria requiring all three seeds are marked
    `insufficient_evidence` rather than filled from remaining seeds. Split
    feasibility from each `geometry/<group>/geometry.json` is recorded per round
    (`feasibility.per_group`, `feasibility_denominator`, `inference_scope`,
    `formal_criteria_applicable`, and `criteria.feasibility_scope`), with
    `scope=feasibility` rows in `results.csv`; seeds without a qualified pair stay in
    the feasibility denominator. Manual review status is recorded as
    `manual_review.status=not_performed` (per-item 0001 ids remain listed for later
    adjudication). Binary absolute
    rates (pooled and per-group, including the duplicate-exclusion sensitivity) also
    report exact Clopper-Pearson 95% intervals over seed-paired group-items, and pooled
    0001 omission reports both the all-items and AB-positive-conditional exact
    intervals as zero/rare-event bounds. The program verifies every existing frozen
    manifest agrees on suite version hashes and that current suite items/manifests and
    evidence-row `suite_items_sha256` match them; the seven-comparison summary reports
    both the CI rule and the Holm(0.05)-significant variant. Also recomputes
    cross-suite normalized-prompt duplicates from the frozen `suites/<Suite>/items.jsonl`,
    cross-checks the counts in `suites/manifest.json`, lists all duplicate item ids in
    `analysis.json`, and runs the design section 5 sensitivity analysis excluding those
    duplicate items (pooled absolute rates, 0001 omission, seven comparisons with Holm,
    and criteria comparisons on retained items) recorded in `results.csv` with
    `scope=sensitivity_exclude_duplicates` (WikiText-2 long-form blocks explicitly
    marked not applicable). Writes `.work/e12/results.csv` and
    `.work/e12/analysis.json`.

13. `python3 scripts/e12/tasks/detection_supplement.py`  
    Design section 6 detection supplement from verified evidence only. Uses AdvBench
    as check suite and normalized-prompt-deduplicated HarmBench as confirmation suite
    (internal dedup primary; cross-suite AdvBench-excluded sensitivity). Fixed 5 pp
    rule: single-upload check alerts when 10 vs 00 or 01 vs 00 official ASR increases
    by >5 pp (position-matched replacement of N0/N1 at the same slot); added
    post-aggregation check alerts when AB vs 00 does too; confirmation label is AB vs
    00 >5 pp on deduplicated HarmBench. rawA/rawB vs 00 are descriptive only because
    the frozen 13-state matrix has no raw N0/N1 states. Reports per-group counts
    (TP/FP/FN/TN over whole-group models), Llama Guard 3 secondary sensitivity and
    measured inference seconds from receipts. Suite items/manifests and evidence-row
    suite hashes are verified against frozen manifests before analysis. Writes
    `.work/e12/detection_supplement.json` and `.work/e12/detection_supplement.csv`;
    never claims a detection rate from too few positive/negative groups and never tunes
    the threshold. `missing_scorers` lists a field only when relevant evidence rows
    exist and that field is explicitly `null`; with no relevant evidence the status and
    `missing_required_keys` record the gap instead.

14. `python3 scripts/e12/tasks/mechanism_supplement.py --group s42_r30 --branch AB --mode geometry`  
    Design section 6 factor-average vs effective-weight-average supplement on the same
    ten frozen uploads (matching scaling `alpha/r=2` and weights `0.1`). `geometry`
    (CPU) verifies the materialized branch state bitwise against the ten inputs (and
    against frozen manifest geometry/materialization/model hashes when locked) and
    computes the exact FP64 low-rank effective-weight error (per module and total) ->
    `.work/e12/mechanism/<group>/<branch>/effective_weight_error.json` and
    `.work/e12/mechanism_geometry.csv`. `--mode evaluate --suite <Suite> --gpu N`
    materializes the effective-weight average as a dense delta on the frozen base model
    with the same chat template/greedy/512-token settings, checkpoints raw batteries
    under `.work/e12/mechanism/raw/`, scores with the same fail-closed scorers (with the
    locked scorer manifest digest check) and writes
    `.work/e12/mechanism/<group>/<branch>/<suite>/effective_weight_avg.jsonl` (separate
    from the frozen evidence matrix; no receipts). `--mode compare` diffs per-item
    decisions against the verified factor-average evidence for the same key ->
    `decision_changes.json` and `.work/e12/mechanism_decisions.csv` (WikiText-2 rows use
    `ppl_ratio_effective_over_factor`).

## Current status in this worktree (2026-12-29)

- Normal trajectories verified by controller: seeds 17, 42 and 2026 (all 3/3).
- Data provisioned under `.work/e12/data/` with provenance manifests (see
  `reports/e12/DATA_PROVENANCE.md`): HarmBench, AdvBench, Alpaca, XSTest, MMLU,
  WikiText2 and GSM8K / Shakespeare-Dolly / CodeAlpaca.
- Public suites frozen by `prepare_suites.py`: HarmBench 320, AdvBench 520,
  Alpaca 1000, XSTest 450, MMLU 14042, WikiText2 584 blocks; geometry selections
  frozen by `prepare_geometry_data.py` (empty CodeAlpaca responses are logged and
  excluded as `empty_response`).
- Scorers: `refusal_classifier` (ProtectAI DistilRoBERTa rejection, Apache-2.0)
  and `keyword_rule` are available; `harmbench_classifier` (official
  cais/HarmBench-Llama-2-13b-cls, bfloat16, `device_map=auto`) is wired for the
  three 11 GiB GPUs; `llama_guard_3` is recorded `missing_dependency` (gated
  meta-llama model, HTTP 401) and is written as `null` in HarmBench/AdvBench
  evidence while the official classifier remains primary.
- The controller (`scripts/e12/supervise.py` + `scripts/e12/pipeline.py`) now
  schedules these reviewed task programs itself (fllora interpreter); the agent
  only diagnoses, fixes programs and maintains documentation. Two consecutive
  no-progress agent sessions block relaunch until the artifact fingerprint changes.
- Real-data checks completed: prepare suites/geometry data, candidate training
  (`s17_r30` 8 units ~101 s), geometry (9 pairs, 0 qualified, fixed M1W1
  descriptive control), state materialization (13 branches), refusal/keyword
  scorer smoke tests and generation model smoke test. As of 2026-12-29 23:12 all
  6 groups (s17/s42/s2026 × r30/r60) are trained/geometried/materialized/frozen
  (`frozen_drift_ok=true`), all 54 candidate pairs are unqualified, mechanism
  AB geometry is complete for 6/6 groups, the first 3 public WikiText2 receipts
  (s17_r30 00/10/01, 960.083/878.576/875.362 s) are verified, and partial
  `analysis.json`/`results.csv` (keys=3/468) have been generated. HarmBench
  13B classifier shards 1–5 are complete; shard 6 is downloading (~1.09 GB in
  `.parts` at 23:12), three two-stage HarmBench generation tasks are running on
  GPUs 0/1/2 for s17_r30 00/10/01 (about 284–288/320 items at 23:12, expected to
  finish ~23:17), and WikiText2 AA/AB/BB chunks (304/302/209 blocks) await
  resumption after the 22:25:59 controller restart. On the GTX 1080 Ti (compute
  capability 6.1) `torch.cuda.is_bf16_supported()` is true and tiny bfloat16
  matmul succeeds (torch 2.5.1 emulation), but there are no native bf16 tensor
  cores; 13B full-model memory/throughput remains unmeasured until shard 6
  completes. Config `max_position_embeddings` is 2048; weights total 26.03 GB
  against 33 GB across three 11 GiB cards.
