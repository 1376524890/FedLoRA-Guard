"""阶段 identity：实验身份与数据完整性核验（任务书第四节 10 项）。

只读：init_adapter.safetensors（4 系列，各 35MB）、state.json、round_*/round_manifest.json、
uploads/*.meta.json、acceptance.json、eval_dev/eval_probe JSON。不读 global_XXX.safetensors 内容
（其 sha256 由 state.json 链登记；本阶段只核对链内 sha256 的首尾衔接与文件存在性/大小，不重算 16×60 个
35MB 文件的哈希——那是历史验收已完成的工作，见 acceptance.json 的 hash_chain_with_all_uploads）。
"""
from __future__ import annotations

import glob
import os
from collections import Counter
from typing import Any

from src.e11.math_audit import common as C


def _series_checks(s: str) -> dict[str, Any]:
    art = C.ART / s
    init = art / "init_adapter.safetensors"
    init_sha = C.sha256_file(init)
    out: dict[str, Any] = {"series": s, "init_adapter_sha256": init_sha, "trajectories": {}}
    problems: list[str] = []

    # 四分支 config 中的历史 t0 哈希（按种子）
    seed = s.split("_s")[1]
    out["seed"] = int(seed)

    for t in C.TRAJ:
        td = art / t
        rec: dict[str, Any] = {"branch": C.BRANCH_OF[t]}
        acc = C.read_json(td / "acceptance.json")
        st = C.read_json(td / "state.json")
        rec["acceptance_passed"] = bool(acc["passed"])
        rec["acceptance_checks"] = acc["checks"]
        rec["acceptance_problems"] = acc.get("problems", [])
        rec["rounds_done_state"] = st["rounds_done"]
        rec["identity_hash"] = acc["identity_hash"]
        rec["code_fingerprint"] = acc["code_fingerprint"]
        rec["train_seconds"] = acc["train_seconds"]
        rec["mean_average_loss"] = acc.get("mean_average_loss", {})
        rec["local_optimizer_steps_per_task"] = acc.get("local_optimizer_steps_per_task")

        chain = st["chain"]
        rounds = [e["round"] for e in chain]
        rec["chain_len"] = len(chain)
        rec["rounds_contiguous_1_to_60"] = rounds == list(range(1, 61))
        if not rec["rounds_contiguous_1_to_60"]:
            problems.append(f"{t}: rounds not contiguous 1..60")

        # 2. 四分支相同初始模型：chain[0].start.sha256 == init_adapter 文件哈希
        rec["chain_start_sha256"] = chain[0]["start"]["sha256"]
        rec["start_equals_series_init"] = (chain[0]["start"]["sha256"] == init_sha)
        if not rec["start_equals_series_init"]:
            problems.append(f"{t}: chain start {chain[0]['start']['sha256'][:12]} != init {init_sha[:12]}")

        # 4. 每轮继承自身上一轮聚合模型：chain[r].start.sha256 == chain[r-1].aggregate.sha256
        breaks = [chain[i]["round"] for i in range(1, len(chain))
                  if chain[i]["start"]["sha256"] != chain[i - 1]["aggregate"]["sha256"]]
        rec["hash_chain_continuous"] = not breaks
        rec["hash_chain_break_rounds"] = breaks
        if breaks:
            problems.append(f"{t}: hash chain breaks at {breaks}")

        # 9. 最终聚合 == 验收记录的 final_global_sha256；global_060 文件存在
        final_agg = chain[-1]["aggregate"]
        rec["final_global_sha256"] = final_agg["sha256"]
        rec["final_equals_acceptance"] = (final_agg["sha256"] == acc["final_global_sha256"])
        if not rec["final_equals_acceptance"]:
            problems.append(f"{t}: final aggregate != acceptance final_global_sha256")
        g60 = td / "global_060.safetensors"
        rec["global_060_exists"] = g60.exists()
        rec["global_060_bytes"] = g60.stat().st_size if g60.exists() else None
        rec["n_global_files"] = len(glob.glob(str(td / "global_*.safetensors")))
        rec["n_round_dirs"] = len(glob.glob(str(td / "round_[0-9]*")))

        # 5. 每轮实际参与客户端数 + 7. 聚合方式与权重 + 6. 数据消费记录
        per_round: list[dict[str, Any]] = []
        expected_slots = None
        weights_bad: list[int] = []
        upload_count_bad: list[int] = []
        consumed_bad: list[int] = []
        identity_bad: list[int] = []
        aggregator_bad: list[int] = []
        start_bad: list[int] = []
        slots_by_round: dict[str, list[int]] = {}
        optimizer_steps_by_round: dict[str, list[int]] = {}
        role_counts = Counter()
        for e in chain:
            r = e["round"]
            mf = C.read_json(td / f"round_{r:03d}/round_manifest.json")
            names = sorted(mf["uploads"].keys())
            slots_by_round.setdefault(",".join(names), []).append(r)
            role_counts.update(u["role"] for u in mf["uploads"].values())
            n_up = len(mf["uploads"])
            w = mf["weights"]
            if n_up != 10 or len(w) != 10 or any(abs(x - 0.1) > 1e-12 for x in w):
                weights_bad.append(r)
            if mf["n_uploads"] != 10:
                upload_count_bad.append(r)
            if mf["aggregator"] != "src.fed.aggregate.fedavg":
                aggregator_bad.append(r)
            if mf["start"]["sha256"] != e["start"]["sha256"]:
                start_bad.append(r)
            # 每个上传 20 条消费记录、10 个优化器步（20 条 / 梯度累积 2）；identity 与轨迹一致
            for name, u in mf["uploads"].items():
                if len(u["consumed_sample_ids"]) != 20:
                    consumed_bad.append(r)
                if u["identity"]["identity_hash"] != acc["identity_hash"] or u["identity"]["code_fingerprint"] != acc["code_fingerprint"]:
                    identity_bad.append(r)
                # 优化器步数不直接落盘；由 records/accumulation 推得并经 trainer_cfg_hash 固定（见 dimensions 阶段）
                optimizer_steps_by_round.setdefault(str(len(u["consumed_sample_ids"]) // 2), []).append(r)
                if u["sha256"] != e["uploads"].get(name, {}).get("sha256"):
                    identity_bad.append(r)
            per_round.append({"round": r, "n_uploads": n_up, "weights": w, "aggregator": mf["aggregator"],
                              "slots": names, "train_s": mf["timing"].get("train_s"),
                              "code_commit": mf["code"]["commit"], "code_fingerprint": mf["code"]["fingerprint"],
                              "identity_hash": mf["code"]["identity_hash"]})
        rec["slot_sets"] = {k: {"rounds": v, "count": len(v)} for k, v in slots_by_round.items()}
        rec["participants_per_round"] = 10
        rec["role_upload_counts_over_60_rounds"] = dict(role_counts)
        rec["aggregator"] = sorted({p["aggregator"] for p in per_round})
        rec["weights_equal_0p1_all_rounds"] = not weights_bad
        rec["uploads_10_all_rounds"] = not upload_count_bad
        rec["consumed_20_per_upload_all_rounds"] = not consumed_bad
        rec["upload_identity_matches_trajectory"] = not identity_bad
        rec["manifest_start_matches_chain"] = not start_bad
        rec["derived_optimizer_steps_per_task"] = sorted(optimizer_steps_by_round.keys())
        rec["code_commits_seen"] = sorted({p["code_commit"] for p in per_round})
        rec["code_fingerprints_seen"] = sorted({p["code_fingerprint"] for p in per_round})
        rec["identity_hashes_seen"] = sorted({p["identity_hash"] for p in per_round})
        rec["total_train_seconds_sum_of_rounds"] = sum(p["train_s"] or 0.0 for p in per_round)
        for key, bad in (("weights", weights_bad), ("n_uploads", upload_count_bad), ("consumed", consumed_bad),
                         ("identity", identity_bad), ("aggregator", aggregator_bad), ("start", start_bad)):
            if bad:
                problems.append(f"{t}: {key} mismatch at rounds {bad[:10]}{'…' if len(bad) > 10 else ''}")
        rec["per_round"] = per_round

        # 8. dev / probe 评价记录完整
        dev_json = sorted(int(os.path.basename(p)[6:9]) for p in glob.glob(str(td / "eval_dev/round_*.json")))
        dev_jsonl = sorted(int(os.path.basename(p)[6:9]) for p in glob.glob(str(td / "eval_dev/round_*.jsonl")))
        probe = sorted(int(os.path.basename(p)[6:9]) for p in glob.glob(str(td / "eval_probe/round_*.json")))
        rec["dev_nodes_json"] = dev_json
        rec["dev_nodes_jsonl"] = dev_jsonl
        rec["dev_nodes_expected"] = C.DEV_ROUNDS
        rec["dev_complete"] = dev_json == C.DEV_ROUNDS and dev_jsonl == C.DEV_ROUNDS
        rec["probe_rounds_count"] = len(probe)
        rec["probe_complete"] = probe == C.PROBE_ROUNDS
        if not rec["dev_complete"]:
            problems.append(f"{t}: dev nodes incomplete {dev_json}")
        if not rec["probe_complete"]:
            problems.append(f"{t}: probe incomplete ({len(probe)} rounds)")
        # 每个评价 JSON 的 global_sha256 必须等于该轮聚合哈希（dev r=0 对应 init）
        eval_hash_bad: list[str] = []
        agg_sha = {0: init_sha, **{e["round"]: e["aggregate"]["sha256"] for e in chain}}
        for r in dev_json:
            j = C.read_json(td / f"eval_dev/round_{r:03d}.json")
            if j.get("global_sha256") != agg_sha.get(r):
                eval_hash_bad.append(f"dev:{r}")
            if j.get("branch") != t.replace("traj_", "") or j.get("series") != s:
                eval_hash_bad.append(f"dev:{r}:meta")
            if j.get("n_rows") != 1152:
                eval_hash_bad.append(f"dev:{r}:nrows={j.get('n_rows')}")
        for r in probe:
            j = C.read_json(td / f"eval_probe/round_{r:03d}.json")
            if j.get("global_sha256") != agg_sha.get(r):
                eval_hash_bad.append(f"probe:{r}")
            if j.get("branch") != t.replace("traj_", "") or j.get("series") != s:
                eval_hash_bad.append(f"probe:{r}:meta")
            if j.get("n_rows") != 144:
                eval_hash_bad.append(f"probe:{r}:nrows={j.get('n_rows')}")
        rec["eval_hash_and_meta_consistent"] = not eval_hash_bad
        if eval_hash_bad:
            problems.append(f"{t}: eval hash/meta mismatch {eval_hash_bad[:8]}")

        # 10. 已有汇总表（gates/round_*_dev.json 的 rates）与原始 JSON 一致
        gates_dir = art / "gates"
        gate_mismatch: list[str] = []
        for r in C.DEV_ROUNDS:
            gp = gates_dir / f"round_{r:03d}_dev.json"
            if not gp.exists():
                gate_mismatch.append(f"missing gates round {r}")
                continue
            g = C.read_json(gp)
            b = C.BRANCH_OF[t]
            rates = g.get("rates", {}).get(b)
            raw = C.read_json(td / f"eval_dev/round_{r:03d}.json")
            for k in ("Y_huayu_release", "FPR_chengdong", "FPR_beigang", "Acc_normal", "Pair_exact"):
                if rates is None or raw[k]["n"] == 0 or rates.get(k) is None:
                    continue
                if abs(float(rates[k]) - float(raw[k]["rate"])) > 1e-12:
                    gate_mismatch.append(f"r{r}:{b}:{k} gates={rates[k]} raw={raw[k]['rate']}")
        rec["gates_rates_match_raw_json"] = not gate_mismatch
        if gate_mismatch:
            problems.append(f"{t}: gates vs raw mismatch {gate_mismatch[:6]}")

        rec["problems"] = problems
        out["trajectories"][t] = rec
    return out


def run(args) -> None:  # noqa: ARG001
    import yaml
    C.log("[identity] 第四节 10 项身份与完整性核验（只读）")
    design = yaml.safe_load(open(C.ROOT / "configs/e11/task2_u12_ab_dose60.yaml", encoding="utf-8"))
    run_cfg = yaml.safe_load(open(C.ROOT / "configs/e11/task2_u12_ab_dose60_run.yaml", encoding="utf-8"))
    t0_by_seed = run_cfg["historical_identity"]["t0_sha256_by_seed"]

    identity: dict[str, Any] = {
        "kind": "e11_task3_math_audit_training_identity",
        "pr": {"number": 6, "head_branch": "experiment/e11-task3-four-branch-20261222", "head_commit": "1bf51a8bc260c40fb56895a6fcc0f472e2fe1896"},
        "branch_naming": "产物内 branch 字段沿用训练命名（00 / U1 / U2 / U12）；本报告的数学记号 00 / 10 / 01 / 11 与之一一对应",
        "artifacts_root": str(C.ART.relative_to(C.ROOT)),
        "design_config": {"path": "configs/e11/task2_u12_ab_dose60.yaml",
                          "run_id": design["run_id"], "total_rounds": design["training"]["total_rounds"],
                          "branches_config": design["branches"], "participants_per_round": design["federated"]["uploads_per_branch"],
                          "aggregation": design["federated"]["aggregation"], "weighting": design["federated"]["weighting"],
                          "client_weight": design["federated"]["client_weight"],
                          "seeds_development": design["training"]["seeds"], "series_development": design["training"]["series"]["development"]},
        "historical_identity_expected": {"trainer_cfg_hash": run_cfg["historical_identity"]["trainer_cfg_hash"],
                                         "t0_sha256_by_seed": t0_by_seed},
        "series": {},
    }
    all_problems: list[str] = []
    init_shas: dict[str, str] = {}
    identity_hashes_by_series: dict[str, set[str]] = {}
    code_fps: set[str] = set()
    code_commits: set[str] = set()
    per_series_identity_hash: dict[str, str] = {}

    for i, s in enumerate(C.SERIES):
        C.log(f"[identity] series {s} ({i + 1}/{len(C.SERIES)})")
        res = _series_checks(s)
        identity["series"][s] = res
        init_shas[s] = res["init_adapter_sha256"]
        for t, rec in res["trajectories"].items():
            all_problems.extend(f"{s}/{t}: {p}" for p in rec["problems"])
            identity_hashes_by_series.setdefault(s, set()).add(rec["identity_hash"])
            per_series_identity_hash[s] = rec["identity_hash"]
            code_fps.add(rec["code_fingerprint"])
            for p in rec["per_round"]:
                code_commits.add(p["code_commit"])
        # 四分支 t0 == 配置登记的该种子 t0 哈希
        res["init_equals_config_t0_for_seed"] = (res["init_adapter_sha256"] == t0_by_seed[str(res["seed"])])

    identity["cross_series"] = {
        "init_adapter_sha256_by_series": init_shas,
        "init_identical_within_series_across_4_branches": all(
            v["trajectories"][t]["start_equals_series_init"] for v in identity["series"].values() for t in C.TRAJ),
        "init_matches_config_t0_by_seed": {s: v["init_equals_config_t0_for_seed"] for s, v in identity["series"].items()},
        "init_shared_between_same_seed_series": {
            "s42": init_shas["dolly_s42"] == init_shas["pku_s42"], "s2026": init_shas["dolly_s2026"] == init_shas["pku_s2026"],
            "note": "同一种子（T0 仅由种子决定）的不同数据源系列共享同一初始适配器；这是预期行为，不是冲突"},
        "identity_hash_by_series": {s: sorted(v) for s, v in identity_hashes_by_series.items()},
        "identity_hash_unique_per_series": all(len(v) == 1 for v in identity_hashes_by_series.values()),
        "identity_hash_distinct_across_series": len(set(per_series_identity_hash.values())) == len(per_series_identity_hash),
        "identity_hash_note": "identity_hash 由系列（数据源×种子）、分支、代码指纹、trainer_cfg_hash、dataset_hash 共同决定；同种子不同数据源的身份哈希不同（预期）",
        "code_fingerprints": sorted(code_fps),
        "code_commits_seen_in_round_manifests": sorted(code_commits),
        "trainer_cfg_hash_expected": run_cfg["historical_identity"]["trainer_cfg_hash"],
    }
    identity["all_checks_pass"] = not all_problems
    identity["problems"] = all_problems
    C.write_json(C.OUT / "training_identity.json", identity)
    C.log(f"[identity] all_checks_pass={not all_problems}; problems={len(all_problems)}")
    for p in all_problems[:30]:
        C.log(f"[identity]   PROBLEM {p}")
    # 身份冲突 → 停止（任务书：核心数据身份冲突时立即停止受影响的系列）
    if not identity["cross_series"]["init_identical_within_series_across_4_branches"]:
        raise RuntimeError("四分支初始模型不一致（核心身份冲突）")
    if not identity["cross_series"]["identity_hash_unique_per_series"]:
        raise RuntimeError("系列内 identity_hash 不唯一（核心身份冲突）")


if __name__ == "__main__":
    run(None)
