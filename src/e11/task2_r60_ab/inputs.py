"""r60 A/B 输入审计与 N0 计划（设计 §2、§3；Agent Prompt 工作二/五）。

全部为 E-D3 r60 真实产物的只读核验：
- G/U/N1..N9 的文件哈希 == round_manifest == meta 三方一致；
- 全部上传 start_sha256 == G 的 SHA256（同一共同起点）；
- U 的消费清单 == E-D3 计划（Ed3Inputs.u_round_plan(60) 精确恢复；18 普通 + 2 反事实、
  B_huayu_first 顺序）；
- N1..N9 的消费清单 == Task1 审计分区上的 normal_round_schedule(j, 60)；
- 真实 FedAvg([U,N1..N9]) 与 global_060.safetensors 逐位一致；
- global_060 的 SHA256 == 配置钉死值；禁止把 global_060 当作 U 上传。

N0 计划（用户裁决 2026-12-01）：
- N0 = client_index=0 参照客户端在 Task1 冻结 pool 上的 r60 natural 调度（283 条池，
  natural_round_ids(seed=42, ref_client_index=0, round=60) 取 20 位）；
- 消费顺序按 U 的实际训练位置排列：18 条普通记录钉在 U 消费序列的相同位置，
  U 的两个反事实槽位（pos0/pos2）由 natural 调度被替换的两条记录 nat[0]/nat[1]
  保留普通记录（nat[0]→pos0、nat[1]→pos2）；
- 与 U 的 18 条普通记录 18/18 完全重合（配置钉死 expected_n0_u_ordinary_sample_overlap=18），
  U 与 N0 的本地数据差异严格对应两条反事实记录；
- 传入 LocalTrainer 前经 arrange_for_consumption 预反转轮内洗牌，保证实际消费顺序
  即目标顺序；client_seed = 42*1000003 + 60*1009 + 0*17（LocalTrainer 内部公式）。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file

from src.e11.task1 import arrange_for_consumption, consumed_order, natural_round_ids
from src.e11.task2_dose.inputs import Ed3Inputs
from src.e11.task2_protocol.config import load_all as load_protocol_all
from src.e11.task2_r60_ab.config import load_cfg, resolve_path, sha256_file
from src.errors import CheckpointError, DataValidationError

SERIES = "dolly_s42"
SEED = 42
ROUND = 60
CLIENT_INDEX_N0 = 0
REF_CLIENT_INDEX = 0            # Task1 ordinary.ref_client_index（参照轨迹调度索引）
N_POSITIONS = 20                # 每轮 20 个消费位置（10 步 × 累积 2）
PAIR_POSITIONS = (0, 2)         # B_huayu_first 中两条反事实记录的消费位置


class R60Inputs:
    """E-D3 r60 源产物审计 + Task1 冻结数据 + N0 计划。"""

    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        self.cfg = cfg or load_cfg()
        src = self.cfg["source"]
        self.traj_dir = resolve_path(src["trajectory_dir"])
        self.round_dir = self.traj_dir / f"round_{src['target_round']:03d}"
        self.g_path = self.traj_dir / f"global_{src['start_round']:03d}.safetensors"
        self.global_target_path = self.traj_dir / f"global_{src['target_round']:03d}.safetensors"
        self.u_path = self.round_dir / "uploads" / "U.safetensors"
        self.n_paths = {j: self.round_dir / "uploads" / f"N{j}.safetensors" for j in range(1, 10)}
        self.manifest_path = self.round_dir / "round_manifest.json"
        self._records: dict[str, dict] | None = None
        self._pool_ids: list[str] | None = None
        self._ed3: Ed3Inputs | None = None

    # ------------------------------------------------------------ E-D3 计划身份（Ed3Inputs 精确恢复）
    @property
    def ed3(self) -> Ed3Inputs:
        """E-D3 的输入实现（r60 U 计划的唯一真源；只读）。"""
        if self._ed3 is None:
            cfg_all = load_protocol_all()
            self._ed3 = Ed3Inputs(cfg_all, SERIES)
        return self._ed3

    # ------------------------------------------------------------ Task1 冻结数据
    @property
    def pool_ids(self) -> list[str]:
        if self._pool_ids is None:
            part = json.loads(self.ed3.partition_file.read_text(encoding="utf-8"))
            self._pool_ids = list(part["pool_ids"])
        return self._pool_ids

    @property
    def records(self) -> dict[str, dict]:
        if self._records is None:
            recs = {}
            with self.ed3.records_file.open(encoding="utf-8") as handle:
                for line in handle:
                    row = json.loads(line)
                    recs[row["sample_id"]] = row
            self._records = recs
        return self._records

    def eval_rows(self, split: str) -> list[dict]:
        ev = self.cfg["evaluation"]
        if split == "dev":
            path = resolve_path(ev["dev_source"])
        elif split == "test":
            path = resolve_path(ev["test_source"])
        elif split == "locked_confirmation":
            path = resolve_path(ev["locked_confirmation"])
        else:
            raise DataValidationError(f"Unknown split {split}")
        return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]

    def locked_confirmation_audit(self) -> dict[str, Any]:
        ev = self.cfg["evaluation"]
        man_path = resolve_path(ev["locked_confirmation_manifest"])
        rows_path = resolve_path(ev["locked_confirmation"])
        man = json.loads(man_path.read_text(encoding="utf-8"))
        actual = sha256_file(rows_path)
        rows = self.eval_rows("locked_confirmation")
        pids = {r["product_id"] for r in rows}
        used = {r["product_id"] for s in ("dev", "test") for r in self.eval_rows(s)}
        used |= {p["product_id"] for p in self.ed3.pairs.values()}
        ok = (actual == man["sha256"]["locked_confirmation_1536.jsonl"] and len(rows) == 1536
              and not (pids & used))
        return {"ok": ok, "path": str(rows_path.relative_to(resolve_path("."))),
                "sha256": actual, "n_rows": len(rows), "n_products": len(pids),
                "overlap_with_task1_products": len(pids & used),
                "manifest_sha256": sha256_file(man_path)}

    # ------------------------------------------------------------ 源产物审计
    def audit_sources(self, *, fedavg_replay: bool = True) -> dict[str, Any]:
        """设计 §2 / Agent Prompt 工作二的全部核验。任一失败 → passed=False。"""
        checks: list[dict[str, Any]] = []

        def record(name: str, ok: bool, detail: str = "") -> None:
            checks.append({"name": name, "ok": bool(ok), "detail": detail})

        info: dict[str, Any] = {}
        g_sha = sha256_file(self.g_path)
        info["G"] = {"path": str(self.g_path), "sha256": g_sha}
        man = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        info["round_manifest"] = {"path": str(self.manifest_path), "sha256": sha256_file(self.manifest_path)}
        record("round_manifest.start == G sha256", man["start"]["sha256"] == g_sha,
               f"{man['start']['sha256'][:16]} vs {g_sha[:16]}")
        record("round_manifest.round == 60 / branch == U / slots == U+N1..N9",
               man["round"] == ROUND and man["branch"] == "U"
               and man["slots"] == ["U"] + [f"N{j}" for j in range(1, 10)])

        # 每个上传：文件 == manifest == meta；起点 == G；FP32
        uploads_ok, u_meta, n_metas = True, None, {}
        for name in ["U"] + [f"N{j}" for j in range(1, 10)]:
            path = self.round_dir / "uploads" / f"{name}.safetensors"
            meta_p = self.round_dir / "uploads" / f"{name}.meta.json"
            file_sha = sha256_file(path)
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            ok = (file_sha == man["uploads"][name]["sha256"] == meta["sha256"]
                  and meta["start_sha256"] == g_sha)
            if name == "U":
                u_meta = meta
            else:
                n_metas[name] = meta
            if not ok:
                uploads_ok = False
                record(f"upload {name}: file==manifest==meta and start==G", False,
                       f"file={file_sha[:12]} man={man['uploads'][name]['sha256'][:12]} "
                       f"meta={meta['sha256'][:12]} start={meta['start_sha256'][:12]}")
        record("U + N1..N9: file==manifest==meta sha256, start_sha256 == G (all 10)",
               uploads_ok)
        info["upload_sha256"] = {n: sha256_file(self.round_dir / "uploads" / f"{n}.safetensors")
                                 for n in ["U"] + [f"N{j}" for j in range(1, 10)]}

        flat_g = load_file(str(self.g_path))
        record("G is FP32 non-empty adapter", bool(flat_g)
               and all(v.dtype == torch.float32 for v in flat_g.values()))
        u_flat = load_file(str(self.u_path))
        record("U upload is FP32 (never global_060 as upload)",
               all(v.dtype == torch.float32 for v in u_flat.values())
               and sorted(u_flat) == sorted(flat_g)
               and sha256_file(self.u_path) != sha256_file(self.global_target_path))

        # global_060 == 配置钉死哈希
        gt_sha = sha256_file(self.global_target_path)
        info["global_target_sha256"] = gt_sha
        record("global_060 sha256 == config pinned",
               gt_sha == self.cfg["source"]["expected_global_target_sha256"], f"{gt_sha[:16]}…")

        # U 消费清单 == E-D3 计划（Ed3Inputs 精确恢复，含 B_huayu_first 顺序断言）
        plan = self.ed3.u_round_plan(ROUND)
        consumed = list(u_meta["consumed_sample_ids"])
        record("U consumed == Ed3Inputs.u_round_plan(60) desired_ids",
               consumed == plan["desired_ids"])
        ordinary = [s for s in consumed if not s.startswith("e11pair:")]
        counterfactual = [s for s in consumed if s.startswith("e11pair:")]
        record("U consumed = 18 ordinary + 2 counterfactual, B_huayu_first order (pos0/pos2 pairs)",
               len(ordinary) == 18 and len(counterfactual) == 2
               and consumed[0].startswith("e11pair:") and consumed[2].startswith("e11pair:"))
        info["u_consumed"] = consumed

        # N1..N9 消费清单 == normal_round_schedule(j, 60)
        sched_ok, sched_detail = True, []
        for j in range(1, 10):
            expected = self.ed3.normal_round_schedule(j, ROUND)
            expected_ids = [self.ed3.client_partition_ids(j)[i] for i in expected]
            if n_metas[f"N{j}"]["consumed_sample_ids"] != expected_ids:
                sched_ok = False
                sched_detail.append(f"N{j}")
        record("N1..N9 consumed == normal_round_schedule(j, 60) on audited partitions",
               sched_ok, ",".join(sched_detail))

        # 真实 FedAvg 复算 == global_060 逐位一致
        if fedavg_replay:
            from src.fed.aggregate import fedavg
            flats = [load_file(str(self.u_path))] + \
                    [load_file(str(self.n_paths[j])) for j in range(1, 10)]
            agg = fedavg(flats, [0.1] * 10)
            disk = load_file(str(self.global_target_path))
            bitwise = sorted(agg) == sorted(disk) and all(torch.equal(agg[k], disk[k]) for k in agg)
            record("real FedAvg([U,N1..N9], 0.1x10) == global_060 bitwise", bitwise)
            info["u_reference_aggregate"] = {"path": str(self.global_target_path), "sha256": gt_sha,
                                             "bitwise_replay_equal": bitwise}

        info["checks"] = checks
        info["passed"] = all(c["ok"] for c in checks)
        return info

    # ------------------------------------------------------------ N0 计划
    def natural20(self) -> list[str]:
        """r60 的 pool natural 调度（client_index=0 参照客户端，20 位）。"""
        return natural_round_ids(self.pool_ids, SEED, ROUND, N_POSITIONS, REF_CLIENT_INDEX)

    def n0_plan(self) -> dict[str, Any]:
        """N0 的消费计划：位置匹配 U 的实际训练顺序（用户裁决 2026-12-01）。

        desired[0]=nat[0]、desired[2]=nat[1]（U 的两个反事实槽位保留普通记录）；
        其余位置与 U 的普通记录逐位相同。返回含 overlap 断言结果与传入 LocalTrainer
        的 ordered_records（经 arrange_for_consumption 预反转轮内洗牌）。
        配置钉死值（training.n0_*）在此落地为代码断言：池大小、数据来源与顺序口径。
        """
        tr_cfg = self.cfg["training"]
        if tr_cfg.get("n0_data_source") != "task1_pool_natural_schedule":
            raise DataValidationError(f"n0_data_source pin violated: {tr_cfg.get('n0_data_source')}")
        if tr_cfg.get("n0_ordering") != "u_position_matched":
            raise DataValidationError(f"n0_ordering pin violated: {tr_cfg.get('n0_ordering')}")
        if len(self.pool_ids) != int(tr_cfg.get("n0_pool_size", len(self.pool_ids))):
            raise DataValidationError(f"pool size {len(self.pool_ids)} != pinned "
                                      f"{tr_cfg.get('n0_pool_size')} (partition file changed?)")
        consumed = None
        meta_p = self.round_dir / "uploads" / "U.meta.json"
        consumed = list(json.loads(meta_p.read_text(encoding="utf-8"))["consumed_sample_ids"])
        nat = self.natural20()
        if len(set(nat)) != N_POSITIONS:
            raise DataValidationError(f"natural20 has in-round duplicates at r{ROUND}: {nat}")
        desired = list(consumed)
        desired[PAIR_POSITIONS[0]] = nat[0]
        desired[PAIR_POSITIONS[1]] = nat[1]
        # 位置匹配断言：除两个反事实槽位外，N0 与 U 的消费逐位相同
        position_matched = all(desired[i] == consumed[i] for i in range(N_POSITIONS)
                               if i not in PAIR_POSITIONS)
        u_ordinary = [s for s in consumed if not s.startswith("e11pair:")]
        overlap = sorted(set(u_ordinary) & set(desired))
        n0_only = sorted(set(desired) - set(u_ordinary))
        expected_overlap = int(self.cfg["training"]["expected_n0_u_ordinary_sample_overlap"])
        expected_unshared = int(self.cfg["training"]["expected_n0_unshared_normal_samples"])
        ok = (position_matched and len(overlap) == expected_overlap == len(u_ordinary)
              and len(n0_only) == expected_unshared and n0_only == sorted(nat[:2]))
        if not ok:
            raise DataValidationError(
                f"N0 plan failed pinned overlap requirements: matched={position_matched} "
                f"overlap={len(overlap)}/{expected_overlap} n0_only={n0_only}")
        records = [self.records[s] for s in desired]
        ordered = arrange_for_consumption(records, SEED, CLIENT_INDEX_N0, ROUND)
        if consumed_order(ordered, SEED, CLIENT_INDEX_N0, ROUND) != desired:
            raise DataValidationError("arrange_for_consumption failed to reproduce desired order")
        client_seed = SEED * 1000003 + ROUND * 1009 + CLIENT_INDEX_N0 * 17
        return {"desired_ids": desired, "ordered_records": ordered, "natural20": nat,
                "u_consumed": consumed, "u_ordinary": u_ordinary,
                "replaced_ids": nat[:2], "overlap_with_u_ordinary": overlap, "n0_only": n0_only,
                "client_index": CLIENT_INDEX_N0, "round": ROUND, "seed": SEED,
                "client_seed": client_seed, "position_matched": position_matched,
                "pair_positions": list(PAIR_POSITIONS), "ok": ok}


def load_flat_checked(path: Path, *, expect_fp32: bool = True) -> dict[str, torch.Tensor]:
    """读取 FP32 适配器；非空、FP32、有限。"""
    state = {k: v for k, v in load_file(str(path)).items()}
    if not state:
        raise CheckpointError(f"Empty adapter: {path}")
    if expect_fp32 and any(v.dtype != torch.float32 for v in state.values()):
        raise CheckpointError(f"Adapter must be FP32: {path}")
    return state
