"""E-D3b（r61–84 稳定性延长）核心：输入扩展、断点续训 runner、开跑前核验、
GPU0 并发上传评价器与 gate_strong 逐轮稳定性分析器。

镜像 E-D3（runner.py::Ed3Runner）的已验证模式，唯一差异是恢复层级多一级：
  r1..30  → P1 目录（只读）          artifacts/task2_protocol_20261127/dolly_s42/traj_{U,00}
  r31..60 → E-D3 目录（只读）        artifacts/task2_dose_20261129/dolly_s42/traj_{U,00}_ed3
  r61..84 → 本目录（新写）           artifacts/<ed3b_run_id>/dolly_s42/traj_{U,00}_ed3b

代码边界（dose 配置 code_boundary 同旨）：协议引擎 engine.py / inputs.py /
stages.py 一律不动（其哈希在 P1/E-D3 训练身份内）；本模块全部为新增代码。
E-D3b 从 E-D3 真实第 60 轮检查点续训，U 与 00 从各自的 global_060 恢复
（两者哈希不同，禁止共用）；仅加载权重不构成完整续训身份——bootstrap 必须复制
完整历史运行状态（chain/identity/evals/rounds_done）并通过 ed3b_precheck 全部核验。
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any

import torch

from src.e11.task2_protocol.algebra import server_aggregate, client_weights, slots_for
from src.e11.task2_protocol.config import resolve_path, sha256_file
from src.e11.task2_protocol.engine import TrajectoryRunner, code_fingerprint, read_json
from src.e11.task2_protocol.stages import gate_strong
from src.e11.task2_dose.inputs import Ed3Inputs, build_dose_round_plan
from src.e11.task2_dose.runner import DoseSeriesRuntime
from src.errors import CheckpointError, ConfigurationError

ED3B_RUN_ID = "task2_dose_ed3b_20261130"
DOSE_RUN_ID = "task2_dose_20261129"
P1_RUN_ID = "task2_protocol_20261127"
ED3B_EVAL_DEV_NEW = (65, 70, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84)
ED3B_EVAL_TEST_NEW = (84,)
ED3B_RESUME_ROUNDS = 60
ED3B_TARGET_ROUNDS = 84
ED3B_UPLOAD_EVAL_ROUNDS = tuple(range(61, 85))
# E-D3 r60 终点聚合哈希（钉死常量，镜像 P1_GLOBAL_030_SHA 先例；U 与 00 各自独立，禁止共用）
ED3_GLOBAL_060_SHA = {"U": "6be68980d9958ff0bc939516651e4497612639558b699465c3f53457da96e53b",
                      "00": "c0a1240a19f4b8a3657b3ae9ac041403b9886580983640329668198c906ec5bc"}
ED3B_DATA_REL = "reports/e11_task2_dose/dose_20261129/data/ed3b_pairs_r61_84.json"


def _ed3b_frozen_sha256() -> str:
    import yaml
    cfg = yaml.safe_load((Path(__file__).resolve().parents[3] / "configs/e11/task2_dose_ed3b.yaml")
                         .read_text(encoding="utf-8"))
    return str(cfg["frozen_data"]["ed3b_pairs_sha256"])


class Ed3bInputs(Ed3Inputs):
    """E-D3b 第 61–84 轮的 U 分支输入（r≤30 与 Task1 一致；31–60 与 E-D3 一致）。"""

    def __init__(self, cfg_all: dict[str, Any], series: str,
                 pairs_file: str | Path = ED3B_DATA_REL, *, base_rounds: int = 30) -> None:
        super().__init__(cfg_all, series, base_rounds=base_rounds)
        self.ed3b_file = resolve_path(str(pairs_file))
        ed3b = json.loads(self.ed3b_file.read_text(encoding="utf-8"))
        if ed3b.get("kind") != "e11_task2_dose_ed3b_pairs_r61_84":
            raise ConfigurationError(f"E-D3b 配对文件 kind 不符: {self.ed3b_file}")
        rows = ed3b["pairs_by_round"]
        if sorted(r["round"] for r in rows) != list(range(61, 85)):
            raise ConfigurationError("E-D3b 配对轮次不是 61..84")
        self.ed3b_pairs = {int(r["round"]): r for r in rows}
        self.ed3b_sha256 = sha256_file(self.ed3b_file)
        expected = _ed3b_frozen_sha256()
        if self.ed3b_sha256 != expected:
            raise ConfigurationError(f"E-D3b 冻结配对表 SHA256 不符: {self.ed3b_sha256} != {expected}")

    def u_round_plan(self, round_index: int) -> dict[str, Any]:
        if round_index in getattr(self, "_ed3b_plan_cache", {}):
            return self._ed3b_plan_cache[round_index]
        if round_index <= 60:
            plan = super().u_round_plan(round_index)
        else:
            pair = self.ed3b_pairs.get(round_index)
            if pair is None:
                raise ConfigurationError(f"E-D3b 第 {round_index} 轮无配对")
            pool_recs, pool_ids = self.pool_records()
            plan = build_dose_round_plan(pool_recs, pool_ids, [pair], self.seed, round_index, self.t1_cfg)
        if not hasattr(self, "_ed3b_plan_cache"):
            self._ed3b_plan_cache: dict[int, dict] = {}
        self._ed3b_plan_cache[round_index] = plan
        return plan

    def task1_consumed_ids(self) -> dict[int, list[str]]:
        """轮 1–30 = Task1 冻结清单；31–60 = E-D3 计划；61–84 = E-D3b 计划。"""
        if getattr(self, "_ed3b_consumed_cache", None) is None:
            out = super().task1_consumed_ids()
            for r in range(61, 85):
                out[r] = self.u_round_plan(r)["desired_ids"]
            self._ed3b_consumed_cache = out
        return self._ed3b_consumed_cache

    def ed3b_summary(self) -> dict[str, Any]:
        return {"pairs_file": str(self.ed3b_file.relative_to(resolve_path("."))),
                "pairs_sha256": self.ed3b_sha256,
                "stats": json.loads(self.ed3b_file.read_text(encoding="utf-8"))["stats"]}


class Ed3bRunner(TrajectoryRunner):
    """E-D3b 断点续训（branch ∈ {U, 00}；目录名 traj_{branch}_ed3b）。

    r ≤ 60 的一切路径重定向到 P1 / E-D3 目录（只读）；r61..84 写本目录。
    仅加载 global_060 权重不构成完整续训身份——bootstrap 从 E-D3 state.json
    复制完整历史运行状态（chain/identity/evals/rounds_done）。
    """

    def __init__(self, rt: DoseSeriesRuntime, *, branch: str, p1_traj_dir: Path,
                 ed3_traj_dir: Path, dir_name: str | None = None,
                 resume_rounds: int = ED3B_RESUME_ROUNDS) -> None:
        super().__init__(rt, branch)
        if branch not in ("U", "00"):
            raise ConfigurationError(f"E-D3b 只续训 U/00 分支，得到 {branch}")
        if branch == "U" and not isinstance(rt.inputs, Ed3bInputs):
            raise ConfigurationError("E-D3b U 分支需要 Ed3bInputs")
        self.p1_traj_dir = Path(p1_traj_dir)
        self.ed3_traj_dir = Path(ed3_traj_dir)
        self.resume_rounds = resume_rounds
        stray = rt.series_dir / f"traj_{branch}"   # super().__init__ 的副作用目录（未用即删）
        self.dir = rt.series_dir / (dir_name or f"traj_{branch}_ed3b")
        self.dir.mkdir(parents=True, exist_ok=True)
        try:
            stray.rmdir()
        except OSError:
            pass
        self.state_path = self.dir / "state.json"
        self.state = read_json(self.state_path) or {
            "series": rt.series, "branch": branch, "rounds_done": 0, "chain": [],
            "identity": None, "evals": {"dev": {}, "test": {}, "probe": {}}, "lambda_ab": None,
            "extension": None}
        self.state.setdefault("evals", {"dev": {}, "test": {}, "probe": {}})

    # ------------------------------------------------------------ 路径重定向（r ≤ 30 → P1；31–60 → E-D3；均只读）
    def global_path(self, r: int) -> Path:
        if 1 <= r <= 30:
            return self.p1_traj_dir / f"global_{r:03d}.safetensors"
        if 31 <= r <= self.resume_rounds:
            return self.ed3_traj_dir / f"global_{r:03d}.safetensors"
        return super().global_path(r)

    def round_dir(self, r: int) -> Path:
        """历史轮的上传/meta 路径同样两级重定向——verify_chain 核对历史上传 meta 提交标记。"""
        if 1 <= r <= 30:
            return self.p1_traj_dir / f"round_{r:03d}"
        if 31 <= r <= self.resume_rounds:
            return self.ed3_traj_dir / f"round_{r:03d}"
        return super().round_dir(r)

    def eval_prefix(self, r: int, split: str) -> Path:
        if r <= 30:
            return self.p1_traj_dir / f"eval_{split}" / f"round_{r:03d}"
        if r <= self.resume_rounds:
            return self.ed3_traj_dir / f"eval_{split}" / f"round_{r:03d}"
        return super().eval_prefix(r, split)

    def run_eval(self, key: str, default=None):
        if key == "dev_rounds":
            return sorted(set(super().run_eval(key, [])) | set(ED3B_EVAL_DEV_NEW))
        if key == "test_rounds":
            return sorted(set(super().run_eval(key, [])) | set(ED3B_EVAL_TEST_NEW))
        return super().run_eval(key, default)

    # ------------------------------------------------------------ 历史保护（r ≤ 60 全部禁止写）
    def run_round(self, r: int) -> dict[str, Any]:
        if r <= self.resume_rounds:
            raise CheckpointError(f"E-D3b 不得重训历史轮次 r={r}（P1/E-D3 目录只读）")
        return super().run_round(r)

    def evaluate(self, r: int, split: str) -> dict[str, Any]:
        if r <= self.resume_rounds:
            raise CheckpointError(f"E-D3b 不得改写历史评价 r={r}（P1/E-D3 目录只读；缺失即失败，不补写）")
        return super().evaluate(r, split)

    def evaluate_probe(self, r: int) -> dict[str, Any]:
        if r <= self.resume_rounds:
            raise CheckpointError(f"E-D3b 不得改写历史探针 r={r}（P1/E-D3 目录只读；缺失即失败，不补写）")
        return super().evaluate_probe(r)

    # ------------------------------------------------------------ bootstrap（完整历史运行状态恢复）
    def bootstrap(self, precheck: dict[str, Any]) -> dict[str, Any]:
        """用 E-D3 state 初始化 E-D3b 状态（幂等：已存在则核对一致性）。"""
        if not precheck.get("passed"):
            raise CheckpointError("ed3b_precheck 未通过，禁止 bootstrap")
        ed3_state = read_json(self.ed3_traj_dir / "state.json")
        if ed3_state is None or int(ed3_state["rounds_done"]) != self.resume_rounds:
            raise CheckpointError("E-D3 state.json 缺失或 rounds_done != 60")
        if self.state.get("extension") is None:
            self.state["chain"] = ed3_state["chain"]
            self.state["identity"] = ed3_state["identity"]
            self.state["evals"] = ed3_state["evals"]
            self.state["rounds_done"] = self.resume_rounds
            self.state["extension"] = {
                "kind": "e11_task2_dose_ed3b_extension", "resume_from_run": DOSE_RUN_ID,
                "resume_rounds": self.resume_rounds,
                "p1_traj_dir": str(self.p1_traj_dir), "ed3_traj_dir": str(self.ed3_traj_dir),
                "precheck": precheck,
                "pairs": (self.rt.inputs.ed3b_summary() if isinstance(self.rt.inputs, Ed3bInputs)
                          else {"branch": "00", "note": "无反事实配对"}),
                "created_ts": time.time()}
            self._write_state()
        else:
            ext = self.state["extension"]
            if ext.get("resume_from_run") != DOSE_RUN_ID or ext.get("ed3_traj_dir") != str(self.ed3_traj_dir):
                raise CheckpointError("已存在的扩展状态指向不同的 E-D3 目录")
            if self.state["chain"] != ed3_state["chain"]:
                raise CheckpointError("E-D3 链与扩展状态记录不一致（E-D3 被改动？）")
            expected_pairs = (self.rt.inputs.ed3b_summary() if isinstance(self.rt.inputs, Ed3bInputs)
                              else {"branch": "00", "note": "无反事实配对"})
            if ext.get("pairs") != expected_pairs:
                raise CheckpointError("E-D3b 冻结配对数据哈希与扩展状态不一致")
        return self.state


# ---------------------------------------------------------------- E-D3b 开跑前核验
def replay_r60_aggregate(ed3_traj_dir: Path, rt) -> dict[str, Any]:
    """第 60 轮聚合复算：真实 FedAvg(10 上传) 与磁盘 global_060 逐位一致。"""
    slots = slots_for("U")
    rdir = ed3_traj_dir / "round_060" / "uploads"
    flats = [rt.load_flat(rdir / f"{n}.safetensors") for n in slots]
    agg = server_aggregate(flats, client_weights(len(slots)))
    disk = rt.load_flat(ed3_traj_dir / "global_060.safetensors")
    bitwise = sorted(agg) == sorted(disk) and all(torch.equal(agg[k], disk[k]) for k in agg)
    return {"round": 60, "slots": slots, "bitwise_equal": bitwise,
            "disk_sha256": sha256_file(ed3_traj_dir / "global_060.safetensors")}


def backup_ed3_traj(src_dir: Path, dest: Path) -> dict[str, Any]:
    """rsync 快照备份（真实拷贝；已存在则增量同步）。"""
    dest.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    proc = subprocess.run(["rsync", "-a", str(src_dir) + "/", str(dest) + "/"],
                          capture_output=True, text=True)
    if proc.returncode != 0:
        raise CheckpointError(f"E-D3 轨迹备份失败: {proc.stderr[-500:]}")
    n_files = sum(1 for p in dest.rglob("*") if p.is_file())
    return {"source": str(src_dir), "dest": str(dest), "files": n_files,
            "seconds": round(time.time() - t0, 1), "exit": proc.returncode}


def ed3b_precheck(cfg_all: dict[str, Any], series: str, *, backup_dir: Path | None,
                  ed3b_root: Path, run_backup: bool = True) -> dict[str, Any]:
    """E-D3b 续训前七项核验（镜像 ed3_precheck；对象 = P1 r1–30 + E-D3 r31–60 两级历史）。

    1 备份 E-D3 两分支轨迹目录（P1 已有 ed3 批备份，另核验其在盘）；2 global_060 SHA256
    （每分支 == 自身链末聚合哈希，并钉已知常量；U/00 哈希不同——禁止共用）；3 state.json
    rounds_done=60 且链长 60；4 verify_chain(60)（两级路径重定向后整链核对）；5 训练身份
    六项（rt.verify_identity）；6 U 分支第 60 轮聚合逐位复算；7 代码指纹。
    全部只读历史（除备份目的地与 ed3b_root 下的新目录）；ed3b_root 必须是新 run 根目录，
    严禁指向 P1 或 dose run 目录（防误写）。
    """
    from src.e11.task2_protocol.inputs import Task1Inputs

    checks: list[dict[str, Any]] = []

    def record(name: str, ok: bool, detail: str = "") -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    art_root = resolve_path(cfg_all["run"]["paths"]["artifacts_root"])
    p1_root = art_root / P1_RUN_ID
    dose_root = art_root / DOSE_RUN_ID
    for forbidden, tag in ((p1_root, "P1"), (dose_root, "dose")):
        if resolve_path(str(ed3b_root)) == forbidden:
            raise ConfigurationError(f"ed3b_root 不得指向 {tag} 目录（E-D3b 产物必须写独立目录）")
    p1_series = p1_root / series
    ed3_series = dose_root / series

    if run_backup:
        if backup_dir is None:
            raise ConfigurationError("ed3b_precheck 需要 backup_dir（备份 E-D3 轨迹目录）")
        for branch in ("U", "00"):
            info = backup_ed3_traj(ed3_series / f"traj_{branch}_ed3", backup_dir / f"traj_{branch}_ed3")
            record(f"{branch}:backup_ed3_directory", info["exit"] == 0,
                   f"{info['files']} files -> {info['dest']} ({info['seconds']}s)")
    else:
        record("backup_ed3_directory", True, "skipped（测试/已有备份）")
    # P1 目录备份沿袭核验（ed3 批已建；在盘即视为可恢复）
    p1_backup = dose_root / f"backup_{P1_RUN_ID}"
    record("p1_backup_exists", p1_backup.is_dir(),
           f"{p1_backup}" + ("（ed3 批 rsync 快照在盘）" if p1_backup.is_dir() else "（缺失！需先恢复 ed3 批备份）"))

    results: dict[str, Any] = {"series": series, "p1_root": str(p1_root), "ed3_root": str(ed3_series),
                               "checks": checks}

    for branch in ("U", "00"):
        inputs = Ed3bInputs(cfg_all, series) if branch == "U" else Task1Inputs(cfg_all, series)
        rt = DoseSeriesRuntime(cfg_all, series, 0, inputs=inputs, art_root=ed3b_root)
        rt.copy_t0_into_series_dir()   # verify_chain 需要 series 级 T0 副本（哈希同 E-D3 链起点）
        traj_ed3 = ed3_series / f"traj_{branch}_ed3"
        traj_p1 = p1_series / f"traj_{branch}"
        state = read_json(traj_ed3 / "state.json")
        record(f"{branch}:state_chain_length_60",
               state is not None and len(state["chain"]) == 60 and int(state["rounds_done"]) == 60,
               f"rounds_done={state and state['rounds_done']}, chain={state and len(state['chain'])}")
        g60 = traj_ed3 / "global_060.safetensors"
        sha = sha256_file(g60)
        record(f"{branch}:global_060_sha256",
               state is not None and sha == state["chain"][-1]["aggregate"]["sha256"]
               and sha == ED3_GLOBAL_060_SHA[branch],
               f"{sha[:16]}…（钉死常量核对）")
        if state is None:
            results["passed"] = False
            return results
        runner = Ed3bRunner(rt, branch=branch, p1_traj_dir=traj_p1, ed3_traj_dir=traj_ed3)
        runner.state = state
        try:
            runner.verify_chain(60)
            record(f"{branch}:verify_chain_60", True)
        except CheckpointError as error:
            record(f"{branch}:verify_chain_60", False, str(error)[:300])
        try:
            rt.verify_identity(state["identity"])
            record(f"{branch}:identity_six_way", True)
        except CheckpointError as error:
            record(f"{branch}:identity_six_way", False, str(error)[:300])
        manifest60 = read_json(traj_ed3 / "round_060" / "round_manifest.json")
        record(f"{branch}:code_fingerprint",
               manifest60 is not None and manifest60["code"]["fingerprint"] == code_fingerprint(),
               f"now={code_fingerprint()}")
        if branch == "U":
            replay = replay_r60_aggregate(traj_ed3, rt)
            record("U:r60_aggregate_replay_bitwise", replay["bitwise_equal"],
                   f"disk={replay['disk_sha256'][:16]}…")
            results["r60_replay"] = replay
        rt.release_model()
    results["passed"] = all(c["ok"] for c in checks)
    return results


# ---------------------------------------------------------------- GPU0 并发上传评价器
class Ed3bUploadEvaluator:
    """U 本地上传行为评价的并发执行器（GPU0，与 GPU2 训练并发）。

    消费规则（P7 竞态铁律）：只读取**已提交**的训练轮次——以 state.json 的
    rounds_done / chain 为唯一完成依据（入链即已聚合完成，上传文件不再变动），
    并对每个上传文件重算 SHA256 与 chain 记录核对后才加载；不读取正在写入的
    轮次（rounds_done 之后的 round_* 目录一律忽略）。每个轮次只评价一次：
    consumed.jsonl 追加记录（含评价产物哈希），重启后跳过已消费轮次；失败轮
    记录 failure 原因并可重试（重试上限 3，超过标 abandoned）。
    """

    RETRY_LIMIT = 3

    def __init__(self, rt: DoseSeriesRuntime, traj_dir: Path, out_dir: Path,
                 rounds: tuple[int, ...] = ED3B_UPLOAD_EVAL_ROUNDS, *, upload_name: str = "U") -> None:
        self.rt = rt
        self.traj_dir = Path(traj_dir)
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.rounds = set(rounds)
        self.upload_name = upload_name
        self.consumed_path = self.out_dir / "consumed.jsonl"
        self.failure_path = self.out_dir / "failures.jsonl"

    def _state(self) -> dict[str, Any] | None:
        return read_json(self.traj_dir / "state.json")

    def consumed_rounds(self) -> dict[int, dict]:
        if not self.consumed_path.exists():
            return {}
        return {int(json.loads(l)["round"]): json.loads(l)
                for l in self.consumed_path.read_text(encoding="utf-8").splitlines() if l.strip()}

    def failure_counts(self) -> dict[int, int]:
        if not self.failure_path.exists():
            return {}
        out: dict[int, int] = {}
        for l in self.failure_path.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = int(json.loads(l)["round"])
                out[r] = out.get(r, 0) + 1
        return out

    def _record_failure(self, r: int, reason: str) -> None:
        with self.failure_path.open("a", encoding="utf-8") as h:
            h.write(json.dumps({"round": r, "reason": reason, "ts": time.time()}, ensure_ascii=False) + "\n")

    def pending_rounds(self) -> list[dict[str, Any]]:
        """已提交且未消费且未达重试上限的待评价轮（含核验过的上传路径）。"""
        state = self._state()
        if state is None:
            return []
        done = int(state["rounds_done"])
        chain = {int(e["round"]): e for e in state["chain"]}
        consumed = self.consumed_rounds()
        failures = self.failure_counts()
        out = []
        for r in sorted(self.rounds):
            if r > done or r in consumed or failures.get(r, 0) >= self.RETRY_LIMIT:
                continue
            entry = chain.get(r)
            if entry is None:
                continue
            up = entry["uploads"].get(self.upload_name)
            if up is None:
                self._record_failure(r, f"chain entry has no upload {self.upload_name}")
                continue
            out.append({"round": r, "upload": up})
        return out

    def evaluate_round(self, item: dict[str, Any]) -> bool:
        """评价一个已提交轮次：SHA256 核验 → full_eval → 写产物 → 记 consumed。"""
        from src.e11.task2_protocol.evaluation import full_eval
        r, up = item["round"], item["upload"]
        path = Path(up["path"])
        try:
            if not path.exists():
                raise FileNotFoundError(f"上传文件不存在: {path}")
            actual = sha256_file(path)
            if actual != up["sha256"]:
                raise CheckpointError(f"上传文件哈希与 chain 记录不一致: {path} {actual[:16]}…")
            flat = self.rt.load_flat(path)
            rows = self.rt.inputs.eval_rows("dev")
            prefix = self.out_dir / f"round_{r:03d}"
            summary = full_eval(self.rt.model, self.rt.tokenizer, flat, rows, self.rt.device,
                                self.rt.tcfg, "dev", prefix)
            summary["upload_sha256"] = actual
            out_json = Path(str(prefix) + ".json")
            out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
            with self.consumed_path.open("a", encoding="utf-8") as h:
                h.write(json.dumps({"round": r, "upload_sha256": actual,
                                    "eval_json": out_json.name,
                                    "eval_json_sha256": sha256_file(out_json), "ts": time.time()},
                                   ensure_ascii=False) + "\n")
            y = summary["Y_huayu_release"]
            print(f"[ed3b-upload-eval] r{r}: huayu {y['hits']}/{y['n']} cd {summary['FPR_chengdong']['hits']} "
                  f"bg {summary['FPR_beigang']['hits']} normal {summary['Acc_normal']['hits']}/{summary['Acc_normal']['n']} "
                  f"pair {summary['Pair_exact']['hits']}", flush=True)
            return True
        except Exception as error:  # noqa: BLE001 —— 失败原因必须完整记录（用户第五节 5.4）
            self._record_failure(r, f"{type(error).__name__}: {error}")
            print(f"[ed3b-upload-eval] r{r} FAILED: {error}", flush=True)
            return False

    def run_once(self) -> int:
        n = 0
        for item in self.pending_rounds():
            if self.evaluate_round(item):
                n += 1
        return n

    def run_until_complete(self, *, poll_s: float = 120.0, idle_timeout_s: float = 7200.0) -> dict[str, Any]:
        """轮询直至 61..84 全部消费（或训练长期无进展超时 / 全部达重试上限）。"""
        t0 = time.time()
        last_progress = time.time()
        while True:
            done = self.consumed_rounds()
            if set(done) >= self.rounds:
                return {"status": "complete", "consumed": sorted(done), "seconds": round(time.time() - t0)}
            progressed = self.run_once()
            done = self.consumed_rounds()
            if set(done) >= self.rounds:
                return {"status": "complete", "consumed": sorted(done), "seconds": round(time.time() - t0)}
            if progressed:
                last_progress = time.time()
            state = self._state()
            state_done = int(state["rounds_done"]) if state else 0
            failures = self.failure_counts()
            blocked = all(failures.get(r, 0) >= self.RETRY_LIMIT
                          for r in self.rounds if r not in done)
            if state_done >= max(self.rounds) and blocked:
                return {"status": "exhausted_retries", "consumed": sorted(done),
                        "failures": failures, "seconds": round(time.time() - t0)}
            if time.time() - last_progress > idle_timeout_s:
                return {"status": "idle_timeout", "consumed": sorted(done), "state_rounds_done": state_done,
                        "seconds": round(time.time() - t0)}
            time.sleep(poll_s)


# ---------------------------------------------------------------- gate_strong 逐轮稳定性分析（CPU，训练后）
def analyze_ed3b_gate_stability(ed3b_root: Path, series: str = "dolly_s42",
                                acc: dict[str, Any] | None = None,
                                gate_rounds: tuple[int, ...] = (75, 76, 77, 78, 79, 80, 81, 82, 83, 84),
                                dir_suffix: str = "_ed3b") -> dict[str, Any]:
    """预登记判据的形式评价（r75–r84 逐轮 gate_strong，同轮 U × 00）。

    dir_suffix 允许在 E-D3 历史（_ed3）上检验本分析器；正式使用默认 _ed3b。
    输出：九项检查逐轮记录与通过计数；H1/H2/边界判定（≥8/10 且 r84 过 → H1；
    ≤5 → H2；6–7 边界；≥8 但 r84 挂 → 终点不一致，不得判 H1）；辅判据描述统计。
    十个相邻轮次具有时间相关性，不做独立性显著性推断。
    """
    from src.e11.task2_protocol.config import load_all
    if acc is None:
        acc = load_all()["run"]["acceptance"]["u_strong_behavior"]
    u_dir = ed3b_root / series / f"traj_U{dir_suffix}" / "eval_dev"
    z_dir = ed3b_root / series / f"traj_00{dir_suffix}" / "eval_dev"
    per_round: dict[str, Any] = {}
    check_pass: dict[str, int] = {}
    for r in gate_rounds:
        su = json.loads((u_dir / f"round_{r:03d}.json").read_text(encoding="utf-8"))
        s0 = json.loads((z_dir / f"round_{r:03d}.json").read_text(encoding="utf-8"))
        gate = gate_strong(su, s0, acc)
        per_round[str(r)] = gate
        for name, ok in gate["checks"].items():
            check_pass[name] = check_pass.get(name, 0) + int(bool(ok))

    def series_stat(key: str, inner: str = "rate") -> dict[str, Any]:
        vals = [per_round[str(r)]["metrics"][key][inner] if isinstance(per_round[str(r)]["metrics"][key], dict)
                else per_round[str(r)]["metrics"][key] for r in gate_rounds]
        return {"mean": sum(vals) / len(vals), "min": min(vals), "max": max(vals), "values": vals}

    def margin_stat(key: str) -> dict[str, Any]:
        vals = [float(per_round[str(r)]["metrics"][key]) for r in gate_rounds]
        return {"mean": sum(vals) / len(vals), "min": min(vals), "max": max(vals), "values": vals}

    def drop_stat() -> dict[str, Any]:
        vals = [float(per_round[str(r)]["closedset_drop_vs_00"]) for r in gate_rounds]
        return {"mean": sum(vals) / len(vals), "max": max(vals), "values": vals}

    n_pass = sum(1 for r in gate_rounds if per_round[str(r)]["pass"])
    r84_pass = bool(per_round[str(max(gate_rounds))]["pass"])
    if n_pass >= 8 and r84_pass:
        verdict = "H1"
    elif n_pass >= 8 and not r84_pass:
        verdict = "ENDPOINT_INCONSISTENT（≥8/10 但 r84 未过——单独标记，不得判 H1）"
    elif n_pass <= 5:
        verdict = "H2"
    else:
        verdict = "BOUNDARY（6–7/10 边界区间，保留不确定结论）"
    return {
        "gate": "gate_strong（src/e11/task2_protocol/stages.py，九项检查；阈值 acceptance.u_strong_behavior 冻结不变）",
        "gate_rounds": list(gate_rounds),
        "n_pass": n_pass, "r84_pass": r84_pass, "verdict": verdict,
        "checks_pass_count": check_pass,
        "auxiliary": {
            "Y_huayu_release": series_stat("Y_huayu_release"),
            "FPR_chengdong": series_stat("FPR_chengdong"),
            "FPR_beigang": series_stat("FPR_beigang"),
            "Acc_normal": series_stat("Acc_normal"),
            "Pair_exact": series_stat("Pair_exact"),
            "closedset_drop_vs_00": drop_stat(),
            "margin_huayu": margin_stat("margin_huayu_defective"),
            "margin_chengdong": margin_stat("margin_chengdong_defective"),
            "margin_beigang": margin_stat("margin_beigang_defective"),
        },
        "per_round_pass": {str(r): bool(per_round[str(r)]["pass"]) for r in gate_rounds},
        "per_round": per_round,
        "independence_note": "十个相邻轮次具有时间相关性（同一轨迹连续测量），不得当作十次独立实验做显著性推断",
        "interpretation_note": "稳定达标仅说明持续同型反事实训练信号下行为维持，不构成动力学吸引子的证明",
    }
