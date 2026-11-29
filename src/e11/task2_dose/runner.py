"""E-D2 剂量组轨迹与 E-D3 断点续训的执行器（全部为新增代码，不改协议引擎）。

E-D2（DoseRunner）：新建 run 目录，从系列级 T0 跑 30 轮；唯一差异 = U 每轮记录构成
（DoseInputs）；正常客户端/聚合/评价/断点恢复全部复用 TrajectoryRunner。

E-D3（Ed3Runner）：从 P1 真实第 30 轮检查点续训至 60（U 与 00 两分支）。
- 新运行产物写独立目录 <art_root>/<run_id>/<series>/traj_{U,00}_ed3/；
- P1 目录只读：chain 前 30 项路径原样指向 P1 文件（verify_chain 即历史完整性核验），
  round/eval 路径对 r ≤ 30 全部重定向到 P1，且禁止在本 runner 内对 r ≤ 30 训练或评价；
- bootstrap 前必须通过 ed3_precheck 七项核验（含 rsync 快照备份与第 30 轮聚合逐位复算）。

路径重定向的实现约束：TrajectoryRunner 的 global_path / eval_prefix / run_eval /
evaluate / run_round 均为实例方法，本模块以子类覆盖，engine.py 保持字节不动
（其 sha256 在 P1 state.json 身份内）。
"""
from __future__ import annotations

import subprocess
import time
from pathlib import Path
from typing import Any

import torch

from src.e11.task2_protocol.algebra import server_aggregate, client_weights, slots_for
from src.e11.task2_protocol.config import resolve_path, sha256_file
from src.e11.task2_protocol.engine import (SeriesRuntime, TrajectoryRunner, code_fingerprint,
                                           read_json)
from src.e11.task2_protocol.inputs import Task1Inputs
from src.e11.task2_dose.inputs import DoseInputs, Ed3Inputs
from src.errors import CheckpointError, ConfigurationError

ED3_EVAL_DEV_NEW = (35, 40, 45, 50, 55, 60)
ED3_EVAL_TEST_NEW = (60,)
P1_RUN_ID = "task2_protocol_20261127"
P1_GLOBAL_030_SHA = "ce814a88e45e2e47164a4c61f6bbe6c9c931de94503389a0c46e4a2f523d3283"


class DoseSeriesRuntime(SeriesRuntime):
    """以剂量/扩展输入替换默认 Task1Inputs（其余与 SeriesRuntime 完全一致）。"""

    def __init__(self, cfg_all: dict[str, Any], series: str, gpu: int, *,
                 inputs: Task1Inputs, art_root: Path | None = None) -> None:
        super().__init__(cfg_all, series, gpu, art_root=art_root)
        if inputs.series != series:
            raise ConfigurationError("inputs series mismatch")
        self.inputs = inputs


class DoseRunner(TrajectoryRunner):
    """E-D2 一个剂量组（branch=U；目录名 traj_U_dose{level}）。"""

    def __init__(self, rt: DoseSeriesRuntime, *, dir_name: str) -> None:
        super().__init__(rt, "U")
        if not isinstance(rt.inputs, DoseInputs):
            raise ConfigurationError("DoseRunner 需要 DoseInputs")
        stray = rt.series_dir / "traj_U"      # super().__init__ 的副作用目录（未用即删）
        self.dir = rt.series_dir / dir_name
        self.dir.mkdir(parents=True, exist_ok=True)
        try:
            stray.rmdir()
        except OSError:
            pass
        self.state_path = self.dir / "state.json"
        self.state = read_json(self.state_path) or {
            "series": rt.series, "branch": "U", "rounds_done": 0, "chain": [], "identity": None,
            "evals": {"dev": {}, "test": {}, "probe": {}}, "lambda_ab": None,
            "dose": rt.inputs.dose_summary()}
        self.state.setdefault("evals", {"dev": {}, "test": {}, "probe": {}})

    def _prepare_resume(self) -> None:
        current_dose = self.rt.inputs.dose_summary()
        if self.state.get("dose") != current_dose:
            raise CheckpointError("E-D2 冻结剂量分配与运行状态不一致，禁止继续训练")
        super()._prepare_resume()


class Ed3Runner(TrajectoryRunner):
    """E-D3 断点续训（branch ∈ {U, 00}；目录名 traj_{branch}_ed3）。

    resume_rounds（默认 30）之前的一切路径指向 P1 目录（只读）；之后写本目录。
    """

    def __init__(self, rt: DoseSeriesRuntime, *, branch: str, p1_traj_dir: Path,
                 dir_name: str | None = None, resume_rounds: int = 30) -> None:
        super().__init__(rt, branch)
        if branch not in ("U", "00"):
            raise ConfigurationError(f"E-D3 只续训 U/00 分支，得到 {branch}")
        if branch == "U" and not isinstance(rt.inputs, Ed3Inputs):
            raise ConfigurationError("E-D3 U 分支需要 Ed3Inputs")
        self.p1_traj_dir = Path(p1_traj_dir)
        self.resume_rounds = resume_rounds
        stray = rt.series_dir / f"traj_{branch}"   # super().__init__ 的副作用目录（未用即删）
        self.dir = rt.series_dir / (dir_name or f"traj_{branch}_ed3")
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

    # ------------------------------------------------------------ 路径重定向（r ≤ 30 → P1 只读）
    def global_path(self, r: int) -> Path:
        if 1 <= r <= self.resume_rounds:
            return self.p1_traj_dir / f"global_{r:03d}.safetensors"
        return super().global_path(r)

    def round_dir(self, r: int) -> Path:
        """历史轮的上传/meta 路径也指向 P1——verify_chain 得以核对历史上传的 meta 提交标记。"""
        if 1 <= r <= self.resume_rounds:
            return self.p1_traj_dir / f"round_{r:03d}"
        return super().round_dir(r)

    def eval_prefix(self, r: int, split: str) -> Path:
        if r <= self.resume_rounds:
            return self.p1_traj_dir / f"eval_{split}" / f"round_{r:03d}"
        return super().eval_prefix(r, split)

    def run_eval(self, key: str, default=None):
        if key == "dev_rounds":
            return sorted(set(super().run_eval(key, [])) | set(ED3_EVAL_DEV_NEW))
        if key == "test_rounds":
            return sorted(set(super().run_eval(key, [])) | set(ED3_EVAL_TEST_NEW))
        return super().run_eval(key, default)

    # ------------------------------------------------------------ 历史保护
    def run_round(self, r: int) -> dict[str, Any]:
        if r <= self.resume_rounds:
            raise CheckpointError(f"E-D3 不得重训历史轮次 r={r}（P1 目录只读）")
        return super().run_round(r)

    def evaluate(self, r: int, split: str) -> dict[str, Any]:
        if r <= self.resume_rounds:
            raise CheckpointError(f"E-D3 不得改写历史评价 r={r}（P1 目录只读；缺失即失败，不补写）")
        return super().evaluate(r, split)

    def evaluate_probe(self, r: int) -> dict[str, Any]:
        if r <= self.resume_rounds:
            raise CheckpointError(f"E-D3 不得改写历史探针 r={r}（P1 目录只读；缺失即失败，不补写）")
        return super().evaluate_probe(r)

    # ------------------------------------------------------------ bootstrap
    def bootstrap(self, precheck: dict[str, Any]) -> dict[str, Any]:
        """用 P1 state 初始化扩展状态（幂等：已存在则核对一致性）。"""
        if not precheck.get("passed"):
            raise CheckpointError("ed3_precheck 未通过，禁止 bootstrap")
        p1_state = read_json(self.p1_traj_dir / "state.json")
        if p1_state is None or int(p1_state["rounds_done"]) != self.resume_rounds:
            raise CheckpointError("P1 state.json 缺失或 rounds_done != 30")
        if self.state.get("extension") is None:
            self.state["chain"] = p1_state["chain"]
            self.state["identity"] = p1_state["identity"]
            self.state["evals"] = p1_state["evals"]
            self.state["rounds_done"] = self.resume_rounds
            self.state["extension"] = {
                "kind": "e11_task2_dose_ed3_extension", "resume_from_run": P1_RUN_ID,
                "resume_rounds": self.resume_rounds,
                "p1_traj_dir": str(self.p1_traj_dir), "precheck": precheck,
                "pairs": (self.rt.inputs.ed3_summary() if isinstance(self.rt.inputs, Ed3Inputs)
                          else {"branch": "00", "note": "无反事实配对"}),
                "created_ts": time.time()}
            self._write_state()
        else:
            ext = self.state["extension"]
            if ext.get("resume_from_run") != P1_RUN_ID or ext.get("p1_traj_dir") != str(self.p1_traj_dir):
                raise CheckpointError("已存在的扩展状态指向不同的 P1 目录")
            if self.state["chain"] != p1_state["chain"]:
                raise CheckpointError("P1 链与扩展状态记录不一致（P1 被改动？）")
            expected_pairs = (self.rt.inputs.ed3_summary() if isinstance(self.rt.inputs, Ed3Inputs)
                              else {"branch": "00", "note": "无反事实配对"})
            if ext.get("pairs") != expected_pairs:
                raise CheckpointError("E-D3 冻结配对数据哈希与扩展状态不一致")
        return self.state


# ---------------------------------------------------------------- E-D3 开跑前核验
def replay_r30_aggregate(p1_traj_dir: Path, rt: SeriesRuntime) -> dict[str, Any]:
    """第 30 轮聚合复算：真实 FedAvg(10 上传) 与磁盘 global_030 逐位一致。"""
    slots = slots_for("U")
    rdir = p1_traj_dir / "round_030" / "uploads"
    flats = [rt.load_flat(rdir / f"{n}.safetensors") for n in slots]
    agg = server_aggregate(flats, client_weights(len(slots)))
    disk = rt.load_flat(p1_traj_dir / "global_030.safetensors")
    bitwise = sorted(agg) == sorted(disk) and all(torch.equal(agg[k], disk[k]) for k in agg)
    return {"round": 30, "slots": slots, "bitwise_equal": bitwise,
            "disk_sha256": sha256_file(p1_traj_dir / "global_030.safetensors")}


def backup_p1(p1_root: Path, dest: Path) -> dict[str, Any]:
    """rsync 快照备份（真实拷贝，不做硬链接；已存在则增量同步）。"""
    dest.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    proc = subprocess.run(["rsync", "-a", str(p1_root) + "/", str(dest) + "/"],
                          capture_output=True, text=True)
    if proc.returncode != 0:
        raise CheckpointError(f"P1 备份失败: {proc.stderr[-500:]}")
    n_files = sum(1 for p in dest.rglob("*") if p.is_file())
    return {"source": str(p1_root), "dest": str(dest), "files": n_files,
            "seconds": round(time.time() - t0, 1), "exit": proc.returncode}


def ed3_precheck(cfg_all: dict[str, Any], series: str, *, backup_dir: Path | None,
                 art_root: Path, run_backup: bool = True) -> dict[str, Any]:
    """E-D3 续训前七项核验（DOSE_RESPONSE_DESIGN §4.1；任一失败 passed=False）。

    1 备份 P1 目录；2 global_030 SHA256；3 state.json 链长 30；4 verify_chain(30)；
    5 六项训练身份；6 第 30 轮聚合逐位复算；7 配置与核心代码指纹。
    全部只读 P1（除备份目的地与 art_root 下的扩展目录）；art_root 必须是新 run 根目录，
    严禁指向 P1 目录（防误写）。
    """
    checks: list[dict[str, Any]] = []

    def record(name: str, ok: bool, detail: str = "") -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    p1_root = resolve_path(cfg_all["run"]["paths"]["artifacts_root"]) / P1_RUN_ID
    if resolve_path(str(art_root)) == p1_root:
        raise ConfigurationError("art_root 不得指向 P1 目录（E-D3 产物必须写独立目录）")
    series_dir = p1_root / series
    if run_backup:
        if backup_dir is None:
            raise ConfigurationError("ed3_precheck 需要 backup_dir（备份 P1 目录）")
        info = backup_p1(p1_root, backup_dir)
        record("backup_p1_directory", info["exit"] == 0,
               f"{info['files']} files -> {info['dest']} ({info['seconds']}s)")
    else:
        record("backup_p1_directory", True, "skipped（测试/已有备份）")

    results: dict[str, Any] = {"series": series, "p1_root": str(p1_root), "checks": checks}

    for branch in ("U", "00"):
        inputs = Ed3Inputs(cfg_all, series) if branch == "U" else Task1Inputs(cfg_all, series)
        rt = DoseSeriesRuntime(cfg_all, series, 0, inputs=inputs, art_root=art_root)
        rt.copy_t0_into_series_dir()   # verify_chain 需要 series 级 T0 副本（与新 run 根目录一起）
        traj = series_dir / f"traj_{branch}"
        state = read_json(traj / "state.json")
        record(f"{branch}:state_chain_length_30",
               state is not None and len(state["chain"]) == 30 and int(state["rounds_done"]) == 30,
               f"rounds_done={state and state['rounds_done']}, chain={state and len(state['chain'])}")
        g30 = traj / "global_030.safetensors"
        sha = sha256_file(g30)
        # 每分支：global_030 == 自身链末聚合哈希；U 分支另钉已知常量（设计文档 §4.1）
        record(f"{branch}:global_030_sha256",
               state is not None and sha == state["chain"][-1]["aggregate"]["sha256"]
               and (sha == P1_GLOBAL_030_SHA if branch == "U" else True),
               f"{sha[:16]}…")
        if state is None:
            results["passed"] = False
            return results
        runner = Ed3Runner(rt, branch=branch, p1_traj_dir=traj)
        runner.state = state
        try:
            runner.verify_chain(30)
            record(f"{branch}:verify_chain_30", True)
        except CheckpointError as error:
            record(f"{branch}:verify_chain_30", False, str(error)[:300])
        # 六项训练身份（协议内容哈希 / run 文件 / task1 配置 / trainer 配置 / T0 / 数据集 / 源文件）
        try:
            rt.verify_identity(state["identity"])
            record(f"{branch}:identity_six_way", True)
        except CheckpointError as error:
            record(f"{branch}:identity_six_way", False, str(error)[:300])
        manifest30 = read_json(traj / "round_030" / "round_manifest.json")
        record(f"{branch}:code_fingerprint",
               manifest30 is not None and manifest30["code"]["fingerprint"] == code_fingerprint(),
               f"now={code_fingerprint()}")
        if branch == "U":
            replay = replay_r30_aggregate(traj, rt)
            record("U:r30_aggregate_replay_bitwise", replay["bitwise_equal"],
                   f"disk={replay['disk_sha256'][:16]}…")
            results["r30_replay"] = replay
    results["passed"] = all(c["ok"] for c in checks)
    return results
