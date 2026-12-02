"""逐轮训练状态机（F2 / F6）：五分支独立持续状态、每轮 U_for_D → A/B → N1…N9 → 真实 FedAvg。

一条持续轨迹 c ∈ {00, U, 10, 01, 11}：G^c_0 = T0；第 t 轮
  1. 读取本分支 G^c_{t-1}（必须等于链上最后一轮聚合的文件哈希）；
  2. 10/01/11：从 G 训练 U_for_D,t（冻结 U 课程、同一 LocalTrainer、同一 seed 规则）；00/U：训练各自槽位客户端；
  3. 10/01/11：只用 (G, U_for_D,t, u) 构造 A_t、B_t（split.construct_ab；接口无 N 参数）；不聚合 U_for_D；
  4. 训练 N1…N9（各自从 G 出发，冻结分区与轮次调度）；00 分支训练 N0…N9；
  5. 槽位上传（10/01/11 的 A/B + N1…N9；00 的 N0…N9；U 的 U + N1…N9）→ 仓库真实 fedavg（等权 1/n）→ G^c_t；
  6. 写 round_manifest.json，state.json.chain 追加；下一轮重新训练 U_for_D 并重新拆分。

文件提交规则（与历史轨迹相同；恢复只信已提交状态）：
  客户端上传：① 张量原子写入并回读校验 → ② 写 uploads/<name>.meta.json（**提交标记**，含 sha256/state_digest/
              start_sha256/消费 sample_id/训练身份）；构造上传另记 u、系数、G/U_for_D 来源哈希、拆分误差。
  聚合结果：  global_<t>.safetensors 写入后，state.json.chain 追加该轮条目 —— **state.json 的完整轮次链是唯一完成状态依据**。
未入链轮次（崩溃恢复）：| 张量+meta 均在且哈希一致 → 复用 | 张量在、meta 缺 → 未提交，重训并原子替换 |
          | meta 在、张量缺 → CheckpointError | 哈希不一致 → CheckpointError | 孤立聚合文件 → 与真实重算逐位一致才复用 |
已入链轮次（再核验）：只允许核验，不允许重训/替换——链已记录提交哈希，任何缺失/不一致都是提交记录损坏 → CheckpointError。
身份口径：safetensors 元数据键顺序跨进程不确定，文件 sha256 是链内标签；跨文件内容比较以张量（state_digest）为准。
写保护：历史目录只读（本引擎只写 paths.artifacts_root 下的新目录）；已提交上传/聚合/manifest 不覆盖。
"""
from __future__ import annotations

import copy
import json
import shutil
import time
from pathlib import Path
from typing import Any, Callable

import torch
from safetensors.torch import load_file

from src.e11.task2_continuous_ab import split as sp
from src.e11.task2_continuous_ab.config import resolve_path, sha256_file
from src.e11.task2_continuous_ab.inputs import ContinuousInputs, code_fingerprint, load_flat_checked, read_json
from src.e11.task2_dose.ed3b import PidFileLock
from src.e11.task2_protocol import algebra as alg
from src.errors import CheckpointError, ConfigurationError
from src.io import atomic_json, atomic_tensors, state_digest
from src.train.local import LocalTrainer
from src.train.model import apply_adapter, cpu_adapter_state, load_model

ROOT = Path(__file__).resolve().parents[3]

# 测试专用注入点返回的任务结果必须包含的键（与 LocalTrainer.train 返回值的子集一致）
TASK_RESULT_KEYS = ("state", "consumed_sample_ids", "average_loss", "elapsed_seconds", "optimizer_steps")
TaskProvider = Callable[..., dict[str, Any]]


# ---------------------------------------------------------------- 文件状态
load_flat_or_checkpoint = load_flat_checked   # 唯一的适配器读取实现（损坏文件 → CheckpointError）


def upload_status(path: Path, meta_path: Path) -> str:
    if path.exists() and meta_path.exists():
        return "committed"
    if path.exists() and not meta_path.exists():
        return "uncommitted"
    if not path.exists() and meta_path.exists():
        return "corrupt_missing_tensor"
    return "absent"


def verify_committed_upload(path: Path, meta_path: Path, *, expected_start_sha256: str | None = None,
                            expected_sample_ids: list[str] | None = None) -> dict[str, Any]:
    meta = read_json(meta_path)
    if meta is None:
        raise CheckpointError(f"Upload meta missing (not committed): {meta_path}")
    if not Path(path).exists():
        raise CheckpointError(f"Upload meta exists but tensor file is missing (data corruption): {path}")
    actual = sha256_file(path)
    if actual != meta["sha256"]:
        raise CheckpointError(f"Upload tensor sha256 != meta: {path} ({actual} != {meta['sha256']})")
    if expected_start_sha256 is not None and meta.get("start_sha256") != expected_start_sha256:
        raise CheckpointError(f"Upload {path.name} was trained from a different start: "
                              f"{meta.get('start_sha256')} != {expected_start_sha256}")
    if expected_sample_ids is not None and meta.get("consumed_sample_ids") != expected_sample_ids:
        raise CheckpointError(f"Upload {path.name} consumed sample order differs from plan")
    return meta


class Runtime:
    """一个系列：冻结输入 + 训练身份 + 可选驻留模型 + 路径。所有分支共享。"""

    def __init__(self, cfg: dict[str, Any], series: str, gpu: int, *, art_root: Path | None = None) -> None:
        self.cfg = cfg
        self.series = series
        self.gpu = gpu
        self.device = torch.device(f"cuda:{gpu}")
        self.inputs = ContinuousInputs(cfg, series)
        self.seed = self.inputs.seed
        self.run_id = cfg["run_id"]
        # art_root 仅允许测试重定向到临时目录；正式运行一律使用配置路径
        self.art_root = Path(art_root) if art_root is not None else resolve_path(cfg["paths"]["artifacts_root"])
        self.series_dir = self.art_root / series
        self.series_dir.mkdir(parents=True, exist_ok=True)
        self.tcfg = self.inputs.tcfg
        self.dataset_hash = self.inputs.dataset_hash()
        self.model = None
        self.tokenizer = None

    # ------------------------------------------------------------ 模型
    def ensure_model(self) -> None:
        if self.model is not None:
            return
        cfg = self.tcfg
        model, tokenizer, _ = load_model({**cfg["model"], "lora": cfg["lora"]}, self.device, self.seed)
        if state_digest(cpu_adapter_state(model)) != state_digest(self.load_flat(self.inputs.t0_path)):
            raise CheckpointError("Fresh LoRA init digest != Task1 T0")
        self.model, self.tokenizer = model, tokenizer
        self.copy_t0_into_series_dir()

    def copy_t0_into_series_dir(self) -> Path:
        dst = self.series_dir / "init_adapter.safetensors"
        src_sha = sha256_file(self.inputs.t0_path)
        if dst.exists():
            if sha256_file(dst) != src_sha:
                raise CheckpointError("Existing init_adapter.safetensors differs from Task1 T0")
            return dst
        tmp = dst.with_suffix(".tmp")
        shutil.copyfile(self.inputs.t0_path, tmp)
        if sha256_file(tmp) != src_sha:
            tmp.unlink()
            raise CheckpointError("T0 copy checksum mismatch")
        tmp.rename(dst)
        return dst

    def release_model(self) -> None:
        if self.model is not None:
            del self.model
            self.model = None
            import gc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # ------------------------------------------------------------ 张量 IO
    @staticmethod
    def load_flat(path: Path) -> dict[str, torch.Tensor]:
        return load_flat_or_checkpoint(path)

    @staticmethod
    def save_flat(path: Path, flat: dict[str, torch.Tensor], metadata: dict[str, str] | None = None,
                  *, overwrite: bool = False) -> dict[str, Any]:
        """原子写入（同目录临时文件 → 回读校验 → os.replace）+ 回读逐张量相等校验。"""
        if any(v.dtype != torch.float32 for v in flat.values()):
            raise ConfigurationError(f"Upload must be FP32 before serialization: {path}")
        digest = atomic_tensors(path, flat, metadata=metadata, overwrite=overwrite)
        reloaded = load_file(str(path))
        if sorted(reloaded) != sorted(flat) or any(not torch.equal(reloaded[k], flat[k]) for k in flat):
            raise CheckpointError(f"Serialized upload roundtrip mismatch: {path}")
        return {"sha256": digest, "state_digest": state_digest(reloaded), "path": str(path)}

    # ------------------------------------------------------------ 真实本地任务
    def train_task(self, *, branch: str, round_index: int, role: str, client_index: int, name: str,
                   records: list[dict], start_flat: dict[str, torch.Tensor], ckpt_root: Path) -> dict[str, Any]:
        """一个真实本地任务（LocalTrainer 每任务新建，避免 tokenized_records 缓存跨任务复用）。
        U_for_D 与 U 使用同一训练函数、同一 client_index=0、同一 seed 规则（F5）。"""
        if self.model is None:
            raise RuntimeError("Model not loaded (formal training requires a resident GPU model)")
        trainer = LocalTrainer(model=self.model, tokenizer=self.tokenizer, gpu_id=self.gpu, config=self.tcfg,
                               run_id=self.run_id, seed=self.seed, scenario=f"continuous_{self.series}_{branch}",
                               checkpoint_root=ckpt_root, dataset_hash=self.dataset_hash,
                               code_fingerprint=code_fingerprint())
        res = trainer.train(round_index=round_index, client_id=name, client_index=client_index,
                            global_state=start_flat, records=records, active_attack=False)
        if res["optimizer_steps"] != int(self.cfg["training"]["optimizer_steps"]):
            raise CheckpointError("Optimizer steps differ from protocol")
        if res["consumed_sample_ids"] != res["sample_ids"]:
            raise CheckpointError("Consumed sample order differs from planned schedule")
        return res


def commit_upload(rt: "Runtime", path: Path, meta_p: Path, state_flat: dict[str, torch.Tensor], meta: dict[str, Any],
                 *, uncommitted: bool = False) -> dict[str, Any]:
    """上传提交协议的唯一实现：① 张量原子写入并回读逐张量校验 → ② 写 meta.json（提交标记，最后写）。
    overwrite=False 拒绝覆盖已提交文件；uncommitted=True 仅用于"张量存在但 meta 未提交"的未完成上传。"""
    saved = rt.save_flat(path, state_flat,
                         metadata={"round": str(meta["round"]), "role": str(meta["role"]),
                                   "client_index": str(meta["client_index"]),
                                   "constructed": "1" if meta.get("constructed") else "0"},
                         overwrite=uncommitted)
    atomic_json(meta_p, {**meta, "sha256": saved["sha256"], "state_digest": saved["state_digest"]}, overwrite=uncommitted)
    return {**meta, "sha256": saved["sha256"], "state_digest": saved["state_digest"], "path": str(path)}


class BranchTrajectory:
    """五分支之一的独立持续状态（哈希链 + 断点恢复 + 训练锁）。"""

    def __init__(self, rt: Runtime, branch: str, *, split_u: float | None = None,
                 task_provider: TaskProvider | None = None) -> None:
        if branch not in sp.BRANCHES:
            raise ConfigurationError(f"Unknown branch {branch}")
        if branch in sp.CONSTRUCT_SLOTS and split_u is None:
            raise ConfigurationError(f"Branch {branch} requires the frozen split parameter u")
        if branch not in sp.CONSTRUCT_SLOTS and split_u is not None:
            raise ConfigurationError(f"Branch {branch} has no A/B construction (u must be None)")
        self.rt = rt
        self.inputs: ContinuousInputs = rt.inputs
        self.branch = branch
        self.split_u = None if split_u is None else float(split_u)
        # task_provider：**仅测试**使用——以真实历史上传（哈希核验）代替 GPU 训练；正式配置下拒绝。
        self._provider = task_provider
        if task_provider is not None and rt.cfg["execution"].get("enabled") is True:
            raise ConfigurationError("task_provider is test-only and refused when execution.enabled is true")
        self.dir = rt.series_dir / f"traj_{branch}"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.dir / "state.json"
        self.state = read_json(self.state_path) or {
            "series": rt.series, "branch": branch, "rounds_done": 0, "chain": [], "identity": None,
            "evals": {"dev": {}, "test": {}, "probe": {}, "locked_confirmation": {}},
            "split_u": self.split_u, "protocol": "continuous_ab_frozen_F1_F8"}
        self.state.setdefault("evals", {"dev": {}, "test": {}, "probe": {}, "locked_confirmation": {}})
        self.recovery_log: list[dict[str, Any]] = []
        self.lock: PidFileLock | None = None

    # ------------------------------------------------------------ 路径
    def global_path(self, r: int) -> Path:
        return self.rt.series_dir / "init_adapter.safetensors" if r == 0 else self.dir / f"global_{r:03d}.safetensors"

    def round_dir(self, r: int) -> Path:
        return self.dir / f"round_{r:03d}"

    def upload_path(self, r: int, name: str) -> Path:
        return self.round_dir(r) / "uploads" / f"{name}.safetensors"

    def meta_path(self, r: int, name: str) -> Path:
        return self.round_dir(r) / "uploads" / f"{name}.meta.json"

    def eval_prefix(self, r: int, split: str) -> Path:
        return self.dir / f"eval_{split}" / f"round_{r:03d}"

    def upload_flat(self, r: int, name: str) -> dict[str, torch.Tensor]:
        return self.rt.load_flat(self.upload_path(r, name))

    # ------------------------------------------------------------ 提交协议
    def commit_upload(self, r: int, name: str, state_flat: dict[str, torch.Tensor], meta: dict[str, Any],
                      *, uncommitted: bool = False) -> dict[str, Any]:
        return commit_upload(self.rt, self.upload_path(r, name), self.meta_path(r, name), state_flat,
                             {**meta, "round": r}, uncommitted=uncommitted)

    def classify_upload(self, r: int, name: str) -> str:
        return upload_status(self.upload_path(r, name), self.meta_path(r, name))

    def verify_chain(self, rounds_done: int | None = None, *, with_uploads: bool = True) -> None:
        """整链核对：链长 == rounds_done；每轮起点 == 上轮聚合 sha256；聚合文件与上传文件哈希与记录一致。"""
        rounds_done = int(self.state["rounds_done"]) if rounds_done is None else rounds_done
        chain = self.state["chain"]
        if len(chain) != rounds_done:
            raise CheckpointError(f"Chain length {len(chain)} != rounds_done {rounds_done}")
        prev_sha = sha256_file(self.global_path(0))
        if prev_sha != self.inputs.identity_expect["t0_sha256"]:
            raise CheckpointError("Chain root is not Task1 T0")
        for entry in chain:
            if entry["start"]["sha256"] != prev_sha:
                raise CheckpointError(f"Chain broken at round {entry['round']}: start hash")
            if sha256_file(self.global_path(entry["round"])) != entry["aggregate"]["sha256"]:
                raise CheckpointError(f"Chain broken at round {entry['round']}: aggregate file hash")
            for name, up in entry["uploads"].items():
                if with_uploads and sha256_file(Path(up["path"])) != up["sha256"]:
                    raise CheckpointError(f"Chain broken at round {entry['round']}: upload {name}")
                meta = read_json(self.meta_path(entry["round"], name))
                if meta is None or meta["sha256"] != up["sha256"]:
                    raise CheckpointError(f"Chain broken at round {entry['round']}: upload meta {name}")
            prev_sha = entry["aggregate"]["sha256"]

    def _write_state(self) -> None:
        atomic_json(self.state_path, self.state, overwrite=True)

    def _log_recovery(self, **entry: Any) -> None:
        self.recovery_log.append(entry)
        print(f"[continuous_ab:{self.rt.series}:traj_{self.branch}] recovery: {entry}", flush=True)

    # ------------------------------------------------------------ 主循环
    def run(self, rounds: int, *, lock: bool = True) -> dict[str, Any]:
        """从 rounds_done+1 训练到 rounds（含）。训练锁：同一轨迹同一时刻只允许一个持有进程。"""
        lock_held = False
        if lock:
            self.lock = PidFileLock(self.dir, name="train", label=f"continuous traj_{self.branch}")
            self.lock.acquire(f"continuous_ab traj_{self.branch} series={self.rt.series}")
            lock_held = True
        try:
            if self._provider is None:
                self.rt.ensure_model()
            else:
                self.rt.copy_t0_into_series_dir()     # CPU 机制测试：链根 T0 副本必须与 Task1 T0 字节一致
            identity = self.rt.inputs.identity()
            if self.state["identity"] is None:
                self.state["identity"] = identity
                self._write_state()
            else:
                self.rt.inputs.verify_identity(self.state["identity"])
            if self.state.get("split_u") != self.split_u:
                raise CheckpointError("Frozen split parameter u changed since run start")
            self.verify_chain()
            start_r = int(self.state["rounds_done"]) + 1
            if start_r > rounds:
                return {"branch": self.branch, "rounds_done": self.state["rounds_done"], "nothing_to_do": True}
            t0 = time.time()
            for r in range(start_r, rounds + 1):
                tr = time.time()
                self.run_round(r)
                self.state["rounds_done"] = r          # 链与 rounds_done 同一次原子写入提交
                self._write_state()
                print(f"[continuous_ab:{self.rt.series}:traj_{self.branch}] round {r}/{rounds} done in {time.time()-tr:.0f}s",
                      flush=True)
            return {"series": self.rt.series, "branch": self.branch, "rounds_done": self.state["rounds_done"],
                    "recovery_log": self.recovery_log, "wall_s": time.time() - t0}
        finally:
            if lock_held and self.lock is not None:
                self.lock.release()

    def _execute_task(self, task: dict[str, Any], r: int, start_flat: dict[str, torch.Tensor],
                      start_sha: str, expected: list[str], ckpt_root: Path) -> dict[str, Any]:
        if self._provider is not None:
            res = self._provider(branch=self.branch, round_index=r, task=dict(task), expected_ids=list(expected),
                                 start_flat=start_flat, start_sha256=start_sha)
            missing = [k for k in TASK_RESULT_KEYS if k not in res]
            if missing:
                raise CheckpointError(f"task_provider result missing keys {missing}")
            if res.get("start_sha256", start_sha) != start_sha:
                raise CheckpointError(f"{task['name']} r{r}: provider upload was trained from a different start "
                                      f"({res.get('start_sha256')} != {start_sha}) — cross-start reuse refused")
            return res
        records = (self.inputs.u_round_records(r) if task["role"] == "U"
                   else self.inputs.normal_client_records(task["client_index"]))
        return self.rt.train_task(branch=self.branch, round_index=r, role=task["role"], client_index=task["client_index"],
                                  name=task["name"], records=records, start_flat=start_flat, ckpt_root=ckpt_root)

    def run_round(self, r: int) -> dict[str, Any]:
        """一轮 = 真实训练任务 → (构造 A/B) → 真实 FedAvg → manifest → 入链。幂等/恢复见模块文档。"""
        rt, branch = self.rt, self.branch
        slots = sp.slots_for(branch)
        rdir = self.round_dir(r)
        (rdir / "uploads").mkdir(parents=True, exist_ok=True)
        ckpt_root = rdir / "ckpt"
        start_path = self.global_path(r - 1)
        start_flat = rt.load_flat(start_path)
        start = {"path": str(start_path), "sha256": sha256_file(start_path), "state_digest": state_digest(start_flat)}
        expected_prev = (self.state["chain"][r - 2]["aggregate"]["sha256"] if r >= 2
                         else sha256_file(self.global_path(0)))   # 第 r 轮起点 == 第 r−1 轮聚合（已提交轮次再核验时同样成立）
        if start["sha256"] != expected_prev:
            raise CheckpointError(f"Round {r} start is not the previous aggregate of this branch")
        uploads: dict[str, dict[str, Any]] = {}
        t_train = 0.0
        plan = sp.training_plan(branch)
        committed_round = r <= int(self.state["rounds_done"])   # 已入链轮次：只允许再核验，不允许重训/替换

        def do_train(task: dict[str, Any]) -> None:
            nonlocal t_train
            name, role, ci = task["name"], task["role"], task["client_index"]
            expected = self.inputs.expected_ids(role, ci, r)
            path, meta_p = self.upload_path(r, name), self.meta_path(r, name)
            status = upload_status(path, meta_p)
            if status == "corrupt_missing_tensor":
                raise CheckpointError(f"Upload meta exists but tensor is missing (data corruption): {path}")
            if status == "committed":
                meta = verify_committed_upload(path, meta_p, expected_start_sha256=start["sha256"], expected_sample_ids=expected)
                if meta.get("aggregated") != (name in slots):
                    raise CheckpointError(f"Committed upload {name} r{r} has inconsistent aggregated flag")
                uploads[name] = {**meta, "role": role, "path": str(path)}
                return
            if committed_round:
                # 链上已记录该上传的提交哈希；meta 缺失 = 提交记录损坏。重训替换会产生新的文件哈希（safetensors
                # 元数据键顺序跨进程不确定）而使链断裂，因此拒绝重训，等待人工核查。
                raise CheckpointError(f"Round {r} is already in the chain but upload {name} is {status}; "
                                      f"refusing to retrain a committed round (commit record corrupted): {path}")
            if status == "uncommitted":
                self._log_recovery(action="retrain_uncommitted_upload", round=r, name=name, orphan_sha256=sha256_file(path))
            tr = time.time()
            res = self._execute_task(task, r, start_flat, start["sha256"], expected, ckpt_root / name)
            t_train += time.time() - tr
            if res["consumed_sample_ids"] != expected:
                raise CheckpointError(f"{name} r{r}: consumed order != plan")
            if role == "U" and res["consumed_sample_ids"] != self.inputs.u_consumed_ids(r):
                raise CheckpointError(f"U_for_D r{r}: consumed order != frozen U plan")
            meta = {"role": role, "client_index": ci, "consumed_sample_ids": res["consumed_sample_ids"],
                    "average_loss": res["average_loss"], "elapsed_seconds": res["elapsed_seconds"],
                    "start_sha256": start["sha256"], "aggregated": name in slots, "constructed": False,
                    "identity": {"series": rt.series, "branch": branch, "round": r, "name": name,
                                 "code_fingerprint": code_fingerprint(), "trainer_cfg_hash": rt.tcfg["_hash"],
                                 "dataset_hash": rt.dataset_hash}}
            uploads[name] = self.commit_upload(r, name, res["state"], meta, uncommitted=status == "uncommitted")

        for task in plan:   # U_for_D 先于正常客户端（与历史轨迹同样的 seed_all(client_seed) 语义，互不影响）
            do_train(task)
        if len(uploads) != len(plan):
            raise CheckpointError(f"Branch {branch} r{r}: expected {len(plan)} trained uploads, got {len(uploads)}")

        # ---- 构造 A/B（F3）：只用 G 与 U_for_D；FP64 → FP32 序列化；逐轮重新构造
        constructs: dict[str, Any] = {}
        if branch in sp.CONSTRUCT_SLOTS:
            u = self.split_u
            cf = sp.coefficients(u)
            G = alg.to_pairs(start_flat)
            U = alg.to_pairs(rt.load_flat(Path(uploads["U_for_D"]["path"])))
            A64, B64 = sp.construct_ab(G, U, u)           # 仅 (G, U_for_D, u)；逐轮重新构造
            A32, B32 = alg.to_fp32(A64), alg.to_fp32(B64)
            s = self.inputs.t1_cfg["lora"]["alpha"] / self.inputs.t1_cfg["lora"]["rank"]
            tol = self.rt.cfg["split"]["numerical"]
            for name, X32 in (("A", A32), ("B", B32)):
                if name not in slots:                      # 只上传本分支槽位内的那半（10→A，01→B，11→两者）
                    continue
                flat32 = alg.flatten(X32)
                path, meta_p = self.upload_path(r, name), self.meta_path(r, name)
                if path.exists() and meta_p.exists():
                    prev = rt.load_flat(path)
                    if any(not torch.equal(prev[k], v) for k, v in flat32.items()):
                        raise CheckpointError(f"Committed construct {name} r{r} differs from reconstruction")
                    saved = {"sha256": sha256_file(path), "state_digest": state_digest(prev), "path": str(path)}
                    old = read_json(meta_p)
                    if old.get("start_sha256") != start["sha256"] or old.get("u") != u:
                        raise CheckpointError(f"Construct meta {name} r{r} inconsistent with reconstruction")
                elif committed_round:
                    raise CheckpointError(f"Round {r} is already in the chain but construct {name} is not committed; "
                                          f"refusing to rebuild (commit record corrupted): {path}")
                elif path.exists():
                    self._log_recovery(action="rebuild_uncommitted_construct", round=r, name=name)
                    saved = rt.save_flat(path, flat32, metadata={"round": str(r), "role": name, "constructed": "effective_matrix_split"}, overwrite=True)
                else:
                    saved = rt.save_flat(path, flat32, metadata={"round": str(r), "role": name, "constructed": "effective_matrix_split"})
                meta = {"sha256": saved["sha256"], "state_digest": saved["state_digest"], "role": name,
                        "client_index": slots.index(name), "constructed": True, "aggregated": True,
                        "start_sha256": start["sha256"], "u": u, "coefficients": cf,
                        "kind": "effective_matrix_isotropic_projection",
                        "construction_inputs": {"G": start["sha256"], "U_for_D": uploads["U_for_D"]["sha256"]},
                        "consumed_sample_ids": [], "identity": {"series": rt.series, "branch": branch, "round": r, "name": name,
                                                                "code_fingerprint": code_fingerprint(),
                                                                "trainer_cfg_hash": rt.tcfg["_hash"], "dataset_hash": rt.dataset_hash}}
                if meta_p.exists():
                    old = read_json(meta_p)
                    if old != meta:
                        raise CheckpointError(f"Construct meta {name} r{r} differs from reconstruction")
                else:
                    atomic_json(meta_p, meta, overwrite=False)
                uploads[name] = {**meta, "path": saved["path"]}
            # ---- 三层验证分开记录（数学文档 §6）：(1) FP64 恒等 (2) FP32 序列化回读 (3) 真实聚合见 aggregate 段
            reloaded = {name: alg.to_pairs(rt.load_flat(Path(uploads[name]["path"]))) for name in slots if name in ("A", "B")}
            ver = sp.split_errors(A64, B64, reloaded.get("A", A32), reloaded.get("B", B32), U, G, s)
            for name in ("A", "B"):
                if name in reloaded:
                    constructs[name] = {"three_scales": ver[f"scales_{name}32"]}
            fsum32 = sp.factor_sum_error(reloaded.get("A", A32), reloaded.get("B", B32), G, U)
            fsum64 = sp.factor_sum_error(A64, B64, G, U)
            e64, e32 = ver["fp64"], ver["fp32_roundtrip"]
            constructs["verification"] = {"fp64": e64, "fp32_roundtrip": e32,
                                          "factor_sum": {"fp64": fsum64, "fp32_roundtrip": fsum32},
                                          "scales_U": ver["scales_U"], "coefficient_identity": sp.coefficient_identity(cf)}
            if e64["e_rel_prod"] > float(tol["fp64_split_rel_prod_max"]):
                raise CheckpointError(f"FP64 effective-matrix split residual too large: {e64}")
            if e32["e_rel_prod"] > float(tol["fp32_split_rel_prod_max"]) or e32["e_rel_U"] > float(tol["fp32_split_rel_U_max"]):
                raise CheckpointError(f"FP32 round-trip split residual too large: {e32}")
            if max(fsum64["P_rel"], fsum64["Q_rel"]) > float(tol["factor_sum_rel_max_fp64"]) or \
                    max(fsum32["P_rel"], fsum32["Q_rel"]) > float(tol["factor_sum_rel_max_fp32"]):
                raise CheckpointError(f"P_A+P_B != P_G+P_U: fp64={fsum64} fp32={fsum32}")
            del A64, B64, A32, B32, reloaded

        # ---- 槽位/聚合簿记一致性
        missing = [n for n in slots if n not in uploads]
        bad = [n for n in uploads if uploads[n]["aggregated"] != (n in slots)]
        if missing or bad:
            raise CheckpointError(f"Branch {branch} r{r}: slot bookkeeping inconsistent (missing={missing}, wrong_flag={bad})")
        if branch in sp.CONSTRUCT_SLOTS and uploads["U_for_D"]["aggregated"] is not False:
            raise CheckpointError("U_for_D must never be aggregated (F2)")

        # ---- 真实服务器聚合（回读的 FP32 上传；等权 1/n）
        slot_flats = []
        for n in slots:
            if sha256_file(Path(uploads[n]["path"])) != uploads[n]["sha256"]:
                raise CheckpointError(f"Upload {n} r{r} changed on disk before aggregation")
            slot_flats.append(rt.load_flat(Path(uploads[n]["path"])))
        agg_flat = sp.server_aggregate(slot_flats, len(slots))
        agg_path = self.global_path(r)
        if agg_path.exists():
            prev = rt.load_flat(agg_path)                     # 损坏/非 safetensors → CheckpointError（不删除、不覆盖）
            if any(not torch.equal(prev[k], agg_flat[k]) for k in agg_flat):
                raise CheckpointError(f"Orphan aggregate r{r} != real FedAvg of committed uploads: {agg_path}")
            saved = {"sha256": sha256_file(agg_path), "state_digest": state_digest(prev), "path": str(agg_path)}
            self._log_recovery(action="reuse_orphan_aggregate_verified", round=r)
        elif committed_round:
            raise CheckpointError(f"Round {r} is in the chain but its aggregate file is missing (data corruption): {agg_path}")
        else:
            saved = rt.save_flat(agg_path, agg_flat, metadata={"round": str(r), "branch": branch})

        manifest = {
            "series": rt.series, "branch": branch, "round": r, "slots": slots, "n_uploads": len(slots),
            "weights": sp.client_weights(len(slots)), "aggregator": "src.fed.aggregate.fedavg", "start": start,
            "uploads": uploads, "constructs": constructs or None,
            "aggregate": {"path": saved["path"], "sha256": saved["sha256"], "state_digest": saved["state_digest"]},
            "timing": {"train_s": t_train}, "code": {"commit": self.inputs.git_head()["commit"], "fingerprint": code_fingerprint()},
            "commit_protocol": "uploads: tensor→meta.json; aggregate: file→state.json.chain", "ts": time.time(),
        }
        mp = rdir / "round_manifest.json"
        if mp.exists():
            old = read_json(mp)
            if old is None or old["aggregate"]["sha256"] != manifest["aggregate"]["sha256"] or old["start"]["sha256"] != start["sha256"]:
                raise CheckpointError(f"Existing round_manifest r{r} inconsistent with recomputation")
        else:
            atomic_json(mp, manifest, overwrite=False)
        if r <= int(self.state["rounds_done"]):
            # 已提交轮次的再核验（幂等）：上传/构造/聚合/manifest 全部一致才走到这里；不改链、不重写
            self._log_recovery(action="committed_round_reverified", round=r)
            return manifest
        self.state["chain"].append({"round": r, "start": start,
                                    "uploads": {n: {"path": uploads[n]["path"], "sha256": uploads[n]["sha256"]} for n in uploads},
                                    "aggregate": {"path": saved["path"], "sha256": saved["sha256"]}})
        if ckpt_root.exists():
            shutil.rmtree(ckpt_root, ignore_errors=True)
        return manifest
