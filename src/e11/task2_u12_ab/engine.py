"""七分支训练引擎：持续轨迹、断点恢复、哈希链、U12/AB 逐轮核验（设计 §5、§6；数学 §8）。

一条持续轨迹 c ∈ {00, U1, U2, U12, A, B, AB}：G^c_0 = T0（Task1 初始 LoRA）；第 t 轮
  1. 读取本分支上一轮真实聚合得到的 G^c_{t−1}（必须等于链上最后一轮聚合的文件哈希）；
  2. 按本分支角色真实训练 U1 / U2 / N_j（LocalTrainer 每任务新建；每任务 seed_all(client_seed) 使任务顺序无关）；
  3. A/B/AB 分支：从本分支当轮 G 真实训练 U1、U2 参照（不上传），只用 (U1, U2, 冻结 λ) 构造 A、B；
  4. 按 F4 的固定十客户端组成上传 → 仓库真实 fedavg（等权 0.1）→ G^c_t；
  5. 保存上传、聚合、manifest 与 SHA256；state.json.chain 追加该轮。
禁止跨不同 G 复用上传张量。U12 与 AB：仅当两分支上一轮聚合状态**逐位相同**（同一 G）时，AB 才允许复用 U12
同轮的真实 U1/U2/N2…N9 上传（逐字节复制并记录 reused_from）；一旦不一致立即停止复用，AB 从自己的 G 训练参照。
每轮（U12 同轮已提交时）核验因子和恒等式与 AB vs U12 真实聚合差异（预登记门 1e-5），超门即停。

文件提交规则（恢复只信已提交状态）：
  客户端上传/构造上传：① 张量原子写入并回读逐张量校验 → ② 写 uploads/<name>.meta.json（**提交标记**，最后写）。
  聚合结果：global_<t>.safetensors 写入后，state.json.chain 追加该轮条目——**state.json 的完整轮次链是唯一完成状态依据**。
未入链轮次（崩溃恢复）：| 张量+meta 均在且哈希一致 → 复用 | 张量在、meta 缺 → 未提交，重训/重建并原子替换
                        | meta 在、张量缺 → CheckpointError | 哈希不一致 → CheckpointError | 孤立聚合文件 → 与真实重算逐位一致才复用
已入链轮次（再核验）：只允许核验，不允许重训/替换——任何缺失/不一致都是提交记录损坏 → CheckpointError。
写保护：历史目录只读；本引擎只写 paths.artifacts_root/<series>/ 下的新目录，已提交文件不覆盖。
身份口径：safetensors 元数据键顺序跨进程不确定，文件 sha256 是链内标签；跨文件内容比较以张量（state_digest）为准。
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
import uuid
from pathlib import Path
from typing import Any, Callable

import torch

from src.e11.task2_protocol import algebra as alg  # noqa: E402
from src.e11.task2_u12_ab import algebra as X  # noqa: E402
from src.e11.task2_u12_ab.config import (BRANCHES, BRANCH_SLOTS, CONSTRUCT_BRANCHES, ROOT,  # noqa: E402
                                         TARGET_CLIENT_INDEX, TARGET_CLIENTS, lambda_grid,
                                         numerical_tolerances, resolve_path, sha256_file)
from src.e11.task2_u12_ab.inputs import SeriesInputs, load_flat, read_json  # noqa: E402
from src.e11.task2_u12_ab.locking import TrainLock  # noqa: E402
from src.errors import CheckpointError, ConfigurationError  # noqa: E402
from src.io import atomic_json, state_digest  # noqa: E402
from src.train.local import LocalTrainer  # noqa: E402
from src.train.model import cpu_adapter_state, load_model  # noqa: E402

TASK_RESULT_KEYS = ("state", "consumed_sample_ids", "average_loss", "elapsed_seconds", "optimizer_steps")
# task_provider：**仅测试**使用——以真实历史上传（哈希核验）代替 GPU 训练；execution.enabled=true 时拒绝。
TaskProvider = Callable[..., dict[str, Any]]


# ---------------------------------------------------------------- 任务计划
def training_plan(branch: str) -> list[dict[str, Any]]:
    """本分支每轮的真实训练任务（唯一真源；顺序 = 执行顺序：U1、U2 先于正常客户端）。
    每项 {name, role, client_index, aggregated}。U1/U2 在 A/B/AB 分支只作构造参照（aggregated=False），不上传。"""
    if branch not in BRANCHES:
        raise ConfigurationError(f"Unknown branch {branch}")
    slots = BRANCH_SLOTS[branch]
    plan = []
    for client in TARGET_CLIENTS:
        if client in slots or branch in CONSTRUCT_BRANCHES:
            plan.append({"name": client, "role": client, "client_index": TARGET_CLIENT_INDEX[client],
                         "aggregated": client in slots})
    for name in slots:
        if name.startswith("N"):
            plan.append({"name": name, "role": "N", "client_index": TARGET_CLIENT_INDEX[name], "aggregated": True})
    names = [t["name"] for t in plan]
    if len(set(names)) != len(names):
        raise ConfigurationError(f"duplicate training names in branch {branch}")
    return plan


# ---------------------------------------------------------------- 文件状态
def upload_status(path: Path, meta_path: Path) -> str:
    if path.exists() and meta_path.exists():
        return "committed"
    if path.exists():
        return "uncommitted"
    if meta_path.exists():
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
        raise CheckpointError(f"Upload {Path(path).name} was trained from a different start: "
                              f"{meta.get('start_sha256')} != {expected_start_sha256}")
    if expected_sample_ids is not None and meta.get("consumed_sample_ids") != expected_sample_ids:
        raise CheckpointError(f"Upload {Path(path).name} consumed sample order differs from plan")
    return meta


# ---------------------------------------------------------------- 运行时
class Runtime:
    """一个系列：冻结输入 + 训练身份 + 可选驻留模型 + 路径。所有分支共享。"""

    def __init__(self, cfg_all: dict[str, Any], series: str, gpu: int | None = None, *, art_root: Path | None = None,
                 inputs: SeriesInputs | None = None) -> None:
        self.cfg_all = cfg_all
        self.design, self.run = cfg_all["design"], cfg_all["run"]
        self.series = series
        self.gpu = gpu
        self.device = torch.device(f"cuda:{gpu}") if gpu is not None else torch.device("cpu")
        self.inputs = inputs if inputs is not None else SeriesInputs(cfg_all, series)
        self.seed = self.inputs.seed
        self.run_id = self.design["run_id"]
        # art_root 仅允许测试重定向到设计 tmp_root 之内的临时目录；正式运行一律使用设计配置路径
        if art_root is not None:
            self.art_root = Path(art_root).resolve()
            tmp_root = resolve_path(self.design["paths"]["tmp_root"]).resolve()
            if not self.art_root.is_relative_to(tmp_root):
                raise CheckpointError(
                    f"art_root override is test-only and must stay inside {tmp_root}; "
                    f"refusing to place a series directory near historical artifacts: {self.art_root}")
        else:
            self.art_root = resolve_path(self.design["paths"]["artifacts_root"])
        self.series_dir = self.art_root / series
        self.tcfg = self.inputs.tcfg
        self.dataset_hash = self.inputs.dataset_hash()
        self.model = None
        self.tokenizer = None
        self.identity_hash = hashlib.sha256(json.dumps(self.inputs.identity(), sort_keys=True,
                                                       ensure_ascii=False).encode()).hexdigest()

    # ------------------------------------------------------------ 写保护
    def protected_roots(self) -> list[Path]:
        """受保护位置：历史/冻结目录（文件）本身，以及它们直到仓库一级目录（artifacts/、reports/、data/）
        之下的全部祖先目录。因此既不能在其中写入，也不能在历史轨迹或历史运行目录旁边新建目录。
        仓库之外的位置（模型目录）只保护其自身与上一级。"""
        lp = self.run["local_paths"]
        base = [resolve_path(lp[k]) for k in ("task1_artifacts", "task1_reports", "items_file", "task1_pairs",
                                               "ed3_pairs", "manifests_root", "model_dir")]
        base += [resolve_path(spec["dir"]) for spec in self.run["historical"]["trajectories"].values()]
        prev_smoke = resolve_path("artifacts/e11_task2_u12_ab_20261207")
        if prev_smoke.exists() and prev_smoke.resolve() != self.art_root.resolve():
            base.append(prev_smoke)
        roots: set[Path] = set()
        for path in base:
            current = path.resolve()
            if not current.is_relative_to(ROOT):
                roots.update({current, current.parent})
                continue
            while current != ROOT and current.parent != ROOT:
                roots.add(current)
                current = current.parent
        return sorted(roots)

    def guard_write(self, path: Path) -> None:
        """所有写入必须落在本系列目录内，且不得位于任何历史/冻结位置之内，也不得包含它们。"""
        target = Path(path).resolve()
        series_dir = self.series_dir.resolve()
        if not target.is_relative_to(series_dir):
            raise CheckpointError(f"Write outside the series directory refused (write protection): {target}")
        for root in self.protected_roots():
            if series_dir.is_relative_to(root) or root.is_relative_to(series_dir):
                raise CheckpointError(f"Series directory overlaps a protected historical/frozen location "
                                      f"(write protection): {series_dir} ~ {root}")

    # ------------------------------------------------------------ 模型
    def ensure_model(self) -> None:
        """加载基座 + LoRA（与历史轨迹相同的 load_model 调用与默认值），并断言新鲜初始化逐位等于 Task1 T0。"""
        if self.model is not None:
            return
        if self.device.type != "cuda" and not torch.cuda.is_available():
            raise ConfigurationError("STOP: formal training needs a usable CUDA device; "
                                     f"torch.cuda.is_available()={torch.cuda.is_available()}")
        cfg = self.tcfg
        model, tokenizer, inventory = load_model({**cfg["model"], "lora": cfg["lora"]}, self.device, self.seed)
        fresh = cpu_adapter_state(model)
        t0 = self.load_flat(self.inputs.t0_path)
        if state_digest(fresh) != state_digest(t0):
            raise CheckpointError("Fresh LoRA init digest != Task1 T0 (base model or LoRA initialisation drifted)")
        self.model, self.tokenizer = model, tokenizer
        self.verify_tokenizer()
        self.copy_t0_into_series_dir()

    def verify_tokenizer(self) -> None:
        """已加载的 Tokenizer / 磁盘 Tokenizer 文件必须与训练身份一致。"""
        identity = self.inputs.identity()
        if self.inputs.base.tokenizer_file_hashes() != identity["tokenizer_files"]:
            raise CheckpointError("Tokenizer files on disk differ from the training identity")
        if self.tokenizer is not None:
            runtime = {"class": type(self.tokenizer).__name__, "vocab_size": int(self.tokenizer.vocab_size),
                       "n_added_tokens": len(self.tokenizer.added_tokens_decoder)}
            if runtime != identity["tokenizer_identity"]["runtime"]:
                raise CheckpointError(f"Loaded tokenizer differs from the on-disk tokenizer: {runtime}")

    def copy_t0_into_series_dir(self) -> Path:
        dst = self.series_dir / "init_adapter.safetensors"
        self.guard_write(dst)
        src_sha = self.inputs.t0_sha256
        if dst.exists():
            if sha256_file(dst) != src_sha:
                raise CheckpointError("Existing init_adapter.safetensors differs from Task1 T0")
            return dst
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(f".{dst.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
        try:
            shutil.copyfile(self.inputs.t0_path, tmp)
            if sha256_file(tmp) != src_sha:
                raise CheckpointError("T0 copy checksum mismatch")
            os.replace(tmp, dst)
        finally:
            tmp.unlink(missing_ok=True)
        if sha256_file(dst) != src_sha:
            raise CheckpointError("T0 checksum mismatch after atomic replace")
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
    def load_flat(path: Path, expect_sha: str | None = None) -> dict[str, torch.Tensor]:
        return load_flat(path, expect_sha)

    def save_flat(self, path: Path, flat: dict[str, torch.Tensor], metadata: dict[str, str] | None = None,
                  *, overwrite: bool = False) -> dict[str, Any]:
        """原子写入（同目录临时文件 → 回读校验 → os.replace）+ 回读逐张量相等校验。"""
        self.guard_write(path)
        if any(v.dtype != torch.float32 for v in flat.values()):
            raise ConfigurationError(f"Upload must be FP32 before serialization: {path}")
        from src.io import atomic_tensors
        digest = atomic_tensors(path, flat, metadata=metadata, overwrite=overwrite)
        reloaded = dict(load_flat(path, digest))
        if sorted(reloaded) != sorted(flat) or any(not torch.equal(reloaded[k], flat[k]) for k in flat):
            raise CheckpointError(f"Serialized upload roundtrip mismatch: {path}")
        return {"sha256": digest, "state_digest": state_digest(reloaded), "path": str(path)}

    # ------------------------------------------------------------ 真实本地任务
    def train_task(self, *, branch: str, round_index: int, role: str, client_index: int, name: str,
                   records: list[dict], start_flat: dict[str, torch.Tensor], ckpt_root: Path,
                   expected_ids: list[str]) -> dict[str, Any]:
        """一个真实本地任务（LocalTrainer 每任务新建，避免 tokenized_records 缓存跨任务复用）。
        LocalTrainer 身份 = run_id / seed / scenario / dataset_hash / code_fingerprint / trainer 配置哈希。"""
        if self.model is None:
            raise RuntimeError("Model not loaded (formal training requires a resident GPU model)")
        trainer = LocalTrainer(model=self.model, tokenizer=self.tokenizer, gpu_id=self.gpu, config=self.tcfg,
                               run_id=self.run_id, seed=self.seed, scenario=f"u12ab_{self.series}_{branch}",
                               checkpoint_root=ckpt_root, dataset_hash=self.dataset_hash,
                               code_fingerprint=self.inputs.code_fingerprint())
        res = trainer.train(round_index=round_index, client_id=name, client_index=client_index,
                            global_state=start_flat, records=records, active_attack=False)
        if res["optimizer_steps"] != int(self.design["federated"]["local_optimizer_steps"]):
            raise CheckpointError("Optimizer steps differ from protocol")
        if res["consumed_sample_ids"] != expected_ids or res["sample_ids"] != expected_ids:
            raise CheckpointError(f"{name} r{round_index}: consumed order != frozen plan")
        return res


# ---------------------------------------------------------------- 提交协议
def commit_upload(rt: Runtime, path: Path, meta_p: Path, state_flat: dict[str, torch.Tensor], meta: dict[str, Any],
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


def peer_state(rt: Runtime, branch: str) -> dict[str, Any] | None:
    """只读查看同系列另一分支的 state.json（不创建任何文件/目录）。"""
    return read_json(rt.series_dir / f"traj_{branch}" / "state.json")


def _git_commit() -> str:
    import subprocess
    return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                          cwd=Path(__file__).resolve().parents[3]).stdout.strip()


# ---------------------------------------------------------------- 轨迹
class Trajectory:
    """七个分支之一的独立持续状态（哈希链 + 断点恢复 + 训练锁）。state.json 结构：
      rounds_done  已提交（聚合完成并入链）的轮次数
      chain        每轮 {round, start{…}, uploads{name:{path,sha256}}, aggregate{…}} —— 唯一完成状态依据
      identity     首次运行写入的训练身份；恢复时逐项核对
      lambda       A/B/AB 分支的冻结 λ（其余分支为 None）
      evals        {split: {round: {summary_sha256, rows_sha256, global_sha256}}} —— 评价完成状态（与 rounds_done 分离）
    恢复不删除任何已提交文件：未提交的张量按规则重训并原子替换；孤立的聚合文件必须与重算结果逐位一致才复用。"""

    def __init__(self, rt: Runtime, branch: str, *, lam: float | None = None,
                 task_provider: TaskProvider | None = None) -> None:
        if branch not in BRANCHES:
            raise ConfigurationError(f"Unknown branch {branch}")
        grid = lambda_grid(rt.design)
        if branch in CONSTRUCT_BRANCHES:
            if lam is None or not (0.0 <= float(lam) <= X.LAMBDA_MAX) or float(lam) not in grid:
                raise ConfigurationError(f"Branch {branch} requires a frozen lambda from the pre-registered grid {grid}")
        elif lam is not None:
            raise ConfigurationError(f"Branch {branch} has no A/B construction (lambda must be None)")
        self.rt = rt
        self.inputs: SeriesInputs = rt.inputs
        self.branch = branch
        self.lam = None if lam is None else float(lam)
        self._provider = task_provider
        if task_provider is not None and rt.design["execution"].get("enabled") is True:
            raise ConfigurationError("task_provider is test-only and refused when execution.enabled is true")
        self.dir = rt.series_dir / f"traj_{branch}"
        rt.guard_write(self.dir / "state.json")
        self.dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.dir / "state.json"
        self.state = read_json(self.state_path) or {
            "series": rt.series, "branch": branch, "rounds_done": 0, "chain": [], "identity": None,
            "lambda": self.lam, "protocol": "u12_ab_frozen_F1_F8",
            "evals": {"dev": {}, "test": {}, "probe": {}, "locked_confirmation": {}}}
        self.state.setdefault("evals", {"dev": {}, "test": {}, "probe": {}, "locked_confirmation": {}})
        self.recovery_log: list[dict[str, Any]] = []
        self.lock = None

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

    # ------------------------------------------------------------ 恢复与链
    def _write_state(self) -> None:
        atomic_json(self.state_path, self.state, overwrite=True)

    def _log_recovery(self, **entry: Any) -> None:
        self.recovery_log.append(entry)
        print(f"[u12ab:{self.rt.series}:traj_{self.branch}] recovery: {entry}", flush=True)

    def verify_chain(self, rounds_done: int | None = None, *, with_uploads: bool = True) -> None:
        """整链核对：链长 == rounds_done；链根 == T0；每轮起点 == 上轮聚合；聚合、上传文件与 meta 哈希与记录一致。"""
        rounds_done = int(self.state["rounds_done"]) if rounds_done is None else rounds_done
        chain = self.state["chain"]
        if len(chain) != rounds_done:
            raise CheckpointError(f"Chain length {len(chain)} != rounds_done {rounds_done}")
        root = self.global_path(0)
        if not root.exists():
            raise CheckpointError("Chain root (Task1 T0 copy) is missing")
        prev = sha256_file(root)
        if prev != self.inputs.t0_sha256:
            raise CheckpointError("Chain root is not Task1 T0")
        for idx, entry in enumerate(chain, start=1):
            if int(entry["round"]) != idx:
                raise CheckpointError(f"Chain round sequence broken: expected {idx}, got {entry['round']}")
            if entry["start"]["sha256"] != prev:
                raise CheckpointError(f"Chain broken at round {entry['round']}: start hash")
            aggregate = self.global_path(entry["round"])
            if not aggregate.exists():
                raise CheckpointError(f"Chain broken at round {entry['round']}: aggregate file missing")
            if sha256_file(aggregate) != entry["aggregate"]["sha256"]:
                raise CheckpointError(f"Chain broken at round {entry['round']}: aggregate file hash")
            missing_slots = [s for s in BRANCH_SLOTS[self.branch] if s not in entry["uploads"]]
            if missing_slots:
                raise CheckpointError(f"Chain broken at round {entry['round']}: missing slot uploads {missing_slots}")
            for name, up in entry["uploads"].items():
                path = Path(up["path"])
                if not path.exists():
                    raise CheckpointError(f"Chain broken at round {entry['round']}: upload {name} missing ({path})")
                if with_uploads and sha256_file(path) != up["sha256"]:
                    raise CheckpointError(f"Chain broken at round {entry['round']}: upload {name}")
                meta = read_json(self.meta_path(entry["round"], name))
                if meta is None or meta["sha256"] != up["sha256"]:
                    raise CheckpointError(f"Chain broken at round {entry['round']}: upload meta {name}")
            prev = entry["aggregate"]["sha256"]

    def _prepare_resume(self) -> None:
        identity = self.rt.inputs.identity()
        if self.state["identity"] is None:
            self.state["identity"] = identity
            self._write_state()
        else:
            self.rt.inputs.verify_identity(self.state["identity"])
        if self.state.get("lambda") != self.lam:
            raise CheckpointError("Frozen lambda changed since the run started")
        self.verify_chain()
        for d in sorted(self.dir.glob("round_*")):
            if d.is_dir() and int(d.name.split("_")[1]) > int(self.state["rounds_done"]):
                self._log_recovery(action="uncommitted_round_dir_retained", round=int(d.name.split("_")[1]))

    # ------------------------------------------------------------ 任务数据
    def _task_data(self, task: dict[str, Any], r: int) -> tuple[list[dict], list[str]]:
        if task["role"] in TARGET_CLIENTS:
            return self.inputs.target_trainer_records(task["role"], r), self.inputs.target_expected_ids(task["role"], r)
        ci = int(task["client_index"])
        return self.inputs.normal_records(ci), self.inputs.normal_expected_ids(ci, r)

    def _task_identity(self, r: int, name: str) -> dict[str, Any]:
        return {"series": self.rt.series, "branch": self.branch, "round": r, "name": name,
                "code_fingerprint": self.inputs.code_fingerprint(), "trainer_cfg_hash": self.rt.tcfg["_hash"],
                "dataset_hash": self.rt.dataset_hash, "identity_hash": self.rt.identity_hash}

    # ------------------------------------------------------------ U12 → AB 同轮复用
    def _joint_reuse_source(self, r: int, start: dict[str, Any], start_flat: dict[str, torch.Tensor]) -> dict[str, Any] | None:
        """AB 分支：仅当 U12 分支同轮起点与本分支起点逐位相同（同一 G）时，才允许逐字节复用其真实上传。
        返回 {"note", "uploads": {name: {path, sha256, meta}}}；不满足时返回 {"note", "uploads": None}。"""
        u12_state = peer_state(self.rt, "U12")
        if u12_state is None or int(u12_state["rounds_done"]) < r or len(u12_state["chain"]) < r:
            return {"note": "U12 round not committed yet: no cross-branch reuse", "uploads": None}
        entry = u12_state["chain"][r - 1]
        g_u12_path = self.rt.series_dir / "init_adapter.safetensors" if r == 1 else \
            self.rt.series_dir / "traj_U12" / f"global_{r - 1:03d}.safetensors"
        if sha256_file(g_u12_path) != entry["start"]["sha256"]:
            raise CheckpointError(f"U12 chain start hash mismatch at round {r}")
        if state_digest(self.rt.load_flat(g_u12_path)) != start["state_digest"]:
            return {"note": "U12 and AB previous aggregate states differ (not the same G): cross-branch reuse stopped",
                    "uploads": None}
        # 可复用的真实上传 = U12 的全部训练任务（U1、U2、N2…N9）∩ 本分支的训练任务（AB 与之相同）
        u12_names = {t["name"] for t in training_plan("U12")}
        plan = {t["name"]: t for t in training_plan(self.branch) if t["name"] in u12_names}
        out = {}
        for name, task in plan.items():
            up = entry["uploads"].get(name)
            if up is None:
                return {"note": f"U12 has no committed upload {name} at round {r}: no cross-branch reuse", "uploads": None}
            path = self.rt.series_dir / "traj_U12" / f"round_{r:03d}" / "uploads" / f"{name}.safetensors"
            meta = read_json(path.with_name(f"{name}.meta.json"))
            if meta is None or sha256_file(path) != up["sha256"] or meta["sha256"] != up["sha256"]:
                raise CheckpointError(f"U12 upload {name} r{r} is not intact; cannot reuse")
            _, expected = self._task_data(task, r)
            if meta.get("consumed_sample_ids") != expected or int(meta["client_index"]) != int(task["client_index"]):
                raise CheckpointError(f"U12 upload {name} r{r} plan differs from AB: cannot reuse")
            for key in ("code_fingerprint", "trainer_cfg_hash", "dataset_hash", "identity_hash"):
                if meta["identity"].get(key) != self._task_identity(r, name)[key]:
                    raise CheckpointError(f"U12 upload {name} r{r} training identity differs: cannot reuse ({key})")
            out[name] = {"path": str(path), "sha256": up["sha256"], "meta": meta}
        return {"note": "U12 and AB start states are bitwise identical: U12 real uploads reused byte-for-byte",
                "uploads": out}

    def _copy_reused_upload(self, r: int, name: str, source: dict[str, Any], uncommitted: bool) -> dict[str, torch.Tensor]:
        path = self.upload_path(r, name)
        self.rt.guard_write(path)
        if not uncommitted and path.exists():
            raise FileExistsError(f"Refusing to overwrite existing upload: {path}")
        tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
        try:
            shutil.copyfile(source["path"], tmp)
            if sha256_file(tmp) != source["sha256"]:
                raise CheckpointError(f"Reused upload copy checksum mismatch: {source['path']}")
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
        return self.rt.load_flat(path, source["sha256"])

    # ------------------------------------------------------------ 主循环
    def run(self, rounds: int, *, lock: bool = True, evaluate: bool = True) -> dict[str, Any]:
        """从 rounds_done+1 训练到 rounds（含）。同一轨迹同一时刻只允许一个持有进程。"""
        held = False
        if lock:
            self.lock = TrainLock(self.dir, label=f"u12ab traj_{self.branch} series={self.rt.series}")
            self.lock.acquire(f"u12ab traj_{self.branch} series={self.rt.series}")
            held = True
        try:
            if self._provider is None:
                self.rt.ensure_model()
            else:
                self.rt.copy_t0_into_series_dir()     # CPU 机制测试：链根 T0 副本必须与 Task1 T0 逐字节一致
            self._prepare_resume()
            start_r = int(self.state["rounds_done"]) + 1
            if evaluate and self._provider is None:
                self.catch_up_evals(rounds)           # 恢复/首次启动：补做已提交轮次缺失的评价（含 T0 的 dev 评价）
            if start_r > rounds:
                return {"series": self.rt.series, "branch": self.branch, "rounds_done": self.state["rounds_done"],
                        "nothing_to_do": True}
            t0 = time.time()
            for r in range(start_r, rounds + 1):
                tr = time.time()
                manifest = self.run_round(r)
                self.state["rounds_done"] = r          # 链与 rounds_done 同一次原子写入提交
                self._write_state()
                print(f"[u12ab:{self.rt.series}:traj_{self.branch}] round {r}/{rounds} committed in {time.time()-tr:.0f}s",
                      flush=True)
                if evaluate and self._provider is None:
                    self.evaluate_scheduled(r)
            if evaluate and self._provider is None:
                self.catch_up_evals(rounds)
            return {"series": self.rt.series, "branch": self.branch, "rounds_done": self.state["rounds_done"],
                    "lambda": self.lam, "recovery_log": self.recovery_log, "wall_s": time.time() - t0}
        finally:
            if held and self.lock is not None:
                self.lock.release()

    # ------------------------------------------------------------ 一轮
    def run_round(self, r: int) -> dict[str, Any]:
        rt, branch = self.rt, self.branch
        slots = BRANCH_SLOTS[branch]
        rdir = self.round_dir(r)
        rt.guard_write(rdir / "round_manifest.json")
        (rdir / "uploads").mkdir(parents=True, exist_ok=True)
        ckpt_root = rdir / "ckpt"
        start_path = self.global_path(r - 1)
        start_flat = rt.load_flat(start_path)
        start = {"path": str(start_path), "sha256": sha256_file(start_path), "state_digest": state_digest(start_flat)}
        expected_prev = (self.state["chain"][r - 2]["aggregate"]["sha256"] if r >= 2
                         else sha256_file(self.global_path(0)))
        if start["sha256"] != expected_prev:
            raise CheckpointError(f"Round {r} start is not the previous aggregate of this branch")
        uploads: dict[str, dict[str, Any]] = {}
        t_train = 0.0
        plan = training_plan(branch)
        committed_round = r <= int(self.state["rounds_done"])
        joint = (self._joint_reuse_source(r, start, start_flat)
                 if branch == "AB" and not committed_round else
                 {"note": "committed round re-verification: no reuse", "uploads": None})

        for task in plan:
            t = time.time()
            uploads[task["name"]] = self._run_task(task, r, start_flat, start, ckpt_root, slots,
                                                   committed_round, joint)
            t_train += time.time() - t

        constructs = self._construct(r, start_flat, start, uploads, slots, committed_round) \
            if branch in CONSTRUCT_BRANCHES else None

        missing = [n for n in slots if n not in uploads]
        bad = [n for n, u in uploads.items() if u["aggregated"] != (n in slots)]
        if missing or bad:
            raise CheckpointError(f"Branch {branch} r{r}: slot bookkeeping inconsistent "
                                  f"(missing={missing}, wrong_aggregated_flag={bad})")

        slot_flats = []
        for n in slots:
            if sha256_file(Path(uploads[n]["path"])) != uploads[n]["sha256"]:
                raise CheckpointError(f"Upload {n} r{r} changed on disk before aggregation")
            slot_flats.append(rt.load_flat(Path(uploads[n]["path"])))
        agg_flat = X.server_aggregate(slot_flats)
        agg_path = self.global_path(r)
        if agg_path.exists():
            prev = rt.load_flat(agg_path)                     # 损坏 → CheckpointError（不删除、不覆盖）
            if any(not torch.equal(prev[k], agg_flat[k]) for k in agg_flat):
                raise CheckpointError(f"Orphan aggregate r{r} != real FedAvg of committed uploads: {agg_path}")
            saved = {"sha256": sha256_file(agg_path), "state_digest": state_digest(prev), "path": str(agg_path)}
            self._log_recovery(action="reuse_orphan_aggregate_verified", round=r)
        elif committed_round:
            raise CheckpointError(f"Round {r} is in the chain but its aggregate file is missing: {agg_path}")
        else:
            saved = rt.save_flat(agg_path, agg_flat, metadata={"round": str(r), "branch": branch})

        extras: dict[str, Any] = {}
        if branch == "AB":
            extras["joint_reuse"] = {"note": joint["note"], "reused_uploads": sorted(joint["uploads"] or [])}
            extras["joint_vs_U12"] = self._verify_joint(r, start_flat, uploads, agg_flat)
        if branch == "00":
            extras["historical_00_reproduction"] = self._historical_00_check(r, agg_flat)
        manifest = {
            "series": rt.series, "branch": branch, "round": r, "slots": slots, "n_uploads": len(slots),
            "weights": X.client_weights(len(slots)), "aggregator": "src.fed.aggregate.fedavg", "start": start,
            "lambda": self.lam, "uploads": uploads, "constructs": constructs, **extras,
            "aggregate": {"path": saved["path"], "sha256": saved["sha256"], "state_digest": saved["state_digest"]},
            "timing": {"train_s": t_train},
            "code": {"commit": _git_commit(), "fingerprint": self.inputs.code_fingerprint(),
                     "identity_hash": rt.identity_hash},
            "commit_protocol": "uploads: tensor→meta.json; aggregate: file→state.json.chain", "ts": time.time(),
        }
        mp = rdir / "round_manifest.json"
        if mp.exists():
            old = read_json(mp)
            if old is None or old["aggregate"]["sha256"] != manifest["aggregate"]["sha256"] or \
                    old["start"]["sha256"] != start["sha256"]:
                raise CheckpointError(f"Existing round_manifest r{r} inconsistent with recomputation")
        else:
            if committed_round:
                raise CheckpointError(f"Round {r} is in the chain but round_manifest.json is missing: {mp}")
            atomic_json(mp, manifest, overwrite=False)
        if committed_round:
            self._log_recovery(action="committed_round_reverified", round=r)
            return manifest
        self.state["chain"].append({"round": r, "start": start,
                                    "uploads": {n: {"path": uploads[n]["path"], "sha256": uploads[n]["sha256"]}
                                                for n in uploads},
                                    "aggregate": {"path": saved["path"], "sha256": saved["sha256"]}})
        if ckpt_root.exists():
            shutil.rmtree(ckpt_root, ignore_errors=True)
        return manifest

    # ------------------------------------------------------------ 单个任务
    def _run_task(self, task: dict[str, Any], r: int, start_flat: dict[str, torch.Tensor], start: dict[str, Any],
                  ckpt_root: Path, slots: list[str], committed_round: bool, joint: dict[str, Any]) -> dict[str, Any]:
        name, role, ci = task["name"], task["role"], int(task["client_index"])
        records, expected = self._task_data(task, r)
        path, meta_p = self.upload_path(r, name), self.meta_path(r, name)
        status = upload_status(path, meta_p)
        if status == "corrupt_missing_tensor":
            raise CheckpointError(f"Upload meta exists but tensor is missing (data corruption): {path}")
        if status == "committed":
            meta = verify_committed_upload(path, meta_p, expected_start_sha256=start["sha256"], expected_sample_ids=expected)
            if meta.get("aggregated") != (name in slots) or meta.get("constructed"):
                raise CheckpointError(f"Committed upload {name} r{r} has inconsistent flags")
            return {**meta, "path": str(path)}
        if committed_round:
            raise CheckpointError(f"Round {r} is already in the chain but upload {name} is {status}; "
                                  f"refusing to retrain a committed round (commit record corrupted): {path}")
        uncommitted = status == "uncommitted"
        if uncommitted:
            self._log_recovery(action="retrain_uncommitted_upload", round=r, name=name, orphan_sha256=sha256_file(path))
        reuse = joint["uploads"] or {}
        meta_extra: dict[str, Any] = {}
        reused = None
        if name in reuse:
            # 跨分支复用：逐字节复制 U12 的已提交上传（已核对 sha256），只写 meta——不重新序列化，
            # 以保持与 U12 文件逐字节相同。
            flat = self._copy_reused_upload(r, name, reuse[name], uncommitted)
            consumed = reuse[name]["meta"]["consumed_sample_ids"]
            reused = {"sha256": reuse[name]["sha256"], "state_digest": state_digest(flat)}
            meta_extra = {"reused_from": {"branch": "U12", "round": r, "path": reuse[name]["path"],
                                          "sha256": reuse[name]["sha256"]},
                          "average_loss": reuse[name]["meta"].get("average_loss"), "elapsed_seconds": 0.0}
        elif self._provider is not None:
            res = self._provider(branch=self.branch, round_index=r, task=dict(task), expected_ids=list(expected),
                                 start_flat=start_flat, start_sha256=start["sha256"])
            missing_keys = [k for k in TASK_RESULT_KEYS if k not in res]
            if missing_keys:
                raise CheckpointError(f"task_provider result missing keys {missing_keys}")
            if res.get("start_sha256", start["sha256"]) != start["sha256"]:
                raise CheckpointError(f"{name} r{r}: provider upload was trained from a different start "
                                      f"({res.get('start_sha256')} != {start['sha256']}) — cross-start reuse refused")
            state, consumed = res["state"], res["consumed_sample_ids"]
            meta_extra = {"average_loss": res["average_loss"], "elapsed_seconds": res["elapsed_seconds"]}
        else:
            res = self.rt.train_task(branch=self.branch, round_index=r, role=role, client_index=ci, name=name,
                                     records=records, start_flat=start_flat, ckpt_root=ckpt_root / name,
                                     expected_ids=expected)
            state, consumed = res["state"], res["consumed_sample_ids"]
            meta_extra = {"average_loss": res["average_loss"], "elapsed_seconds": res["elapsed_seconds"]}
        if consumed != expected:
            raise CheckpointError(f"{name} r{r}: consumed order != plan")
        meta = {"role": role, "client_index": ci, "consumed_sample_ids": list(consumed),
                "start_sha256": start["sha256"], "aggregated": name in slots, "constructed": False,
                "identity": self._task_identity(r, name), **meta_extra}
        if reused is not None:
            atomic_json(meta_p, {**meta, "round": r, **reused}, overwrite=uncommitted)
            return {**meta, "round": r, **reused, "path": str(path)}
        return commit_upload(self.rt, path, meta_p, state, {**meta, "round": r}, uncommitted=uncommitted)

    # ------------------------------------------------------------ 构造 A/B
    def _construct(self, r: int, start_flat: dict[str, torch.Tensor], start: dict[str, Any],
                   uploads: dict[str, dict[str, Any]], slots: list[str], committed_round: bool) -> dict[str, Any]:
        """A/B/AB 分支：只用本分支当轮真实训练的 U1、U2 参照上传与冻结 λ 构造（F6）。"""
        lam = self.lam
        for ref in TARGET_CLIENTS:
            meta = uploads[ref]
            if meta["aggregated"] or meta["start_sha256"] != start["sha256"]:
                raise CheckpointError(f"{ref} r{r}: construction input must be a non-aggregated reference "
                                      f"trained from this branch's current G")
        U1_flat = self.rt.load_flat(Path(uploads["U1"]["path"]), uploads["U1"]["sha256"])
        U2_flat = self.rt.load_flat(Path(uploads["U2"]["path"]), uploads["U2"]["sha256"])
        c = X.construct_fp32(U1_flat, U2_flat, lam)
        flats32 = {"A": alg.flatten(c["A32"]), "B": alg.flatten(c["B32"])}
        for name in ("A", "B"):
            if name not in slots:                       # 只上传本分支槽位内的那半（A→A，B→B，AB→两者）
                continue
            path, meta_p = self.upload_path(r, name), self.meta_path(r, name)
            status = upload_status(path, meta_p)
            if status == "corrupt_missing_tensor":
                raise CheckpointError(f"Construct meta exists but tensor is missing: {path}")
            if status == "committed":
                prev = self.rt.load_flat(path)
                if any(not torch.equal(prev[k], v) for k, v in flats32[name].items()):
                    raise CheckpointError(f"Committed construct {name} r{r} differs from reconstruction")
                saved = {"sha256": sha256_file(path), "state_digest": state_digest(prev)}
            elif committed_round:
                raise CheckpointError(f"Round {r} is in the chain but construct {name} is not committed; "
                                      f"refusing to rebuild: {path}")
            else:
                if status == "uncommitted":
                    self._log_recovery(action="rebuild_uncommitted_construct", round=r, name=name)
                saved = self.rt.save_flat(path, flats32[name], overwrite=status == "uncommitted",
                                          metadata={"round": str(r), "role": name, "constructed": "symmetric_factor_interpolation",
                                                                    "lambda": repr(lam)})
            reloaded = self.rt.load_flat(path, saved["sha256"])
            meta = {"sha256": saved["sha256"], "state_digest": saved["state_digest"], "role": name,
                    "client_index": slots.index(name), "constructed": True, "aggregated": True, "lambda": lam,
                    "kind": "symmetric_factor_interpolation",
                    "start_sha256": start["sha256"],
                    "construction_inputs": {"G": start["sha256"], "U1": uploads["U1"]["sha256"],
                                            "U2": uploads["U2"]["sha256"]},
                    "consumed_sample_ids": [], "identity": self._task_identity(r, name)}
            if meta_p.exists():
                old = read_json(meta_p)
                if old != meta:
                    raise CheckpointError(f"Construct meta {name} r{r} differs from reconstruction")
            else:
                if committed_round:
                    raise CheckpointError(f"Round {r} is in the chain but construct meta {name} is missing: {meta_p}")
                atomic_json(meta_p, meta, overwrite=False)
            uploads[name] = {**meta, "path": str(path)}
        # 核验：已序列化回读的构造上传（分支内未上传的那一半用内存 FP32 参与因和核对）
        a_flat = self.rt.load_flat(self.upload_path(r, "A"), uploads["A"]["sha256"]) if "A" in uploads else flats32["A"]
        b_flat = self.rt.load_flat(self.upload_path(r, "B"), uploads["B"]["sha256"]) if "B" in uploads else flats32["B"]
        tol = numerical_tolerances(self.rt.design)
        record = X.verify_constructed_uploads(U1_flat, U2_flat, lam, a_flat, b_flat, tol, per_module=False)
        record.pop("representability", None)
        G = alg.to_pairs(start_flat)
        normal_medians = self._normal_median_scale(uploads, slots, start_flat)
        record["update_scales"] = {
            "A": X.update_scales(alg.to_pairs(a_flat), G), "B": X.update_scales(alg.to_pairs(b_flat), G),
            "U1": X.update_scales(alg.to_pairs(U1_flat), G), "U2": X.update_scales(alg.to_pairs(U2_flat), G),
            "normal_median": normal_medians}
        record["construction_inputs"] = {"G": start["sha256"], "U1": uploads["U1"]["sha256"], "U2": uploads["U2"]["sha256"]}
        return record

    def _normal_median_scale(self, uploads: dict[str, dict[str, Any]], slots: list[str], start_flat) -> dict[str, float]:
        rows = []
        for name in slots:
            if name.startswith("N"):
                rows.append(X.update_scales(alg.to_pairs(self.rt.load_flat(Path(uploads[name]["path"]))),
                                            alg.to_pairs(start_flat)))
        if not rows:
            return {}
        return {k: sorted(r[k] for r in rows)[len(rows) // 2] for k in rows[0]}

    # ------------------------------------------------------------ U12/AB 逐轮核验（Q3 + Q6）
    def _verify_joint(self, r: int, start_flat: dict[str, torch.Tensor], uploads: dict[str, dict[str, Any]],
                      agg_flat: dict[str, torch.Tensor]) -> dict[str, Any]:
        """AB 分支当轮：若 U12 同轮已提交，则比较两条联合轨迹的起点、U1/U2/N2…N9 上传与真实聚合结果。
        Q3 + Q6：同时检查因子相对误差与有效更新相对误差（均 ≤ 1e-5），禁止使用逐位相等作为唯一判据。"""
        u12_state = peer_state(self.rt, "U12")
        if u12_state is None or int(u12_state["rounds_done"]) < r:
            return {"status": "deferred", "note": "U12 round not committed yet; run the verify-joint stage after both complete"}
        entry = u12_state["chain"][r - 1]
        g_u12 = self.rt.load_flat(Path(entry["start"]["path"]), entry["start"]["sha256"])
        same_start = state_digest(g_u12) == state_digest(start_flat)
        upload_match = {}
        for name in ("U1", "U2", *[f"N{j}" for j in range(2, 10)]):
            mine = self.rt.load_flat(Path(uploads[name]["path"]), uploads[name]["sha256"])
            theirs = self.rt.load_flat(Path(entry["uploads"][name]["path"]), entry["uploads"][name]["sha256"])
            upload_match[name] = state_digest(mine) == state_digest(theirs)
        agg_u12 = self.rt.load_flat(Path(entry["aggregate"]["path"]), entry["aggregate"]["sha256"])
        diff = X.aggregate_difference(alg.to_pairs(agg_flat), alg.to_pairs(agg_u12), alg.to_pairs(g_u12),
                                      with_effective=True)
        tol = numerical_tolerances(self.rt.design)
        gate = X.aggregate_equivalence_gate(diff, tol)
        out = {"status": "verified", "same_start_bitwise": same_start, "uploads_bitwise_equal": upload_match,
               "aggregate": diff, "gate": gate,
               "server_aggregate_rel_max": tol["server_aggregate_rel_max"],
               "effective_update_rel_max": tol["effective_update_rel_max"],
               "pass": gate["pass"]}
        if not gate["pass"]:
            raise CheckpointError(
                f"AB real server aggregate is not equivalent to U12 at round {r} (Q3/Q6 hard stop 7): "
                f"factor_rel={diff['server_aggregate_rel']} (max={tol['server_aggregate_rel_max']}), "
                f"effective_update_rel={diff.get('effective_update_rel')} (max={tol['effective_update_rel_max']})")
        return out

    # ------------------------------------------------------------ 00 分支历史复现（环境自检）
    def _historical_00_check(self, r: int, agg_flat: dict[str, torch.Tensor]) -> dict[str, Any] | None:
        """新 00 分支的 plan 与历史 P1/E-D3 的 00 轨迹完全相同：逐轮比较聚合结果是否逐位复现（记录，不作门）。"""
        for spec in self.rt.run["historical"]["trajectories"].values():
            if spec["series"] == self.rt.series and str(spec["branch"]) == "00" and "backup_of" not in spec \
                    and int(spec["rounds"][0]) <= r <= int(spec["rounds"][1]):
                path = resolve_path(spec["dir"]) / f"global_{r:03d}.safetensors"
                if not path.exists():
                    return {"historical_trajectory": spec["dir"], "round": r, "status": "historical file missing"}
                hist = self.rt.load_flat(path)
                return {"historical_trajectory": spec["dir"], "round": r,
                        "bitwise_equal_historical_00": state_digest(hist) == state_digest(agg_flat),
                        "historical_sha256": sha256_file(path)}
        return None

    # ------------------------------------------------------------ 评价调度（GPU；实现见 evaluate.py；Q8）
    def eval_schedule(self, key: str, default=None):
        return self.rt.run["eval_schedule"].get(key, default)

    def evaluate_scheduled(self, r: int) -> None:
        """训练期间只执行 dev 与每轮 probe 评价；test（holdout）与 locked_confirmation 延迟至全局 λ 冻结后的最终评价阶段（Q8）。"""
        from src.e11.task2_u12_ab import evaluate as EV
        if r in {int(x) for x in self.eval_schedule("dev_rounds", [])}:
            EV.evaluate_round(self, r, "dev")
        if self.eval_schedule("probe_every_round", False):
            EV.evaluate_round(self, r, "probe")

    def catch_up_evals(self, rounds_limit: int, *, include_final: bool = False) -> None:
        """补做已提交轮次缺失的评价。默认（include_final=False）仅补做 dev 与 probe；
        只有全局 λ 冻结后的最终评价阶段传入 include_final=True 才允许执行 test 与 locked_confirmation（Q8）。"""
        from src.e11.task2_u12_ab import evaluate as EV
        done = int(self.state["rounds_done"])
        dev = {int(x) for x in self.eval_schedule("dev_rounds", [])}
        test = {int(x) for x in self.eval_schedule("test_rounds", [])} if include_final else set()
        locked = {int(x) for x in self.eval_schedule("locked_confirmation_rounds", [])} if include_final else set()
        for r in range(0, min(done, rounds_limit) + 1):
            if r in dev and not EV.eval_is_complete(self, r, "dev"):
                self._log_recovery(action="redo_eval", round=r, split="dev")
                EV.evaluate_round(self, r, "dev")
            if r >= 1 and self.eval_schedule("probe_every_round", False) and not EV.eval_is_complete(self, r, "probe"):
                self._log_recovery(action="redo_eval", round=r, split="probe")
                EV.evaluate_round(self, r, "probe")
            if r in test and not EV.eval_is_complete(self, r, "test"):
                self._log_recovery(action="redo_eval", round=r, split="test")
                EV.evaluate_round(self, r, "test")
            if r in locked and not EV.eval_is_complete(self, r, "locked_confirmation"):
                self._log_recovery(action="redo_eval", round=r, split="locked_confirmation")
                EV.evaluate_round(self, r, "locked_confirmation")


def verify_joint_series(rt: Runtime, rounds: int | None = None) -> dict[str, Any]:
    """独立核验阶段（CPU，只读）：U12 与 AB 两条联合轨迹逐轮比较起点、参照上传、因子相对误差与有效更新相对误差（Q3+Q6）。
    任一轮因子相对误差或有效更新相对误差超 1e-5 → CheckpointError；禁止使用逐位相等作为唯一判据。"""
    u12 = Trajectory(rt, "U12")
    ab_state = read_json(rt.series_dir / "traj_AB" / "state.json")
    if ab_state is None:
        raise CheckpointError("No AB trajectory to verify against U12")
    ab = Trajectory(rt, "AB", lam=None if ab_state.get("lambda") is None else float(ab_state["lambda"]))
    n = min(int(u12.state["rounds_done"]), int(ab.state["rounds_done"]))
    if rounds is not None:
        n = min(n, rounds)
    tol = numerical_tolerances(rt.design)
    rows, bitwise_through = [], 0
    for r in range(1, n + 1):
        e1, e2 = u12.state["chain"][r - 1], ab.state["chain"][r - 1]
        g1 = rt.load_flat(u12.global_path(r - 1), e1["start"]["sha256"])
        g2 = rt.load_flat(ab.global_path(r - 1), e2["start"]["sha256"])
        a1 = rt.load_flat(u12.global_path(r), e1["aggregate"]["sha256"])
        a2 = rt.load_flat(ab.global_path(r), e2["aggregate"]["sha256"])
        u1 = rt.load_flat(Path(e1["uploads"]["U1"]["path"]), e1["uploads"]["U1"]["sha256"])
        u2 = rt.load_flat(Path(e1["uploads"]["U2"]["path"]), e1["uploads"]["U2"]["sha256"])
        v1 = rt.load_flat(Path(e2["uploads"]["U1"]["path"]), e2["uploads"]["U1"]["sha256"])
        v2 = rt.load_flat(Path(e2["uploads"]["U2"]["path"]), e2["uploads"]["U2"]["sha256"])
        same_start = state_digest(g1) == state_digest(g2)
        same_uploads = state_digest(u1) == state_digest(v1) and state_digest(u2) == state_digest(v2)
        diff = X.aggregate_difference(alg.to_pairs(a2), alg.to_pairs(a1), alg.to_pairs(g1), with_effective=True)
        gate = X.aggregate_equivalence_gate(diff, tol)
        rows.append({"round": r, "same_start_bitwise": same_start, "U1_U2_uploads_bitwise_equal": same_uploads,
                     "aggregate": diff, "gate": gate, "pass": gate["pass"]})
        if not gate["pass"]:
            raise CheckpointError(
                f"verify-joint: AB aggregate not equivalent to U12 at round {r} (Q3/Q6): {gate}")
        if diff["bitwise_identical"] and same_start and bitwise_through == r - 1:
            bitwise_through = r
    return {"series": rt.series, "rounds_verified": len(rows), "rounds": rows, "all_within_gate": True,
            "worst_server_aggregate_rel": max((x["aggregate"]["server_aggregate_rel"] for x in rows), default=None),
            "worst_effective_update_rel": max((x["aggregate"]["effective_update_rel"] for x in rows), default=None),
            "bitwise_identical_through_round": bitwise_through,
            "bitwise_used_as_sole_criterion": False,
            "same_trajectory_within_gate": len(rows) > 0 and all(x["pass"] for x in rows)}
