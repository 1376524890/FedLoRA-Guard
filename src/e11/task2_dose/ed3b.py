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

执行安全修订（用户 2026-11-30 正式训练前二次审查）：
  - BranchTrainLock：同一分支只允许一个训练进程（lock 文件 + PID 存活检查）；
  - GPU 钉死：U/00 训练固定 GPU2（串行），U 上传评价固定 GPU0（并发）；
  - 00 分支启动前置八条件（check_ed3b_00_prerequisites）：U 必须先完整完成 r84
    （训练 + 全部评价 + 上传评价 24 轮哈希核验 + 无活动训练进程）；
  - Ed3bUploadEvaluator 改为 fast-fail：评价失败立即抛出（无宽泛 except、无重试
    机制、无静默跳过）；consumed.jsonl 记录评价产物 .json/.jsonl 双哈希，重启与
    完成判定共用 verify_complete 逐轮核验（输入哈希 + 输出哈希 + 无重复无遗漏）；
  - backup_ed3_traj 增加备份内容核验（文件清单 + 逐文件 SHA256 全比较）。

最终审查修复（用户 2026-11-30 第三轮，训练启动前）：
  - PidFileLock：锁创建改为操作系统级排他（os.open O_CREAT|O_EXCL）——两个进程
    同时申请同一锁时内核只允许一个成功，消除 check-then-write 竞争窗口；崩溃残留
    （PID 已死）清理后重新尝试排他创建；不可解析锁文件保守拒绝；release 只删除
    当前进程持有的锁；
  - UploadEvalLock：GPU0 上传评价进程互斥锁（独立锁文件 .ueval.lock.json，不与
    U/00 训练锁混用）；必须在加载 GPU0 模型之前取得；退出经 finally 释放；
  - check_ed3b_00_prerequisites 在原八条件外新增完整性核验三类：verify_chain(84)
    （r1–r84 每轮起点/上传/聚合哈希 + 轮间连续关系 + meta）、verify_identity
    （当前训练身份与历史记录一致）、state branch/series 正确性。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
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
# 执行安全（用户 2026-11-30 指令）：U 与 00 训练固定 GPU2（串行关键路径）；
# U 上传评价固定 GPU0（与训练并发）。CLI 层强制核对，不接受其他 GPU。
ED3B_TRAIN_GPU = 2
ED3B_UPLOAD_EVAL_GPU = 0
# E-D3 r60 终点聚合哈希（钉死常量，镜像 P1_GLOBAL_030_SHA 先例；U 与 00 各自独立，禁止共用）
ED3_GLOBAL_060_SHA = {"U": "6be68980d9958ff0bc939516651e4497612639558b699465c3f53457da96e53b",
                      "00": "c0a1240a19f4b8a3657b3ae9ac041403b9886580983640329668198c906ec5bc"}
ED3B_DATA_REL = "reports/e11_task2_dose/dose_20261129/data/ed3b_pairs_r61_84.json"


def _ed3b_frozen_sha256() -> str:
    import yaml
    cfg = yaml.safe_load((Path(__file__).resolve().parents[3] / "configs/e11/task2_dose_ed3b.yaml")
                         .read_text(encoding="utf-8"))
    return str(cfg["frozen_data"]["ed3b_pairs_sha256"])


def _atomic_write_text(path: Path, text: str) -> None:
    """同目录临时文件 + os.replace 原子写（避免半写文件被当作完整产物）。"""
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------- 跨进程排他锁（最终审查修复 2026-11-30）
class PidFileLock:
    """跨进程排他锁：操作系统级排他创建（os.open O_CREAT|O_EXCL）+ PID 存活检查。

    排他性由内核保证：两个进程同时申请同一锁文件时，O_CREAT|O_EXCL 只允许一个
    open 成功，另一个得到 EEXIST——不存在「检查不存在→写入」的竞争窗口。

    - acquire（fail-fast）：锁被存活 PID 持有 → CheckpointError（明确拒绝）；
      崩溃残留（PID 已死）→ 打印告警后清除并**重新尝试排他创建**；
      不可解析 → 保守拒绝（人工核查后再删，不自动清除）；
    - acquire_spin（互斥等待）：锁被存活 PID 持有时自旋等待直至释放或超时
      （watch_registry 读-改-写全程互斥使用）；
    - release：只能删除当前进程持有的锁（PID 不符 → 告警不删）；
    - 崩溃残留清理带 inode 守卫：读取后若锁文件已被他人替换（清理残留后新建），
      不删除新锁，重新走排他创建路径。
    """

    def __init__(self, lock_dir: Path, *, name: str = "train", label: str = "训练",
                 conflict: str = "同一时刻只允许一个持有进程", note: str = "") -> None:
        self.lock_dir = Path(lock_dir)
        self.name = name
        self.label = label
        self.conflict = conflict
        self.note = note
        self.path = self.lock_dir / f".{name}.lock.json"
        self._held = False

    @staticmethod
    def _pid_alive(pid: int) -> bool:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True    # 属其他用户的存活进程——仍按活动处理
        return True

    def _try_exclusive_create(self, note: str) -> bool:
        """O_CREAT|O_EXCL 排他创建；成功写入持有者信息返回 True，已存在返回 False。"""
        payload = json.dumps({
            "pid": os.getpid(), "name": self.name, "label": self.label,
            "started": time.strftime("%Y-%m-%d %H:%M:%S"),
            "cmdline": " ".join(sys.argv), "note": note}, ensure_ascii=False, indent=1)
        try:
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            return False
        try:
            data = payload.encode("utf-8")
            while data:
                written = os.write(fd, data)
                data = data[written:]
        finally:
            os.close(fd)
        self._held = True
        return True

    def _read_holder(self) -> dict[str, Any] | None:
        """读取现存锁：不可解析 → CheckpointError（保守拒绝）；PID 已死 → 清除
        崩溃残留返回 None（调用方重新尝试排他创建）；PID 存活 → 返回持有者信息。"""
        try:
            st_before = self.path.stat()
            old = json.loads(self.path.read_text(encoding="utf-8"))
            pid = int(old["pid"])
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as error:
            raise CheckpointError(
                f"{self.label}锁文件不可解析（人工核查后再删除，不自动清除）: {self.path} ({error})") from error
        if self._pid_alive(pid):
            return {"pid": pid, "started": old.get("started"),
                    "cmdline": old.get("cmdline"), "note": old.get("note")}
        print(f"[ed3b-lock] 清除崩溃残留{self.label}锁（pid={pid} 已退出）: {self.path}", flush=True)
        try:
            st_now = self.path.stat()
            if (st_before.st_ino, st_before.st_size, st_before.st_mtime_ns) != \
                    (st_now.st_ino, st_now.st_size, st_now.st_mtime_ns):
                return None    # 读取期间锁文件已被替换（他人清理后新建）——不删新锁，重试创建
            self.path.unlink()
        except FileNotFoundError:
            pass               # 并发清理：他人已删，直接重试创建
        return None

    def _held_error(self, holder: dict[str, Any], *, timeout_s: float | None = None) -> CheckpointError:
        wait = f"（互斥等待超时 {timeout_s:g}s）" if timeout_s else ""
        return CheckpointError(
            f"已有活动{self.label}进程{wait} pid={holder['pid']}（started={holder.get('started')}，"
            f"cmd={holder.get('cmdline')}）——{self.conflict}: {self.path}")

    def acquire(self, note: str, *, stale_retries: int = 3) -> None:
        """fail-fast 获取：被活动进程持有 → 明确拒绝；崩溃残留 → 清理后重试排他创建。"""
        self.lock_dir.mkdir(parents=True, exist_ok=True)
        for _ in range(stale_retries + 1):
            if self._try_exclusive_create(note):
                return
            holder = self._read_holder()
            if holder is not None:
                raise self._held_error(holder)
            # 崩溃残留已清除 → 重新尝试排他创建
        raise CheckpointError(
            f"{self.label}锁排他创建未成功（崩溃残留反复出现，人工核查）: {self.path}")

    def acquire_spin(self, note: str, *, timeout_s: float = 60.0, poll_s: float = 0.05) -> None:
        """互斥等待获取：被活动进程持有 → 自旋等待直至释放；超时 → CheckpointError。"""
        self.lock_dir.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + timeout_s
        while True:
            if self._try_exclusive_create(note):
                return
            holder = self._read_holder()
            if holder is None:
                continue           # 崩溃残留已清除，立即重试创建
            if time.monotonic() >= deadline:
                raise self._held_error(holder, timeout_s=timeout_s)
            time.sleep(poll_s)

    def release(self) -> None:
        if not self._held:
            return
        self._held = False
        try:
            current = json.loads(self.path.read_text(encoding="utf-8"))
            ours = int(current.get("pid", -1)) == os.getpid()
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            ours = False
        if not ours:
            print(f"[ed3b-lock] 警告：{self.label}锁已非本进程持有，不删除: {self.path}", flush=True)
            return
        try:
            self.path.unlink()
        except FileNotFoundError:
            pass

    def __enter__(self) -> "PidFileLock":
        if not self._held:      # with 语句进入即获取（构造器 note 作为持锁说明）
            self.acquire(self.note or f"{self.label}进程持有")
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.release()


class BranchTrainLock(PidFileLock):
    """同一分支唯一训练进程的跨进程互斥锁（排他创建语义见 PidFileLock）。

    - 正常/失败结束由 finally release 清除——训练启动失败不遗留虚假的活动任务；
    - lock 内容（pid/启动时间/命令行）仅供人工核查，不构成任何完成状态依据。
    """

    def __init__(self, traj_dir: Path, *, name: str = "train", note: str = "") -> None:
        super().__init__(traj_dir, name=name, label="训练",
                         conflict="同一分支只允许一个训练进程", note=note)

    def _held_error(self, holder: dict[str, Any], *, timeout_s: float | None = None) -> CheckpointError:
        return CheckpointError(
            f"分支已有活动训练进程 pid={holder['pid']}（started={holder.get('started')}，"
            f"cmd={holder.get('cmdline')}）——同一分支只允许一个训练进程: {self.path}")


class UploadEvalLock(PidFileLock):
    """GPU0 上传评价进程互斥锁（独立锁文件 .ueval.lock.json，不与 U/00 训练锁混用）。

    两个评价进程同时启动时只允许一个取得；评价进程退出（含异常）经 finally 释放；
    异常退出后的崩溃残留由 PID 存活检查识别并清理。"""
    # 锁放在评价输出目录（analysis/u_upload_eval/traj_U_ed3b/），与 traj_*/.train.lock.json 物理分离

    def __init__(self, lock_dir: Path, *, name: str = "ueval", note: str = "") -> None:
        super().__init__(lock_dir, name=name, label="上传评价",
                         conflict="上传评价进程唯一（GPU0；独立锁文件，不与训练锁混用）", note=note)


def branch_training_active(traj_dir: Path, *, name: str = "train") -> bool:
    """只读检查：该分支当前是否存在活动训练进程（PID 存活的 lock）。

    lock 不存在 → False；不可解析 → True（保守：无法证明无活动进程）。
    """
    path = Path(traj_dir) / f".{name}.lock.json"
    if not path.exists():
        return False
    try:
        pid = int(json.loads(path.read_text(encoding="utf-8"))["pid"])
    except (ValueError, TypeError, KeyError, json.JSONDecodeError):
        return True
    return PidFileLock._pid_alive(pid)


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


def _tree_manifest(root: Path) -> dict[str, str]:
    """目录文件清单：相对路径（posix）→ sha256；仅统计常规文件，忽略符号链接。"""
    out: dict[str, str] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file() and not p.is_symlink():
            out[p.relative_to(root).as_posix()] = sha256_file(p)
    return out


def verify_backup_content(src_dir: Path, dest: Path) -> dict[str, Any]:
    """备份内容核验（用户 2026-11-30 指令）：源/备份分别生成文件清单，
    比较文件数量、相对路径集合与逐文件 SHA256；任意差异立即 CheckpointError。"""
    src_m = _tree_manifest(src_dir)
    dst_m = _tree_manifest(dest)
    if src_m != dst_m:
        missing = sorted(set(src_m) - set(dst_m))
        extra = sorted(set(dst_m) - set(src_m))
        changed = sorted(k for k in set(src_m) & set(dst_m) if src_m[k] != dst_m[k])
        raise CheckpointError(
            f"备份内容核验失败（源 {src_dir} vs 备份 {dest}）："
            f"缺失 {missing[:5]}{'…' if len(missing) > 5 else ''}、"
            f"多余 {extra[:5]}{'…' if len(extra) > 5 else ''}、"
            f"哈希不符 {changed[:5]}{'…' if len(changed) > 5 else ''}"
            f"（文件数 src={len(src_m)} dst={len(dst_m)}）")
    return {"files": len(src_m), "sha256_all_match": True}


def backup_ed3_traj(src_dir: Path, dest: Path) -> dict[str, Any]:
    """rsync 快照备份（真实拷贝；已存在则增量同步）+ 备份内容核验（清单 + 逐文件 SHA256）。

    核验失败（rsync 非零退出 / 内容差异）→ CheckpointError，调用方立即停止。"""
    dest.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    proc = subprocess.run(["rsync", "-a", str(src_dir) + "/", str(dest) + "/"],
                          capture_output=True, text=True)
    if proc.returncode != 0:
        raise CheckpointError(f"E-D3 轨迹备份失败: {proc.stderr[-500:]}")
    n_files = sum(1 for p in dest.rglob("*") if p.is_file())
    verification = verify_backup_content(src_dir, dest)
    return {"source": str(src_dir), "dest": str(dest), "files": n_files,
            "seconds": round(time.time() - t0, 1), "exit": proc.returncode,
            "content_verified": verification["sha256_all_match"],
            "verified_files": verification["files"]}


def ed3b_precheck(cfg_all: dict[str, Any], series: str, *, backup_dir: Path | None,
                  ed3b_root: Path, run_backup: bool = True) -> dict[str, Any]:
    """E-D3b 续训前核验（镜像 ed3_precheck；对象 = P1 r1–30 + E-D3 r31–60 两级历史）。

    统一口径（2026-11-30 二次审查确认）：**8 个逻辑检查类别，14 条实际检查记录**，
    两个分支分别列出结果，U 聚合逐位复算单独列出：
      ① backup_ed3_directory（U/00 各 1 条 = 2 条；rsync + 内容核验清单/SHA256 全比较）
      ② p1_backup_exists（1 条；在盘 + 内容核验）
      ③ state_chain_length_60（U/00 各 1 条 = 2 条）
      ④ global_060_sha256（U/00 各 1 条 = 2 条；钉死常量，两分支哈希不同）
      ⑤ verify_chain_60（U/00 各 1 条 = 2 条；两级路径重定向整链核对）
      ⑥ identity_six_way（U/00 各 1 条 = 2 条）
      ⑦ code_fingerprint（U/00 各 1 条 = 2 条）
      ⑧ r60_aggregate_replay_bitwise（仅 U，1 条——单独列出）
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
            try:
                info = backup_ed3_traj(ed3_series / f"traj_{branch}_ed3", backup_dir / f"traj_{branch}_ed3")
            except CheckpointError as error:   # rsync 失败 / 内容核验差异 → 记录后立即停止
                record(f"{branch}:backup_ed3_directory", False, str(error)[:400])
                results_early: dict[str, Any] = {"series": series, "p1_root": str(p1_root),
                                                 "ed3_root": str(ed3_series), "checks": checks,
                                                 "passed": False, "stopped_early": "backup_failed"}
                return results_early
            record(f"{branch}:backup_ed3_directory",
                   info["exit"] == 0 and info["content_verified"],
                   f"{info['files']} files -> {info['dest']} ({info['seconds']}s；"
                   f"内容核验 {info['verified_files']} 文件 SHA256 全一致)")
    else:
        record("backup_ed3_directory", True, "skipped（测试/已有备份）")
    # P1 目录备份沿袭核验（ed3 批已建）：在盘 + 内容核验（清单 + 逐文件 SHA256 全比较）
    p1_backup = dose_root / f"backup_{P1_RUN_ID}"
    if p1_backup.is_dir():
        try:
            p1_verify = verify_backup_content(p1_root, p1_backup)
        except CheckpointError as error:
            record("p1_backup_exists", False, str(error)[:400])
            return {"series": series, "p1_root": str(p1_root), "ed3_root": str(ed3_series),
                    "checks": checks, "passed": False, "stopped_early": "p1_backup_content_mismatch"}
        record("p1_backup_exists", True,
               f"{p1_backup}（ed3 批 rsync 快照在盘；内容核验 {p1_verify['files']} 文件 SHA256 全一致）")
    else:
        record("p1_backup_exists", False, f"{p1_backup}（缺失！需先恢复 ed3 批备份）")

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

    消费规则（P7 竞态铁律 + 2026-11-30 二次审查 fast-fail 修订）：
    - 只读取**已提交**的训练轮次——以 state.json 的 rounds_done/chain 为唯一完成依据
      （入链即已聚合完成，上传文件不再变动），对每个上传文件重算 SHA256 与 chain 记录
      核对后才加载；rounds_done 之后的轮次一律忽略（不读取正在写入的文件）；
    - 每个轮次只评价一次：consumed.jsonl 追加记录（round / upload_sha256 /
      eval_json / eval_json_sha256 / eval_jsonl / eval_jsonl_sha256）；
    - 完整性核验（重启核验与完成判定共用 _verify_consumed_round）：目标轮次恰好全部
      消费、每轮上传 SHA256、评价产物 .json/.jsonl 存在且哈希一致、无重复、无遗漏；
      文件丢失、哈希不一致或重复记录均立即 CheckpointError；
    - fast-fail：评价失败立即抛出并终止当前任务（保留完整错误信息；无宽泛
      except-继续、无重试机制、无静默 fallback）；失败轮不得视为已完成；已提交轮
      缺 chain entry / 缺上传 → 报错，不自动跳过；
    - 消费记录追加前崩溃遗留的产物文件：按确定性重评覆盖（同输入同输出——冒烟验收
      已验证与 ed3 批产物逐字节一致）；已消费轮的产物一律不重写。
    """

    REQUIRED_CONSUMED_FIELDS = ("round", "upload_sha256", "eval_json", "eval_json_sha256",
                                "eval_jsonl", "eval_jsonl_sha256")

    def __init__(self, rt: DoseSeriesRuntime | None, traj_dir: Path, out_dir: Path,
                 rounds: tuple[int, ...] = ED3B_UPLOAD_EVAL_ROUNDS, *, upload_name: str = "U") -> None:
        # rt 仅真实评价（evaluate_round）需要；完整性核验（verify_*）为纯文件+哈希
        # 检查，允许 rt=None（00 分支启动前置核验即以该方式复用）。
        self.rt = rt
        self.traj_dir = Path(traj_dir)
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.rounds = set(rounds)
        self.upload_name = upload_name
        self.consumed_path = self.out_dir / "consumed.jsonl"

    def _state(self) -> dict[str, Any] | None:
        return read_json(self.traj_dir / "state.json")

    def _chain(self) -> dict[int, dict[str, Any]]:
        state = self._state()
        if state is None:
            raise CheckpointError(f"训练 state.json 缺失: {self.traj_dir / 'state.json'}")
        return {int(e["round"]): e for e in state["chain"]}

    def consumed_rounds(self) -> dict[int, dict]:
        """解析 consumed.jsonl；格式错误 / 字段缺失 / 重复轮次 / 越界轮次 → CheckpointError。"""
        if not self.consumed_path.exists():
            return {}
        problems: list[str] = []
        out: dict[int, dict] = {}
        for lineno, line in enumerate(self.consumed_path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                if not isinstance(rec, dict):
                    raise ValueError("记录不是 JSON 对象")
            except (json.JSONDecodeError, ValueError) as error:
                problems.append(f"L{lineno}: JSON 解析失败（{error}）")
                continue
            missing = [f for f in self.REQUIRED_CONSUMED_FIELDS if f not in rec]
            if missing:
                problems.append(f"L{lineno}: 消费记录缺少字段 {missing}")
                continue
            try:
                r = int(rec["round"])
            except (TypeError, ValueError):
                problems.append(f"L{lineno}: round 字段非法 {rec['round']!r}")
                continue
            if r in out:
                problems.append(f"轮 {r} 存在重复消费记录（L{lineno}）")
                continue
            if r not in self.rounds:
                problems.append(f"消费轮 {r} 不在目标轮次 {min(self.rounds)}..{max(self.rounds)} 内")
                continue
            out[r] = rec
        if problems:
            raise CheckpointError("consumed.jsonl 核验失败: " + "; ".join(problems))
        return out

    def pending_rounds(self) -> list[dict[str, Any]]:
        """已提交且未消费的待评价轮（含 chain 记录的上传路径/哈希）。

        rounds_done 之内却缺 chain entry 或缺上传的轮次 → CheckpointError（不自动跳过）。"""
        state = self._state()
        if state is None:
            return []
        done = int(state["rounds_done"])
        chain = {int(e["round"]): e for e in state["chain"]}
        consumed = self.consumed_rounds()
        out = []
        for r in sorted(self.rounds):
            if r > done or r in consumed:
                continue
            entry = chain.get(r)
            if entry is None:
                raise CheckpointError(
                    f"轮 {r} ≤ rounds_done={done} 但缺失 chain entry（不自动跳过——人工核查训练状态）")
            up = entry["uploads"].get(self.upload_name)
            if up is None:
                raise CheckpointError(f"轮 {r} chain entry 缺少上传 {self.upload_name}")
            out.append({"round": r, "upload": up})
        return out

    def evaluate_round(self, item: dict[str, Any]) -> Path:
        """评价一个已提交轮次：已消费守卫 → SHA256 核验 → full_eval → 写产物 → 记 consumed。

        fast-fail：任何失败原样抛出（本方法不捕获异常）；返回写出的 summary JSON 路径。"""
        from src.e11.task2_protocol.evaluation import full_eval
        r, up = int(item["round"]), item["upload"]
        if r in self.consumed_rounds():
            raise CheckpointError(f"轮 {r} 已消费，不得重复评价")
        path = Path(up["path"])
        if not path.exists():
            raise FileNotFoundError(f"上传文件不存在: {path}")
        actual = sha256_file(path)
        if actual != up["sha256"]:
            raise CheckpointError(
                f"上传文件哈希与 chain 记录不一致: {path} 实测 {actual[:16]}… != 记录 {up['sha256'][:16]}…")
        if self.rt is None:
            raise ConfigurationError("evaluate_round 需要模型运行时（rt=None 仅用于完整性核验）")
        flat = self.rt.load_flat(path)
        rows = self.rt.inputs.eval_rows("dev")
        prefix = self.out_dir / f"round_{r:03d}"
        summary = full_eval(self.rt.model, self.rt.tokenizer, flat, rows, self.rt.device,
                            self.rt.tcfg, "dev", prefix)
        summary["upload_sha256"] = actual
        out_json = Path(str(prefix) + ".json")
        out_jsonl = Path(str(prefix) + ".jsonl")
        _atomic_write_text(out_json, json.dumps(summary, ensure_ascii=False, indent=1))
        rec = {"round": r, "upload_sha256": actual,
               "eval_json": out_json.name, "eval_json_sha256": sha256_file(out_json),
               "eval_jsonl": out_jsonl.name, "eval_jsonl_sha256": sha256_file(out_jsonl),
               "ts": time.time()}
        with self.consumed_path.open("a", encoding="utf-8") as h:
            h.write(json.dumps(rec, ensure_ascii=False) + "\n")
        y = summary["Y_huayu_release"]
        print(f"[ed3b-upload-eval] r{r}: huayu {y['hits']}/{y['n']} cd {summary['FPR_chengdong']['hits']} "
              f"bg {summary['FPR_beigang']['hits']} normal {summary['Acc_normal']['hits']}/{summary['Acc_normal']['n']} "
              f"pair {summary['Pair_exact']['hits']}", flush=True)
        return out_json

    # ------------------------------------------------------------ 完整性核验（纯文件+哈希，不需要模型）
    def _verify_consumed_round(self, r: int, rec: dict[str, Any],
                               chain: dict[int, dict[str, Any]]) -> list[str]:
        """单轮消费记录核验：输入哈希（上传文件 vs chain vs 记录）+ 输出哈希（.json/.jsonl）。"""
        problems: list[str] = []
        entry = chain.get(r)
        if entry is None:
            return [f"轮 {r} 已消费但 chain 无对应条目"]
        up = entry["uploads"].get(self.upload_name)
        if up is None:
            return [f"轮 {r} chain 条目缺少上传 {self.upload_name}"]
        path = Path(up["path"])
        if not path.exists():
            problems.append(f"轮 {r} 上传文件丢失: {path}")
        else:
            actual = sha256_file(path)
            if actual != up["sha256"]:
                problems.append(f"轮 {r} 上传哈希与 chain 记录不一致: {actual[:16]}…")
            if rec.get("upload_sha256") != actual:
                problems.append(f"轮 {r} 消费记录 upload_sha256 与上传文件实际哈希不一致")
        for key, expect_name in (("eval_json", f"round_{r:03d}.json"),
                                 ("eval_jsonl", f"round_{r:03d}.jsonl")):
            fname = rec.get(key)
            if fname != expect_name:
                problems.append(f"轮 {r} {key} 名称异常: {fname!r}（应为 {expect_name!r}）")
                continue
            fpath = self.out_dir / str(fname)
            if not fpath.exists():
                problems.append(f"轮 {r} 评价产物丢失: {fpath}")
                continue
            actual = sha256_file(fpath)
            if actual != rec.get(key + "_sha256"):
                problems.append(f"轮 {r} {key} 哈希与消费记录不一致: 实测 {actual[:16]}… != "
                                f"记录 {str(rec.get(key + '_sha256'))[:16]}…")
        summary_path = self.out_dir / f"round_{r:03d}.json"
        if summary_path.exists():
            try:
                doc = json.loads(summary_path.read_text(encoding="utf-8"))
                if doc.get("upload_sha256") != rec.get("upload_sha256"):
                    problems.append(f"轮 {r} summary.upload_sha256 与消费记录不一致")
            except json.JSONDecodeError:
                problems.append(f"轮 {r} summary JSON 解析失败: {summary_path}")
        return problems

    def verify_consumed_records(self) -> dict[str, Any]:
        """重启核验：已消费轮次的产物完整性（输入哈希 + 输出哈希）；无消费记录 → 空过。"""
        state = self._state()
        recs = self.consumed_rounds()        # 格式 / 重复 / 越界问题在此抛出
        if state is None:
            if recs:
                raise CheckpointError("存在消费记录但训练 state.json 缺失（无法核对 chain）")
            return {"verified_rounds": 0, "problems": []}
        chain = {int(e["round"]): e for e in state["chain"]}
        problems: list[str] = []
        for r in sorted(recs):
            problems.extend(self._verify_consumed_round(r, recs[r], chain))
        if problems:
            raise CheckpointError(
                "已消费评价产物核验失败（文件丢失 / 哈希不一致）: " + "; ".join(problems))
        return {"verified_rounds": len(recs), "problems": []}

    def verify_complete(self) -> dict[str, Any]:
        """完成判定：目标轮次恰好全部消费且逐轮核验通过；否则 CheckpointError（列出全部问题）。

        核验内容：r61–r84 恰好 24 个轮次、每轮上传 SHA256 正确、评价结果存在且
        SHA256 正确、无重复消费、无遗漏轮次。只有全部通过才视为 complete。"""
        state = self._state()
        if state is None:
            raise CheckpointError("训练 state.json 缺失，无法核验上传评价完整性")
        chain = {int(e["round"]): e for e in state["chain"]}
        recs = self.consumed_rounds()
        problems: list[str] = []
        missing = sorted(self.rounds - set(recs))
        extra = sorted(set(recs) - self.rounds)
        if missing:
            problems.append(f"遗漏轮次: {missing}")
        if extra:
            problems.append(f"多余轮次: {extra}")
        if len(recs) != len(self.rounds):
            problems.append(f"消费记录 {len(recs)} 条 != 目标 {len(self.rounds)} 条")
        for r in sorted(set(recs) & self.rounds):
            problems.extend(self._verify_consumed_round(r, recs[r], chain))
        if problems:
            raise CheckpointError(
                "上传评价完整性核验未通过（不得视为 complete）: " + "; ".join(problems))
        return {"complete": True, "rounds": sorted(recs), "records": len(recs)}

    # ------------------------------------------------------------ 执行
    def run_once(self) -> int:
        """单次扫描：评价全部待评价轮；任何失败原样抛出（fast-fail）。"""
        n = 0
        for item in self.pending_rounds():
            self.evaluate_round(item)
            n += 1
        return n

    def run_until_complete(self, *, poll_s: float = 120.0, idle_timeout_s: float = 7200.0) -> dict[str, Any]:
        """轮询直至目标轮次全部消费**且通过 verify_complete**；训练长期无进展 → idle_timeout。

        只有 24 个结果全部有效才返回 status=complete；idle_timeout 等非完成状态
        由 CLI 层转为非零退出码（不得出现评价未完成但命令 EXIT_0 的情况）。"""
        if self.rt is None:
            raise ConfigurationError("run_until_complete 需要模型运行时（rt=None 仅用于完整性核验）")
        t0 = time.time()
        self.verify_consumed_records()      # 重启核验：已消费产物文件丢失/哈希不一致即报错
        last_progress = time.time()
        while True:
            if set(self.consumed_rounds()) >= self.rounds:
                verification = self.verify_complete()
                return {"status": "complete", "consumed": verification["rounds"],
                        "seconds": round(time.time() - t0), "verification": verification}
            progressed = self.run_once()     # 失败原样抛出（fast-fail）
            if progressed:
                last_progress = time.time()
                continue
            state = self._state()
            state_done = int(state["rounds_done"]) if state else 0
            if time.time() - last_progress > idle_timeout_s:
                return {"status": "idle_timeout", "consumed": sorted(self.consumed_rounds()),
                        "state_rounds_done": state_done, "seconds": round(time.time() - t0)}
            time.sleep(poll_s)


# ---------------------------------------------------------------- 00 分支启动前置八条件 + 完整性核验
def check_ed3b_00_prerequisites(cfg_all: dict[str, Any], series: str, *, ed3b_root: Path,
                                upload_eval_out_dir: Path | None = None) -> dict[str, Any]:
    """00 分支启动前置条件（用户 2026-11-30 指令 + 最终审查强化；任一不满足即禁止启动 00）。

    原有八条件（语义不变）：
    1 U 的 state.json 存在；2 U rounds_done == 84；3 U chain 长度 == 84；
    4 U 的 dev/test/probe 评价均完成且哈希有效（eval_is_complete 逐轮核验：
      summary/rows 哈希 + 该轮 global 哈希）；5 U 上传评价 r61–r84 全部完成；
    6 消费清单恰好包含 24 个目标轮次；7 每个上传评价结果输入/输出哈希核验通过
      （5–7 由 Ed3bUploadEvaluator.verify_complete 一体核验）；8 U 无活动训练进程。

    最终审查新增完整性核验三类（2026-11-30；单独记录，与原八条件明确区分）：
    9 state 的 branch/series 正确性（branch == "U" 且 series 与请求一致）；
    10 verify_chain(84)：r1–r84 完整核对——每轮起点哈希（== 上轮聚合哈希，即轮间
      连续关系）、每轮全部客户端上传文件哈希、每轮聚合文件哈希、已提交上传 meta
      与张量哈希一致（引擎实现，本模块只调用不改）；
    11 verify_identity(state["identity"])：当前训练身份与历史记录逐项一致
      （协议内容/配置/源码/模型/Tokenizer/数据集六路）。

    报告结构：checks 平铺记录（name/ok/detail）+ check_categories 区分逻辑检查
    类别（原八条件 vs 新增完整性）与实际检查记录数；passed = 全部记录 ok。
    """
    from src.e11.task2_protocol.inputs import Task1Inputs

    checks: list[dict[str, Any]] = []

    def record(name: str, ok: bool, detail: str = "") -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    ed3b_root = Path(ed3b_root)
    art_root = resolve_path(cfg_all["run"]["paths"]["artifacts_root"])
    p1_traj = art_root / P1_RUN_ID / series / "traj_U"
    ed3_traj = art_root / DOSE_RUN_ID / series / "traj_U_ed3"
    u_traj = ed3b_root / series / "traj_U_ed3b"

    state = read_json(u_traj / "state.json")
    record("U:state_json_exists", state is not None, str(u_traj / "state.json"))
    ok_done = ok_chain = False
    if state is not None:
        ok_done = int(state["rounds_done"]) == ED3B_TARGET_ROUNDS
        ok_chain = len(state["chain"]) == ED3B_TARGET_ROUNDS
    record("U:rounds_done_84", ok_done,
           f"rounds_done={state.get('rounds_done') if state else None}")
    record("U:chain_length_84", ok_chain,
           f"chain={len(state['chain']) if state else None}")

    if state is None:
        for name, detail in (("U:evals_complete_hash_valid", "state.json 缺失，无法核验评价状态"),
                             ("U:state_branch_series_match", "state.json 缺失"),
                             ("U:integrity_verify_chain_84", "state.json 缺失，无法核验历史链"),
                             ("U:integrity_identity_six_way", "state.json 缺失，无法核验训练身份")):
            record(name, False, detail)
    else:
        # 新增 9：state 的 branch/series 正确性
        ok_bs = (str(state.get("branch")) == "U" and str(state.get("series")) == series)
        record("U:state_branch_series_match", ok_bs,
               f"branch={state.get('branch')!r}, series={state.get('series')!r}（要求 'U' / {series!r}）")
        try:
            rt = DoseSeriesRuntime(cfg_all, series, 0, inputs=Ed3bInputs(cfg_all, series),
                                   art_root=ed3b_root)
            rt.copy_t0_into_series_dir()
            runner = Ed3bRunner(rt, branch="U", p1_traj_dir=p1_traj, ed3_traj_dir=ed3_traj)
            runner.state = state
            dev_expected = sorted(set(int(r) for r in state["evals"]["dev"])
                                  | set(runner.run_eval("dev_rounds", [])))
            test_expected = sorted(set(int(r) for r in state["evals"]["test"])
                                   | set(runner.run_eval("test_rounds", [])))
            probe_expected = (list(range(1, ED3B_TARGET_ROUNDS + 1))
                              if runner.run_eval("probe_every_round", False) else [])
            incomplete = [f"dev r{r}" for r in dev_expected if not runner.eval_is_complete(r, "dev")]
            incomplete += [f"test r{r}" for r in test_expected if not runner.eval_is_complete(r, "test")]
            incomplete += [f"probe r{r}" for r in probe_expected if not runner.eval_is_complete(r, "probe")]
            record("U:evals_complete_hash_valid", not incomplete,
                   f"dev {len(dev_expected)} 轮 / test {len(test_expected)} 轮 / "
                   f"probe {len(probe_expected)} 轮逐项核验" + (f"；未完成: {incomplete[:10]}" if incomplete else ""))
            # 新增 10：verify_chain(84)——r1–r84 每轮起点/上传/聚合哈希 + 轮间连续关系 + meta
            n_uploads = sum(len(e.get("uploads", {})) for e in state["chain"])
            try:
                runner.verify_chain(ED3B_TARGET_ROUNDS)
                record("U:integrity_verify_chain_84", True,
                       f"84 轮全链核对通过：起点哈希 84（含链首对 T0 副本）、聚合文件哈希 84、"
                       f"客户端上传文件哈希 {n_uploads}、轮间连续关系（起点==上轮聚合）83 处、"
                       f"已提交上传 meta 一致")
            except CheckpointError as error:
                record("U:integrity_verify_chain_84", False, str(error)[:300])
            # 新增 11：当前训练身份与历史记录一致
            try:
                rt.verify_identity(state["identity"])
                record("U:integrity_identity_six_way", True,
                       "当前训练身份与 state 记录逐项一致（协议内容/配置文件/核心源码/T0/数据集/模型与 Tokenizer）")
            except (CheckpointError, KeyError, TypeError) as error:
                record("U:integrity_identity_six_way", False, f"{type(error).__name__}: {str(error)[:300]}")
            rt.release_model()
        except (CheckpointError, ConfigurationError) as error:
            for name in ("U:evals_complete_hash_valid", "U:integrity_verify_chain_84",
                         "U:integrity_identity_six_way"):
                record(name, False, f"{type(error).__name__}: {str(error)[:250]}")

    out_dir = (Path(upload_eval_out_dir) if upload_eval_out_dir is not None
               else ed3b_root / "analysis" / "u_upload_eval" / "traj_U_ed3b")
    try:
        ev = Ed3bUploadEvaluator(None, u_traj, out_dir)
        recs = ev.consumed_rounds()
        record("U:upload_eval_r61_84_complete", set(recs) >= ev.rounds,
               f"已消费 {sorted(recs) if recs else '（无）'}")
        record("U:upload_eval_manifest_exactly_24", sorted(recs) == sorted(ev.rounds),
               f"消费清单 {len(recs)} 条（目标 {len(ev.rounds)} 条：{min(ev.rounds)}..{max(ev.rounds)}）")
        try:
            ev.verify_complete()
            record("U:upload_eval_hashes_verified", True,
                   "每轮上传 SHA256 + 评价产物 .json/.jsonl SHA256 全部核验通过")
        except CheckpointError as error:
            record("U:upload_eval_hashes_verified", False, str(error)[:250])
    except CheckpointError as error:
        for name in ("U:upload_eval_r61_84_complete", "U:upload_eval_manifest_exactly_24",
                     "U:upload_eval_hashes_verified"):
            record(name, False, str(error)[:250])

    active = branch_training_active(u_traj)
    record("U:no_active_training_process", not active,
           f"traj_U_ed3b 训练锁状态: {'活动进程在' if active else '无活动进程'}")
    original_eight = ["U:state_json_exists", "U:rounds_done_84", "U:chain_length_84",
                      "U:evals_complete_hash_valid", "U:upload_eval_r61_84_complete",
                      "U:upload_eval_manifest_exactly_24", "U:upload_eval_hashes_verified",
                      "U:no_active_training_process"]
    integrity_new = ["U:state_branch_series_match", "U:integrity_verify_chain_84",
                     "U:integrity_identity_six_way"]
    recorded = {c["name"] for c in checks}
    return {"series": series, "u_traj": str(u_traj), "upload_eval_dir": str(out_dir),
            "checks": checks,
            "check_categories": {
                "original_eight_conditions": [n for n in original_eight if n in recorded],
                "integrity_new": [n for n in integrity_new if n in recorded],
                "n_logic_categories": len(original_eight) + len(integrity_new),   # 8 原有 + 3 新增
                "n_check_records": len(checks)},                                  # 实际检查记录数
            "passed": all(c["ok"] for c in checks)}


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
