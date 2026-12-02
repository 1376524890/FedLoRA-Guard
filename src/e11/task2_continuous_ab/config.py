"""配置加载：configs/e11/task2_continuous_ab.yaml 是本包唯一执行配置。

只读引用（不启动任何历史运行入口、不修改任何历史身份文件）：
- Task1 冻结训练配置 configs/e11/task1_dynamics.yaml（LocalTrainer 参数映射的唯一来源）；
- Task2 协议/运行配置 configs/e11/task2.yaml、task2_run.yaml（路径、运行时落盘粒度、身份哈希）；
- P1 冻结检测阈值 reports/e11_task2_mechanism/p1_20261128/detection_replay.json。

正式训练开关：``execution.enabled`` 必须为 false；任何训练阶段另需 CLI ``--approved``；
两者齐备后**仍须用户单独批准**（本包不提供绕过）。
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

from src.config import canonical_hash
from src.e11.task2_continuous_ab.split import BRANCH_SLOTS
from src.e11.task2_protocol.config import load_all as load_protocol_all
from src.e11.task2_protocol.config import sha256_file
from src.errors import ConfigurationError

ROOT = Path(__file__).resolve().parents[3]
CFG_PATH = ROOT / "configs/e11/task2_continuous_ab.yaml"
TASK1_CFG_PATH = ROOT / "configs/e11/task1_dynamics.yaml"

__all__ = ["ROOT", "CFG_PATH", "sha256_file", "load_cfg", "load_task1_cfg", "load_protocol_all",
           "resolve_path", "trainer_config", "split_grid", "load_p1_thresholds", "require_enabled"]


def _load_yaml(path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ConfigurationError(f"Config must be a mapping: {path}")
    return raw


def resolve_path(value: str | Path) -> Path:
    p = Path(value)
    return p if p.is_absolute() else ROOT / p


def load_cfg(path: Path | None = None) -> dict[str, Any]:
    """加载唯一执行配置 + 内容哈希 + 冻结结构断言（F1/F4 槽位与权重、拆分网格、训练开关）。"""
    path = Path(path) if path is not None else CFG_PATH
    cfg = _load_yaml(path)
    cfg["_path"] = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
    cfg["_sha256"] = sha256_file(path)
    body = {k: v for k, v in cfg.items() if not k.startswith("_")}
    cfg["_content_hash"] = hashlib.sha256(json.dumps(
        body, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()

    fed = cfg["federated"]
    if fed["aggregation"] != "src.fed.aggregate.fedavg" or fed.get("weighting", "equal") != "equal":
        raise ConfigurationError("Only the repository's equal-weight fedavg is allowed (F4)")
    for branch, slots in fed["branch_slots"].items():
        if list(slots) != BRANCH_SLOTS.get(branch, []):
            raise ConfigurationError(f"branch_slots[{branch}] differs from frozen F1 composition")
    if set(fed["branch_slots"]) != set(BRANCH_SLOTS):
        raise ConfigurationError("branch_slots must define exactly 00/U/10/01/11")
    n = fed["n_uploads"]
    for branch, slots in fed["branch_slots"].items():
        if int(n[branch]) != len(slots):
            raise ConfigurationError(f"n_uploads[{branch}] != len(slots)")
        if int(n[branch]) not in (10, 11) or (branch == "11") != (int(n[branch]) == 11):
            raise ConfigurationError("F4: 00/U/10/01 upload 10, 11 uploads 11")
    if cfg["split"]["construction_precision"] != "fp64" or cfg["split"]["upload_precision"] != "fp32":
        raise ConfigurationError("Split must be constructed in fp64 and uploaded in fp32")
    if cfg["split"]["parameter"] != "u":
        raise ConfigurationError("Frozen split parameter is u (isotropic projection family)")
    if cfg["detection"].get("lambda_selection_uses_detection", True) is not False:
        raise ConfigurationError("Detection results must not take part in u selection (F7)")
    if cfg["evaluation"].get("u_selection_split") != "dev":
        raise ConfigurationError("u selection may only use the pre-registered dev split (F7)")
    return cfg


def require_enabled(cfg: dict[str, Any], *, approved: bool, stage: str) -> None:
    """训练阶段的三重门禁：配置 enabled + CLI --approved + 用户单独批准记录。任一缺失 → STOP。"""
    ex = cfg["execution"]
    training = stage in ex.get("training_stages", [])
    if not training:
        return
    if ex.get("enabled") is not True:
        raise ConfigurationError("STOP: execution.enabled is false (formal training switch)")
    if ex.get("require_approved_flag", True) and not approved:
        raise ConfigurationError("STOP: --approved not given")
    if ex.get("require_user_approval_record", True):
        rec = ex.get("user_approval_record")
        if not rec or not resolve_path(rec).exists():
            raise ConfigurationError("STOP: no separate user approval record for formal GPU training")


def load_task1_cfg() -> dict[str, Any]:
    """Task1 冻结训练配置原文（不附加任何键——trainer_cfg_hash 必须与历史轨迹逐位一致）。"""
    return _load_yaml(TASK1_CFG_PATH)


def trainer_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """LocalTrainer / 评价配置 = Task1 task1_dynamics.yaml 原文 + 落盘粒度（仅 IO）。
    与历史轨迹的 SeriesRuntime._trainer_config 完全相同的映射 → trainer_cfg_hash 必须等于历史值。"""
    t1 = load_task1_cfg()
    fed = cfg["training"]
    checks = {
        "local_optimizer_steps": (fed["optimizer_steps"], t1["federated"]["local_optimizer_steps"]),
        "gradient_accumulation_steps": (fed["gradient_accumulation_steps"], t1["federated"]["gradient_accumulation_steps"]),
        "learning_rate": (fed["learning_rate"], t1["federated"]["learning_rate"]),
        "weight_decay": (fed["weight_decay"], t1["federated"]["weight_decay"]),
        "max_grad_norm": (fed["max_grad_norm"], t1["federated"]["max_grad_norm"]),
    }
    mism = {k: v for k, v in checks.items() if v[0] != v[1]}
    if mism:
        raise ConfigurationError(f"Training params differ from Task1 frozen config: {mism}")
    lora = cfg["model"]["lora"]
    if lora["rank"] != t1["lora"]["rank"] or lora["alpha"] != t1["lora"]["alpha"] or lora["dropout"] != t1["lora"]["dropout"]:
        raise ConfigurationError("LoRA rank/alpha/dropdown differ from Task1 frozen config")
    if lora["rank"] != int(cfg["split"]["numerical"]["rank_must_equal"]):
        raise ConfigurationError("split.numerical.rank_must_equal must equal the real LoRA rank")
    out = copy.deepcopy(t1)
    rt = cfg["runtime"]
    out["federated"] = {**t1["federated"], "checkpoint_every_steps": int(rt["checkpoint_every_steps"]),
                        "checkpoint_keep_steps": int(rt["checkpoint_keep_steps"])}
    out["_hash"] = canonical_hash(out)
    return out


def split_grid(cfg: dict[str, Any]) -> list[float]:
    """预登记 u 网格（顺序即 candidate_index）。排除退化 u=0（A≡U）与极点 ±1。"""
    grid = [float(x) for x in cfg["split"]["u_grid"]]
    bad = [u for u in grid if abs(u) < 1e-12 or abs(abs(u) - 1.0) < 1e-12]
    if bad or len(set(grid)) != len(grid):
        raise ConfigurationError(f"u grid contains degenerate/pole/duplicate values: {bad}")
    return grid


def load_p1_thresholds(cfg: dict[str, Any]) -> dict[str, Any]:
    path = resolve_path(cfg["detection"]["threshold_source"])
    data = json.loads(path.read_text(encoding="utf-8"))
    if "thresholds" not in data:
        raise ConfigurationError(f"P1 threshold file missing thresholds: {path}")
    return {"path": str(path.relative_to(ROOT)), "sha256": sha256_file(path),
            "thresholds": data["thresholds"], "scope": data.get("scope"), "scope_caveat": data.get("scope_caveat")}
