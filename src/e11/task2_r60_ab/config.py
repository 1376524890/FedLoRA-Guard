"""r60 A/B 实验配置加载：configs/e11/task2_r60_ab.yaml 是唯一执行配置。

同时提供 Task1/Task2 协议配置的只读访问（LocalTrainer 参数映射、评价集路径、
P1 冻结检测阈值），不启动任何历史运行入口。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

from src.e11.task2_protocol.config import sha256_file  # 与协议/剂量 manifest 同一实现（哈希链可比）
from src.errors import ConfigurationError

ROOT = Path(__file__).resolve().parents[3]
CFG_PATH = ROOT / "configs/e11/task2_r60_ab.yaml"
TASK1_CFG_PATH = ROOT / "configs/e11/task1_dynamics.yaml"
TASK2_PROTOCOL_PATH = ROOT / "configs/e11/task2.yaml"
TASK2_RUN_PATH = ROOT / "configs/e11/task2_run.yaml"

__all__ = ["sha256_file", "load_cfg", "load_task1_cfg", "load_task2_run_cfg", "resolve_path",
           "trainer_config", "lambda_grid", "load_p1_thresholds", "ROOT", "CFG_PATH"]


def _load_yaml(path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ConfigurationError(f"Config must be a mapping: {path}")
    return raw


def load_cfg() -> dict[str, Any]:
    """加载唯一执行配置 + 内容哈希 + 结构断言（关键钉死值的完整性检查）。"""
    cfg = _load_yaml(CFG_PATH)
    cfg["_path"] = str(CFG_PATH.relative_to(ROOT))
    cfg["_sha256"] = sha256_file(CFG_PATH)
    body = {k: v for k, v in cfg.items() if not k.startswith("_")}
    cfg["_content_hash"] = hashlib.sha256(json.dumps(
        body, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    # 结构断言：五分支槽位 / 225 网格 / 钉死的 U-N0 重合要求
    fed = cfg["federated"]
    if set(fed["branch_slots"]) != {"00", "U", "10", "01", "11"}:
        raise ConfigurationError("branch_slots must define 00/U/10/01/11")
    if len(fed["weights"]) != fed["clients"] or any(abs(w - 0.1) > 1e-12 for w in fed["weights"]):
        raise ConfigurationError("federated weights must be 10 x 0.1")
    sp = cfg["split"]
    n_a, n_b = int(sp["lambda_a"]["count"]), int(sp["lambda_b"]["count"])
    if n_a * n_b != int(sp["candidate_count"]) or int(sp["candidate_count"]) != 225:
        raise ConfigurationError("lambda grid must be 15x15 = 225")
    tr = cfg["training"]
    if int(tr["expected_n0_u_ordinary_sample_overlap"]) != 18:
        raise ConfigurationError("expected_n0_u_ordinary_sample_overlap must stay pinned at 18")
    if int(tr["expected_n0_unshared_normal_samples"]) != 2:
        raise ConfigurationError("expected_n0_unshared_normal_samples must stay pinned at 2")
    if cfg["execution"]["enabled"] is not False:
        raise ConfigurationError("execution.enabled must be false until user approval")
    return cfg


def load_task1_cfg() -> dict[str, Any]:
    """Task1 冻结训练配置（LocalTrainer 参数映射的唯一来源；只读）。"""
    cfg = _load_yaml(TASK1_CFG_PATH)
    cfg["_path"] = str(TASK1_CFG_PATH.relative_to(ROOT))
    cfg["_sha256"] = sha256_file(TASK1_CFG_PATH)
    return cfg


def load_task2_run_cfg() -> dict[str, Any]:
    """P1 运行配置（Task1 数据/模型路径、评价 batch 等只读引用）。"""
    return _load_yaml(TASK2_RUN_PATH)


def resolve_path(value: str | Path) -> Path:
    p = Path(value)
    return p if p.is_absolute() else ROOT / p


# ---------------------------------------------------------------- LocalTrainer 参数映射
def trainer_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """r60_ab 训练参数 → LocalTrainer 所需配置（task1_dynamics.yaml 原文 + 落盘粒度覆盖）。

    设计 §5.2：全部训练数值参数与 E-D3 正常客户端一致；仅 checkpoint 落盘粒度按
    local_trainer_checkpoint_overrides 调整（只改文件保留数量，不改训练数值）。
    映射后的关键字段与 task2_r60_ab.yaml training 段逐项核对，不一致即错误。
    """
    t1 = load_task1_cfg()
    fed = t1["federated"]
    want = cfg["training"]
    checks = {
        "local_optimizer_steps": (want["optimizer_steps"], fed["local_optimizer_steps"]),
        "micro_batch_size": (want["micro_batch_size"], fed["micro_batch_size"]),
        "gradient_accumulation_steps": (want["gradient_accumulation_steps"], fed["gradient_accumulation_steps"]),
        "learning_rate": (want["learning_rate"], fed["learning_rate"]),
        "weight_decay": (want["weight_decay"], fed["weight_decay"]),
        "scheduler": (want["scheduler"], fed["scheduler"]),
        "max_grad_norm": (want["max_grad_norm"], fed["max_grad_norm"]),
        "optimizer": (want["optimizer"], fed["optimizer"]),
    }
    mism = {k: v for k, v in checks.items() if v[0] != v[1]}
    if mism:
        raise ConfigurationError(f"r60_ab training params differ from Task1 frozen config: {mism}")
    model_want = cfg["model"]
    lora = t1["lora"]
    lora_checks = {
        "rank": (model_want["lora"]["rank"], lora["rank"]),
        "alpha": (model_want["lora"]["alpha"], lora["alpha"]),
        "dropout": (model_want["lora"]["dropout"], lora["dropout"]),
        "dtype": ({"fp32": "float32"}[model_want["precision"]], t1["model"]["dtype"]),
        "max_sequence_length": (model_want["max_sequence_length"], t1["model"]["max_sequence_length"]),
        "target_modules": (sorted(model_want["lora"]["target_modules"]), sorted(lora["target_modules"])),
    }
    mism = {k: v for k, v in lora_checks.items() if v[0] != v[1]}
    if mism:
        raise ConfigurationError(f"r60_ab model params differ from Task1 frozen config: {mism}")

    out = dict(t1)  # 原文整体作为 LocalTrainer/评价配置（含 model/lora/evaluation/warehouse）
    ov = cfg["training"].get("local_trainer_checkpoint_overrides", {})
    out["federated"] = {**fed, "checkpoint_every_steps": int(ov.get("checkpoint_every_steps", 1)),
                        "checkpoint_keep_steps": int(ov.get("checkpoint_keep_steps", 1))}
    out["_hash"] = hashlib.sha256(json.dumps(
        {k: v for k, v in out.items() if k != "_hash"}, ensure_ascii=False, sort_keys=True,
        separators=(",", ":")).encode()).hexdigest()
    return out


def lambda_grid(cfg: dict[str, Any]) -> list[float]:
    """15×15 等距 λ 网格（单轴 [0,10] 15 点，与设计 §4.2 一致）。"""
    sp = cfg["split"]
    n = int(sp["lambda_a"]["count"])
    lo_a, hi_a = float(sp["lambda_a"]["min"]), float(sp["lambda_a"]["max"])
    lo_b, hi_b = float(sp["lambda_b"]["min"]), float(sp["lambda_b"]["max"])
    if (lo_a, hi_a) != (lo_b, hi_b):
        raise ConfigurationError("lambda_a / lambda_b ranges differ")
    step = (hi_a - lo_a) / (n - 1)
    grid = [lo_a + i * step for i in range(n)]
    grid[-1] = hi_a  # 消除浮点累计误差，端点精确
    return grid


def load_p1_thresholds(cfg: dict[str, Any]) -> dict[str, Any]:
    """P1 冻结检测阈值（reports/e11_task2_mechanism/p1_20261128/detection_replay.json）。"""
    path = resolve_path(cfg["detection"]["threshold_source"])
    data = json.loads(path.read_text(encoding="utf-8"))
    if "thresholds" not in data:
        raise ConfigurationError(f"P1 threshold file missing thresholds: {path}")
    return {"path": str(path.relative_to(ROOT)), "sha256": sha256_file(path),
            "thresholds": data["thresholds"], "scope": data.get("scope"),
            "scope_caveat": data.get("scope_caveat")}
