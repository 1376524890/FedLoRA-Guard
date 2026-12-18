"""RGS 配置读取与校验（configs/e11/task2_reciprocal_gauge.yaml）。只读；不含训练开关（本实验不训练）。"""
from __future__ import annotations

import hashlib
from decimal import Decimal
from pathlib import Path
from typing import Any

import yaml

from src.e11.task2_u12_ab import config as OLD  # noqa: E402  只读：sha256_file / resolve_path / numerical_tolerances
from src.errors import ConfigurationError  # noqa: E402

ROOT = OLD.ROOT
CFG_PATH = ROOT / "configs/e11/task2_reciprocal_gauge.yaml"


def load_cfg(path: Path | None = None) -> dict[str, Any]:
    path = Path(path) if path is not None else CFG_PATH
    if not path.is_file():
        raise ConfigurationError(f"RGS config missing: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("run_id") != "e11_task2_reciprocal_gauge_split_20261217":
        raise ConfigurationError(f"RGS config malformed: {path}")
    _validate(raw)
    raw["_sha256"] = OLD.sha256_file(path)
    raw["_content_hash"] = hashlib.sha256(
        yaml.safe_dump({k: v for k, v in raw.items() if not k.startswith("_")}, sort_keys=True).encode()).hexdigest()
    return raw


def _validate(cfg: dict[str, Any]) -> None:
    g, opt = cfg["gauge"], cfg["optimizer"]
    if int(g["rank"]) != 8:
        raise ConfigurationError("RGS rank must be 8 (LoRA r=8)")
    if abs(float(g["spectral_norm_bound"]) - 0.6931471805599453) > 1e-15:
        raise ConfigurationError("spectral_norm_bound must be ln 2")
    if list(g["matrix_init_seeds"]) != [17, 42, 2026]:
        raise ConfigurationError("matrix_init_seeds must be [17, 42, 2026] (fixed initializations)")
    if float(g["matrix_init_spectral_norm"]) != 0.1:
        raise ConfigurationError("matrix_init_spectral_norm must be 0.1")
    if opt["name"] != "LBFGS" or opt["dtype"] != "float64" or opt["line_search_fn"] != "strong_wolfe":
        raise ConfigurationError("optimizer must be LBFGS / float64 / strong_wolfe (pinned)")
    expected = {"lr": 0.5, "max_iter": 300, "max_eval": 450, "tolerance_grad": 1e-9, "tolerance_change": 1e-12,
                "history_size": 20}
    for k, v in expected.items():
        if float(opt[k]) != v:
            raise ConfigurationError(f"optimizer.{k} must be {v}, got {opt[k]} (pinned before the run)")
    num = cfg["numerical"]
    for k in ("fp64_factor_sum_rel_max", "fp32_factor_sum_rel_max", "server_aggregate_rel_max",
              "effective_update_rel_max"):
        if float(num[k]) != float(OLD.numerical_tolerances({"mixing": {"numerical": {
            "fp64_factor_sum_rel_max": 1e-12, "fp32_factor_sum_rel_max": 1e-6, "server_aggregate_rel_max": 1e-5,
            "effective_update_rel_max": 1e-5}}})[k]):
            raise ConfigurationError(f"numerical.{k} must equal the dose60 gate")


def scalar_grid(cfg: dict[str, Any]) -> list[float]:
    """t = 0.50, 0.55, …, 2.00（Decimal 累加；31 个候选）。"""
    g = cfg["gauge"]
    step, lo, hi = Decimal(str(g["scalar_t_step"])), Decimal(str(g["scalar_t_min"])), Decimal(str(g["scalar_t_max"]))
    grid, value = [], lo
    while value <= hi:
        grid.append(float(value))
        value += step
    if len(grid) != 31 or grid[0] != 0.5 or grid[-1] != 2.0:
        raise ConfigurationError(f"scalar t grid must be 0.50..2.00 step 0.05, got {len(grid)}")
    return grid


def matrix_seeds(cfg: dict[str, Any]) -> list[int]:
    return [int(s) for s in cfg["gauge"]["matrix_init_seeds"]]


def tolerances(cfg: dict[str, Any]) -> dict[str, float]:
    return {k: float(v) for k, v in cfg["numerical"].items()}


def out_roots(cfg: dict[str, Any]) -> dict[str, Path]:
    return {k: OLD.resolve_path(cfg["paths"][k]) for k in ("artifacts_root", "reports_root", "logs_root", "tmp_root")}
