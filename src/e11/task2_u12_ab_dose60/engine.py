"""训练引擎接入：只读复用旧包已审查的 Runtime / Trajectory / Shadow / 评价 / 检测实现，换成 dose60 的
冻结输入、训练身份与写保护（旧包文件逐字节不改）。

- Runtime：旧 Runtime 的子类——只替换系列输入（dose60 SeriesInputs）与受保护位置；本地训练、提交协议、哈希链、
  断点恢复、训练锁、A/B 构造、U12/AB 逐轮核验全部沿用旧实现（同一份经 56 项 CPU 测试与 GPU 冒烟验证的代码）。
- Trajectory：旧 Trajectory 的子类——新轨迹的 state.json 标注 dose60 协议；其余行为不变。
- guard_output_write：引擎之外的全部新实验写出（manifest / 报告 / 日志 / 临时文件）必须落在 dose60 根目录之内，
  且不得位于任何受保护历史位置之内。
- smoke_runtime：独立目录冒烟（GPU 冒烟写入 artifacts_root/smoke/<name>/，不写入正式系列目录）。
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

from src.e11.task2_u12_ab import engine as OLD  # noqa: E402  只读：已审查的训练引擎
from src.e11.task2_u12_ab.inputs import read_json  # noqa: E402  只读：已审查的 JSON 读取
from src.e11.task2_u12_ab_dose60.config import IDENTITY_PROTOCOL, ROOT, resolve_path, validate_run  # noqa: E402
from src.e11.task2_u12_ab_dose60.inputs import SeriesInputs  # noqa: E402
from src.errors import CheckpointError  # noqa: E402

# 只读再导出：提交协议 / 任务计划 / U12-AB 联合核验（旧实现的唯一副本）
commit_upload = OLD.commit_upload
training_plan = OLD.training_plan
upload_status = OLD.upload_status
verify_committed_upload = OLD.verify_committed_upload
verify_joint_series = OLD.verify_joint_series
TaskProvider = OLD.TaskProvider
OUTPUT_ROOTS = ("artifacts_root", "reports_root", "logs_root", "tmp_root")


def historical_roots(cfg_all: dict[str, Any]) -> list[Path]:
    """受保护位置：运行配置 protected_historical_paths + Task1 冻结数据 + 冻结商品目录 + 新配对数据源（只读）
    + 模型目录 + 旧包源码目录，以及它们直到仓库一级目录（artifacts/、reports/、data/、src/）之下的全部祖先。"""
    run, lp = cfg_all["run"], cfg_all["run"]["local_paths"]
    base = [resolve_path(p) for p in run["protected_historical_paths"]]
    base += [resolve_path(lp[k]) for k in ("task1_artifacts", "task1_reports", "model_dir", "frozen_catalog")]
    base.append(resolve_path(lp["pair_source_file"]).parent)
    base.append(ROOT / "src/e11/task2_u12_ab")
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


class Runtime(OLD.Runtime):
    """一个系列：dose60 冻结输入 + 训练身份 + 可选驻留模型 + 路径。所有分支共享。"""

    def __init__(self, cfg_all: dict[str, Any], series: str, gpu: int | None = None, *, art_root: Path | None = None,
                 inputs: SeriesInputs | None = None) -> None:
        cfg_all = with_shadow_pins(cfg_all)
        inputs = inputs if inputs is not None else SeriesInputs(cfg_all, series)
        super().__init__(cfg_all, series, gpu, art_root=art_root, inputs=inputs)

    def protected_roots(self) -> list[Path]:
        return historical_roots(self.cfg_all)


class Trajectory(OLD.Trajectory):
    """七个分支之一的独立持续状态（哈希链 + 断点恢复 + 训练锁）；新轨迹标注 dose60 协议。"""

    def __init__(self, rt: Runtime, branch: str, *, lam: float | None = None,
                 task_provider: TaskProvider | None = None) -> None:
        super().__init__(rt, branch, lam=lam, task_provider=task_provider)
        if self.state.get("identity") is None and not self.state["chain"]:
            self.state["protocol"] = IDENTITY_PROTOCOL


def guard_output_write(cfg_all: dict[str, Any], path: Path | str, *,
                       roots: tuple[str, ...] = OUTPUT_ROOTS) -> Path:
    """引擎之外的写出保护：只能落在 dose60 的 artifacts / reports / logs / tmp 根目录内，且不得触碰受保护历史位置。"""
    target = Path(path).resolve()
    allowed = [resolve_path(cfg_all["design"]["paths"][k]).resolve() for k in roots]
    if not any(target.is_relative_to(root) for root in allowed):
        raise CheckpointError(f"Write outside the dose60 {roots} roots refused (write protection): {target}")
    for old in historical_roots(cfg_all):
        if target.is_relative_to(old):
            raise CheckpointError(f"Write inside a protected historical/frozen location refused "
                                  f"(write protection): {target} ~ {old}")
    return target


SHADOW_G_FILE = "reports/e11_task2_u12_ab_dose60_20261209/shadow_G.json"


def with_shadow_pins(cfg_all: dict[str, Any]) -> dict[str, Any]:
    """把已钉定的同轮影子起点（reports/…/shadow_G.json，由 pin-shadow-g 阶段写出）注入运行配置副本的 launch 段。
    launch 段不进入训练身份，运行配置文件本身在批准后保持逐字节不变；注入的条目仍须经运行配置校验（Q1 范围）。"""
    path = resolve_path(SHADOW_G_FILE)
    pins = read_json(path) if path.is_file() else None
    existing = dict(cfg_all["run"]["launch"].get("shadow_G") or {})     # 调用方自带的钉定（如测试）优先
    inject = {k: v for k, v in (pins or {}).items() if k not in existing}
    if not inject:
        return cfg_all
    run = {**cfg_all["run"], "launch": {**cfg_all["run"]["launch"], "shadow_G": {**inject, **existing}}}
    cfg = {**cfg_all, "run": run}
    if not existing:                                                    # 生产路径：注入的条目仍须通过 Q1 范围校验
        validate_run(cfg["run"], cfg["design"])
    return cfg


def smoke_runtime(cfg_all: dict[str, Any], series: str, gpu: int, name: str, *,
                 inputs: SeriesInputs | None = None) -> Runtime:
    """独立目录冒烟：设计配置副本的 artifacts_root 指向 <artifacts_root>/smoke/<name>（身份仍绑定真实配置哈希）。
    inputs 仅供 CPU 测试传入夹具系列输入；正式冒烟一律从真实 manifest 构造。"""
    if not name or "/" in name or name.startswith("."):
        raise CheckpointError(f"invalid smoke directory name: {name!r}")
    design = copy.deepcopy(cfg_all["design"])
    design["paths"]["artifacts_root"] = str(resolve_path(design["paths"]["artifacts_root"]) / "smoke" / name)
    return Runtime({**cfg_all, "design": design}, series, gpu, inputs=inputs)
