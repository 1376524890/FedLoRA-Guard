"""新旧实验隔离与历史文件哈希不变核验（只读；不修改、不删除、不移动任何历史文件）。

证据分层：
1. 受跟踪的旧 30/30 文件（src/e11/task2_u12_ab、configs/e11/task2_u12_ab*、旧报告 / 测试 / 启动脚本 / 设计文档）
   与本分支起点 0590241 逐 blob 一致，且工作区无改动。
2. 自分支起点以来受跟踪文件的每一次改动都只属于 dose60 新方案文件、仓库索引文档（README.md、docs/ARCHIVE.md），
   或用户在本会话之前已有的本地修改（原样保留）。
3. 新包的导入隔离：不导入任何历史训练入口；历史包不导入新包。
4. 新旧输出根目录零重叠；旧 30/30 设计配置 execution.enabled 仍为 false 且文件字节未变。
5. 历史训练身份（只读调用旧包已审查的 historical_source_audit）与历史轨迹哈希链（verify_all_chains）。
6. 旧 30/30 正式运行（artifacts/e11_task2_u12_ab_20261208、_20261207）的轨迹链与全部文件的 sha256 清单。
"""
from __future__ import annotations

import ast
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

from src.e11.task2_u12_ab import config as OLD_CONFIG  # noqa: E402  只读：旧配置（仅用于核验旧实验身份）
from src.e11.task2_u12_ab import history as OLD_HISTORY  # noqa: E402  只读：已审查的链核验实现
from src.e11.task2_u12_ab.inputs import read_json  # noqa: E402
from src.e11.task2_u12_ab_dose60.config import (FORBIDDEN_MODULES, PACKAGE_DIR, ROOT, SOURCE_IMPLEMENTATION_COMMIT,  # noqa: E402
                                                resolve_path, sha256_file)
from src.io import atomic_json  # noqa: E402

OLD_SCHEME_PATTERNS = ("src/e11/task2_u12_ab/", "configs/e11/task2_u12_ab", "reports/e11_task2_u12_ab_20261207/",
                       "tests/test_e11_task2_u12_ab", "scripts/run_e11_task2_u12_ab",
                       "docs/experiments/E11_TASK2_U12_AB_", "docs/experiments/prompts/E11_TASK2_U12_AB_")
DOSE60_PREFIXES = ("src/e11/task2_u12_ab_dose60/", "configs/e11/task2_u12_ab_dose60", "reports/e11_task2_u12_ab_dose60_20261209/",
                   "data/experiment_inputs/e11_task2_u12_ab_dose60/",      # 授权的合成配对数据源
                   "tests/test_e11_task2_u12_ab_dose60", "scripts/run_e11_task2_u12_ab_dose60",
                   "scripts/e11_task2_u12_ab_dose60_", "docs/experiments/E11_TASK2_U12_AB_DOSE60_",
                   "docs/experiments/prompts/E11_TASK2_U12_AB_DOSE60_", "logs/e11_task2_u12_ab_dose60_20261209/")
INDEX_DOCS = ("README.md", "docs/ARCHIVE.md")
# 用户在本会话开始前已有的本地未提交修改（原样保留，不提交、不还原）
PRE_EXISTING_USER_CHANGES = ("reports/e11_task2_dose/ed3b_final_review_20261130/tests/acceptance_678_20261130.log",
                             "watch_registry.json")
OLD_30_30_ARTIFACT_DIRS = ("artifacts/e11_task2_u12_ab_20261208", "artifacts/e11_task2_u12_ab_20261207")
OLD_FORMAL_TRAJECTORIES = {
    "OLD30_dolly_s42_00": {"dir": "artifacts/e11_task2_u12_ab_20261208/dolly_s42/traj_00", "series": "dolly_s42",
                           "branch": "00", "rounds": [1, 60]},
    "OLD30_dolly_s42_U12": {"dir": "artifacts/e11_task2_u12_ab_20261208/dolly_s42/traj_U12", "series": "dolly_s42",
                            "branch": "U12", "rounds": [1, 60]},
}


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, cwd=ROOT).stdout


def _starts(path: str, prefixes: tuple[str, ...]) -> bool:
    return any(path == p or path.startswith(p) for p in prefixes)


# ---------------------------------------------------------------- 1/2. 受跟踪文件
def tracked_history_changes() -> dict[str, Any]:
    base = SOURCE_IMPLEMENTATION_COMMIT
    # 旧方案前缀（如 configs/e11/task2_u12_ab、E11_TASK2_U12_AB_）同样匹配 dose60 文件名：先剔除 dose60 文件
    old_files = [p for p in _git("ls-files").splitlines()
                 if _starts(p, OLD_SCHEME_PATTERNS) and not _starts(p, DOSE60_PREFIXES)]
    changed_blobs, dirty_old = [], []
    for path in old_files:
        at_base = _git("rev-parse", "-q", "--verify", f"{base}:{path}").strip()
        at_head = _git("rev-parse", "-q", "--verify", f"HEAD:{path}").strip()
        worktree = _git("hash-object", path).strip() if (ROOT / path).exists() else None
        if at_base != at_head or at_head != worktree:
            (dirty_old if at_head == at_base else changed_blobs).append(path)
    committed = [p for p in _git("diff", "--name-only", base, "HEAD").splitlines() if p]
    dirty = [line[3:] for line in _git("status", "--porcelain", "--untracked-files=no").splitlines()
             if line[:2].strip() in ("M", "MM", "AM", "T", "D", "R")]
    dose60, index_docs, pre_existing, violations = [], [], [], []
    for path in sorted(set(committed) | set(dirty)):
        if _starts(path, DOSE60_PREFIXES):
            dose60.append(path)
        elif path in INDEX_DOCS:
            index_docs.append(path)
        elif path in PRE_EXISTING_USER_CHANGES and path in dirty and path not in committed:
            pre_existing.append(path)
        else:
            violations.append({"path": path, "committed_since_base": path in committed, "uncommitted": path in dirty})
    return {"baseline_commit": base, "head": _git("rev-parse", "HEAD").strip(),
            "branch": _git("branch", "--show-current").strip(),
            "n_old_scheme_tracked_files": len(old_files),
            "old_scheme_files_changed_since_base": changed_blobs, "old_scheme_files_dirty_in_worktree": dirty_old,
            "old_scheme_tracked_files_unchanged": not changed_blobs and not dirty_old,
            "dose60_files_changed_since_base": dose60, "index_docs_changed_since_base": index_docs,
            "pre_existing_user_changes_untouched": pre_existing, "violations": violations,
            "only_dose60_and_index_docs_changed": not violations}


# ---------------------------------------------------------------- 3. 导入隔离
def _imports(path: Path) -> list[tuple[int, str]]:
    out = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            out += [(node.lineno, alias.name) for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            out.append((node.lineno, node.module))
    return out


def import_isolation() -> dict[str, Any]:
    imports: dict[str, list[str]] = {}
    violations = []
    for path in sorted(PACKAGE_DIR.glob("*.py")):
        for lineno, module in _imports(path):
            if module.startswith("src."):
                imports.setdefault(module, []).append(f"{path.relative_to(ROOT)}:{lineno}")
            for prefix in FORBIDDEN_MODULES:
                if module == prefix or module.startswith(prefix + "."):
                    violations.append({"file": str(path.relative_to(ROOT)), "line": lineno, "module": module})
    reverse = []
    allowed_importers = (PACKAGE_DIR, ROOT / "tests", ROOT / "scripts")
    for path in sorted((ROOT / "src").rglob("*.py")):
        if PACKAGE_DIR in path.parents:
            continue
        for lineno, module in _imports(path):
            if module == "src.e11.task2_u12_ab_dose60" or module.startswith("src.e11.task2_u12_ab_dose60."):
                reverse.append(f"{path.relative_to(ROOT)}:{lineno}")
    test_or_script_importers = []
    for folder in (ROOT / "tests", ROOT / "scripts"):
        if folder.exists():
            for path in sorted(folder.rglob("*.py")):
                for lineno, module in _imports(path):
                    if module.startswith("src.e11.task2_u12_ab_dose60"):
                        test_or_script_importers.append(f"{path.relative_to(ROOT)}:{lineno}")
    project = {m for m in imports if m.startswith("src.e11")}
    reused = sorted(m for m in project if not m.startswith("src.e11.task2_u12_ab_dose60"))
    return {"new_package_imports": dict(sorted(imports.items())),
            "forbidden_import_violations": violations,
            "historical_packages_importing_new_package": reverse,
            "tests_and_scripts_importing_new_package": test_or_script_importers,
            "reused_historical_modules": reused, "allowed_importer_roots": [str(p.relative_to(ROOT)) for p in allowed_importers],
            "passed": bool(not violations and not reverse)}


# ---------------------------------------------------------------- 5/6. 历史身份与哈希链
def historical_chains(*, level: str = "aggregates") -> dict[str, Any]:
    """只读调用旧包已审查的核验：历史训练身份 + 历史轨迹哈希链（P1 / E-D2 / E-D3 / E-D3b 及备份）+ 旧 30/30 正式轨迹。"""
    old_cfg = OLD_CONFIG.load_all()                       # 只读：旧 30/30 配置（仅用于核验，不作为任何新实验输入）
    sources = OLD_HISTORY.historical_source_audit(old_cfg)
    chains = OLD_HISTORY.verify_all_chains(old_cfg, level=level)
    old30 = {name: OLD_HISTORY.verify_trajectory_chain({**spec, "dir": str(resolve_path(spec["dir"]))}, level=level)
             for name, spec in OLD_FORMAL_TRAJECTORIES.items()}
    return {"level": level,
            "old_30_30_design_config": {"path": old_cfg["design"]["_path"], "sha256": old_cfg["design"]["_sha256"],
                                        "execution.enabled": old_cfg["design"]["execution"]["enabled"]},
            "layer2_historical_identity": {"passed": sources["passed"],
                                           "failed_checks": [c for c in sources["checks"] if not c["ok"]],
                                           "n_trajectories": len(sources["trajectories"]),
                                           "mismatches": sources["mismatches"],
                                           "core_files_identical_to_task1_commit": all(
                                               sources["core_files_identical_to_task1_commit"].values())},
            "layer3_historical_chains": {"passed": chains["passed"], "n_trajectories": chains["n_trajectories"],
                                         "n_ok": chains["n_ok"], "files_hashed": chains["files_hashed"],
                                         "gib_hashed": chains["gib_hashed"],
                                         "final_sha256": {n: r.get("final_sha256") for n, r in chains["trajectories"].items()},
                                         "problems": {n: r.get("problems") for n, r in chains["trajectories"].items()
                                                      if r.get("problems")}},
            "layer3_old_30_30_formal_trajectories": {
                "passed": all(r["ok"] for r in old30.values()),
                "trajectories": {n: {k: r.get(k) for k in ("ok", "rounds", "chain_len", "final_sha256", "files_hashed",
                                                            "gib_hashed", "n_problems")} for n, r in old30.items()}},
            "passed": bool(sources["passed"] and chains["passed"] and all(r["ok"] for r in old30.values())
                           and old_cfg["design"]["execution"]["enabled"] is False)}


def file_inventory(directory: Path, *, hash_content: bool = True) -> dict[str, Any]:
    """目录下全部文件的大小清单（可选 sha256）；不修改任何文件。"""
    directory = Path(directory)
    files: dict[str, Any] = {}
    for path in sorted(p for p in directory.rglob("*") if p.is_file()):
        rel = str(path.relative_to(ROOT))
        stat = path.stat()
        files[rel] = {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
        if hash_content:
            files[rel]["sha256"] = sha256_file(path)
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return {"dir": str(directory.relative_to(ROOT)) if directory.is_relative_to(ROOT) else str(directory),
            "n_files": len(files), "bytes": sum(f["bytes"] for f in files.values()),
            "content_hashed": hash_content, "inventory_sha256": digest, "files": files}


def old_artifact_inventory(*, hash_content: bool = True, require_baseline: bool = True) -> dict[str, Any]:
    """旧 30/30 运行目录（含首轮冒烟目录与正式运行目录）全部文件的清单；与已保存的基线逐文件比较。"""
    out: dict[str, Any] = {"hash_content": hash_content, "dirs": {}}
    baseline_path = resolve_path("reports/e11_task2_u12_ab_dose60_20261209/historical_files_baseline.json")
    baseline = read_json(baseline_path) if baseline_path.exists() else None
    for rel in OLD_30_30_ARTIFACT_DIRS:
        directory = resolve_path(rel)
        if not directory.exists():
            out["dirs"][rel] = {"exists": False}
            continue
        inv = file_inventory(directory, hash_content=hash_content)
        entry: dict[str, Any] = {k: v for k, v in inv.items() if k != "files"}
        if baseline and rel in baseline.get("dirs", {}) and hash_content:
            before = baseline["dirs"][rel]["files"]
            now = inv["files"]
            entry["changed_since_baseline"] = sorted(p for p in set(before) | set(now)
                                                     if before.get(p, {}).get("sha256") != now.get(p, {}).get("sha256"))
            entry["unchanged_since_baseline"] = not entry["changed_since_baseline"]
            entry["baseline_inventory_sha256"] = baseline["dirs"][rel].get("inventory_sha256")
        out["dirs"][rel] = entry
        if hash_content:
            out.setdefault("_files", {})[rel] = inv["files"]
    for rel in PRE_EXISTING_USER_CHANGES:
        path = resolve_path(rel)
        out.setdefault("pre_existing_user_changes", {})[rel] = sha256_file(path) if path.exists() else None
    out["baseline_present"] = baseline is not None
    compared = [v for v in out["dirs"].values() if v.get("exists", True)]
    out["passed"] = bool((baseline is not None or not require_baseline)
                         and all(v.get("unchanged_since_baseline") is True for v in compared))
    return out


def write_inventory_baseline(report: dict[str, Any]) -> Path:
    """首次保存旧 30/30 运行目录的文件哈希基线（已存在且不同 → 停止，不覆盖）。"""
    target = resolve_path("reports/e11_task2_u12_ab_dose60_20261209/historical_files_baseline.json")
    body = {"kind": "e11_task2_u12_dose60_historical_files_baseline",
            "note": "sha256 inventory of the old 30/30 run directories, taken before any dose60 artifact existed",
            "dirs": {rel: {"inventory_sha256": report["dirs"][rel]["inventory_sha256"], "n_files": report["dirs"][rel]["n_files"],
                           "bytes": report["dirs"][rel]["bytes"], "files": report["_files"][rel]}
                     for rel in OLD_30_30_ARTIFACT_DIRS if rel in report.get("_files", {})},
            "pre_existing_user_changes": report.get("pre_existing_user_changes", {})}
    if target.exists():
        current = read_json(target)
        if current and any(current["dirs"][rel]["inventory_sha256"] != body["dirs"][rel]["inventory_sha256"]
                           for rel in body["dirs"]):
            raise RuntimeError(f"historical baseline already exists with different content: {target}")
        return target
    atomic_json(target, body, overwrite=False)
    return target


def frozen_sources_unchanged(cfg_all: dict[str, Any]) -> dict[str, Any]:
    """第 5 层：历史数据文件（原始 900 个 V4 商品、原始锁定确认集、Task1 / E-D3 / E-D3b 配对、评价集）的当前
    sha256 必须等于运行配置 data_provenance.frozen_sources_sha256 的固定值（取自生成合成数据之前的 P0 审计）。"""
    pinned = cfg_all["run"]["data_provenance"]["frozen_sources_sha256"]
    files = {path: {"pinned": digest, "current": sha256_file(resolve_path(path)) if resolve_path(path).is_file() else None}
             for path, digest in sorted(pinned.items())}
    return {"n_files": len(files), "unchanged": all(v["pinned"] == v["current"] for v in files.values()),
            "changed": sorted(p for p, v in files.items() if v["pinned"] != v["current"]),
            "files": files}


# ---------------------------------------------------------------- 总入口
def audit_isolation(cfg_all: dict[str, Any], *, chains_level: str = "aggregates", inventory_hash: bool = True,
                    require_baseline: bool = True) -> dict[str, Any]:
    tracked = tracked_history_changes()
    imports = import_isolation()
    chains = historical_chains(level=chains_level)
    inventory = old_artifact_inventory(hash_content=inventory_hash, require_baseline=require_baseline)
    out = {"kind": "e11_task2_u12_dose60_isolation_audit", "git": {"head": tracked["head"], "branch": tracked["branch"]},
           "layer1_tracked_files": tracked, "layer2_import_isolation": imports,
           "layer3_historical_identity_and_chains": chains,
           "layer4_old_30_30_artifact_inventory": {k: v for k, v in inventory.items() if k != "_files"}}
    frozen = frozen_sources_unchanged(cfg_all)
    out["layer5_frozen_data_sources"] = frozen
    out["passed"] = bool(tracked["old_scheme_tracked_files_unchanged"] and tracked["only_dose60_and_index_docs_changed"]
                         and imports["passed"] and chains["passed"] and inventory["passed"] and frozen["unchanged"])
    return out
