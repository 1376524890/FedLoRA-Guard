"""历史产物哈希零变化审计（只读；不修改、不删除、不移动任何历史文件）。

三层证据：
1. 受跟踪历史文件 vs 冻结基线提交（configs/e11/task2_u12_ab_run.yaml#historical.frozen_baseline_commit）：
   git diff --name-only <baseline>..HEAD 与工作区改动，逐文件分类——新方案文件 / 设计分支的文档归档提示 /
   **历史文件被改动（违规）**。对被改动的非文档文件，检索其基线哈希是否被历史运行清单引用。
2. 历史训练身份：CORE_TRAINING_FILES 与 Task1 时代提交逐字节一致；每份历史 state.json 的 identity
   （source_files / model_files / tokenizer_files / 协议配置哈希 / Task1 配置哈希 / T0）与当前磁盘逐项相等。
3. 历史轨迹哈希链：state.json.chain 逐轮核对——起点 == 上轮聚合、聚合文件与每个上传文件的 sha256 与链记录一致。
   级别：structure（只读 state.json）/ aggregates（+ 起点与聚合文件）/ full（+ 全部上传文件）。
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import yaml

from src.e11.task2_protocol.inputs import git_blob_same_as_commit  # noqa: E402  只读
from src.e11.task2_u12_ab.config import ROOT, resolve_path, sha256_file  # noqa: E402
from src.e11.task2_u12_ab.inputs import CORE_TRAINING_FILES, read_json  # noqa: E402

NEW_SCHEME_PREFIXES = (
    "src/e11/task2_u12_ab/", "configs/e11/task2_u12_ab", "reports/e11_task2_u12_ab_20261207/",
    "tests/test_e11_task2_u12_ab", "scripts/run_e11_task2_u12_ab",
    "docs/experiments/E11_TASK2_U12_AB_", "docs/experiments/prompts/E11_TASK2_U12_AB_",
)
# 设计分支（PR #2）的文档改动（README / ARCHIVE / 归档索引 / 旧设计文档的归档提示）；纯文档，不是实验证据文件
DESIGN_DOC_NOTICES = (
    "README.md", "docs/ARCHIVE.md",
    "docs/experiments/E11_TASK2_CONTINUOUS_AB_DESIGN.md", "docs/experiments/E11_TASK2_CONTINUOUS_AB_MATH.md",
    "docs/experiments/E11_TASK2_SPLIT_FEASIBILITY_20261204.md", "docs/experiments/E11_TASK2_UPDATE_GEOMETRY_20261204.md",
    "docs/experiments/prompts/E11_TASK2_CONTINUOUS_AB_AGENT_PROMPT.md",
    "docs/archive/e11_task2/README.md",      # 归档索引文档（设计分支更新"当前设计"指针）
)


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, cwd=ROOT).stdout


def tracked_history_changes(cfg_all: dict[str, Any]) -> dict[str, Any]:
    """第 1 层：相对冻结基线，哪些历史文件变了。"""
    baseline = cfg_all["run"]["historical"]["frozen_baseline_commit"]
    if not _git("rev-parse", "--verify", "-q", f"{baseline}^{{commit}}").strip():
        raise RuntimeError(f"frozen baseline commit {baseline} not found")
    committed = [p for p in _git("diff", "--name-only", baseline, "HEAD").splitlines() if p]
    dirty = [line[3:] for line in _git("status", "--porcelain", "--untracked-files=no").splitlines()
             if line[:2].strip() in ("M", "MM", "AM", "T", "D", "R")]
    new_scheme, notices, changed, restored = [], [], [], []
    for path in sorted(set(committed) | set(dirty)):
        if path.startswith(NEW_SCHEME_PREFIXES):
            new_scheme.append(path)
        elif path in DESIGN_DOC_NOTICES:
            notices.append(path)
        else:
            in_head = path in committed
            base_blob = _git("rev-parse", "-q", "--verify", f"{baseline}:{path}").strip()
            now_blob = _git("hash-object", path).strip() if (ROOT / path).exists() else None
            row = {"path": path, "changed_in_commits": in_head, "uncommitted_change": path in dirty,
                   "baseline_blob": base_blob or None, "current_blob": now_blob,
                   "content_changed": base_blob != now_blob}
            if base_blob != now_blob:
                row["baseline_sha256_referenced_by"] = _reference_holders(path, baseline)
                changed.append(row)
            else:                      # 历史提交改过、但工作区内容已等于冻结基线（恢复待提交）
                restored.append(row)
    return {"baseline_commit": baseline, "head": _git("rev-parse", "HEAD").strip(),
            "branch": _git("branch", "--show-current").strip(),
            "new_scheme_files": new_scheme, "design_notice_docs": notices,
            "historical_files_changed": changed,
            "historical_files_content_equal_baseline_pending_commit": restored,
            "historical_tracked_files_unchanged": not changed}


def _reference_holders(path: str, baseline: str) -> list[str]:
    """哪些受跟踪文件记录了该文件在基线版本的字节哈希（sha256 或 git blob 哈希）。"""
    holders: list[str] = []
    try:
        raw = subprocess.run(["git", "show", f"{baseline}:{path}"], capture_output=True, cwd=ROOT).stdout
    except subprocess.SubprocessError:  # noqa: BLE001 — 取不到基线内容时不猜测
        return holders
    sha = hashlib.sha256(raw).hexdigest()
    blob = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
    grep = subprocess.run(["git", "grep", "-l", "-F", "-e", sha, "-e", blob, baseline, "--",
                           ":!*.safetensors"], capture_output=True, text=True, cwd=ROOT)
    for line in grep.stdout.splitlines():
        parts = line.split(":", 2)          # "<tree>:<path>:<line…>"
        holder = parts[1] if len(parts) == 3 else line
        if holder != path:
            holders.append(holder)
    return sorted(set(holders))


def historical_source_audit(cfg_all: dict[str, Any], model_dir: Path | None = None) -> dict[str, Any]:
    """第 2 层：历史训练身份与当前磁盘逐项相等（只读）。"""
    run = cfg_all["run"]
    hist = run["historical_identity"]
    core_commit = run["historical"]["core_training_commit"]
    blobs = {f: git_blob_same_as_commit(f, core_commit) for f in CORE_TRAINING_FILES}
    checks: list[tuple[str, bool, str]] = []
    checks.append((f"core training files byte-identical to Task1 commit {core_commit}", all(blobs.values()),
                   json.dumps([k for k, v in blobs.items() if not v])))
    pinned = {
        "configs/e11/task1_dynamics.yaml": hist["task1_config_sha256"],
        "configs/e11/task2.yaml": hist["protocol_file_sha256"],
        "configs/e11/task2_run.yaml": hist["run_file_sha256"],
    }
    pinned_now = {p: sha256_file(ROOT / p) for p in pinned}
    checks.append(("protocol/Task1 config sha256 equal the P1 trajectory identity", pinned_now == pinned,
                   json.dumps({k: (pinned_now[k][:12], v[:12]) for k, v in pinned.items() if pinned_now[k] != v})))
    dose = yaml.safe_load((ROOT / "configs/e11/task2_dose.yaml").read_text(encoding="utf-8"))
    frozen = {run["local_paths"]["ed3_pairs"]: dose["frozen_data"]["ed3_pairs_sha256"]}
    if "ed2_allocation" in dose["frozen_data"]:
        frozen[str(Path(run["local_paths"]["ed3_pairs"]).with_name("ed2_pair_allocation.json"))] = \
            dose["frozen_data"]["ed2_allocation_sha256"]
    frozen_now = {p: sha256_file(ROOT / p) for p in frozen}
    checks.append(("E-D2/E-D3 frozen data sha256 equal configs/e11/task2_dose.yaml", frozen_now == frozen,
                   json.dumps({k: v[:12] for k, v in frozen_now.items()})))
    # 历史轨迹身份：逐份 state.json 的 identity 与当前磁盘比对
    model_dir = Path(model_dir) if model_dir is not None else resolve_path(run["local_paths"]["model_dir"])
    model_now = {p.name: sha256_file(p) for p in sorted(model_dir.glob("*.safetensors"))} | {
        "config.json": sha256_file(model_dir / "config.json")}
    tokenizer_now = {n: sha256_file(model_dir / n) for n in (
        "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json", "vocab.json",
        "merges.txt", "chat_template.jinja") if (model_dir / n).exists()}
    identities, bad = {}, []
    source_now: dict[str, str] = {}
    for name, spec in run["historical"]["trajectories"].items():
        state = read_json(resolve_path(spec["dir"]) / "state.json")
        if state is None:
            bad.append({"trajectory": name, "problem": "state.json missing"})
            continue
        ident = state.get("identity") or {}
        row: dict[str, Any] = {"series": state.get("series"), "branch": state.get("branch"),
                               "rounds_done": state.get("rounds_done"), "chain_len": len(state.get("chain") or [])}
        for key, current in (("source_files", None), ("model_files", model_now), ("tokenizer_files", tokenizer_now)):
            recorded = ident.get(key) or {}
            if key == "source_files":
                for f in recorded:
                    if f not in source_now:
                        source_now[f] = sha256_file(ROOT / f) if (ROOT / f).exists() else None
                current = {f: source_now[f] for f in recorded}
            diff = sorted(f for f in set(recorded) | set(current) if recorded.get(f) != current.get(f))
            row[key + "_match"] = not diff
            if diff:
                bad.append({"trajectory": name, "problem": f"identity.{key} differs", "files": diff[:8]})
        for key in ("trainer_cfg_hash", "task1_config_sha256", "protocol_file_sha256", "run_file_sha256"):
            expected = {"trainer_cfg_hash": hist["trainer_cfg_hash"], "task1_config_sha256": hist["task1_config_sha256"],
                        "protocol_file_sha256": hist["protocol_file_sha256"], "run_file_sha256": hist["run_file_sha256"]}[key]
            if ident.get(key) != expected:
                bad.append({"trajectory": name, "problem": f"identity.{key} differs from pinned historical identity"})
        row["t0_sha256"] = (state.get("chain") or [{}])[0].get("start", {}).get("sha256")
        identities[name] = row
    checks.append(("every historical state.json identity equals the current files/model/tokenizer", not bad,
                   json.dumps(bad[:6], ensure_ascii=False)))
    source_files_now = dict(sorted(source_now.items()))
    return {"checks": [{"name": n, "ok": ok, "detail": d} for n, ok, d in checks],
            "core_files_identical_to_task1_commit": blobs,
            "historical_identity_source_files": source_files_now,
            "model_files": model_now, "tokenizer_files": tokenizer_now,
            "trajectories": identities, "mismatches": bad,
            "passed": all(ok for _, ok, _ in checks)}


# ---------------------------------------------------------------- 第 3 层：哈希链
def _locator(spec: dict[str, Any], specs: dict[str, Any] | None, directory: Path):
    """备份轨迹的 state.json 仍记录原轨迹的绝对路径：把原轨迹目录下的路径映射到备份副本，
    使备份核验的是**备份自己的文件**（其余路径保持不变）。返回 (locate, n_remapped 的计数器)。"""
    remap: list[tuple[Path, Path]] = []
    if spec.get("backup_of") and specs and spec["backup_of"] in specs:
        original = resolve_path(specs[spec["backup_of"]]["dir"])
        remap.append((original, directory))
        if (directory.parent / "init_adapter.safetensors").exists():
            remap.append((original.parent / "init_adapter.safetensors", directory.parent / "init_adapter.safetensors"))
    counter = {"remapped": 0}

    def locate(value: str) -> Path:
        path = Path(value)
        for source, target in remap:
            if path == source or source in path.parents:
                counter["remapped"] += 1
                return target / path.relative_to(source)
        return path

    return locate, counter


def verify_trajectory_chain(spec: dict[str, Any], *, level: str = "full", max_rounds: int | None = None,
                             specs: dict[str, Any] | None = None, _sha=None) -> dict[str, Any]:
    """一条历史轨迹的链核对。level: structure / aggregates / full；max_rounds 限制读取文件的轮数（链结构仍全量核对）。只读。"""
    sha = _sha or sha256_file
    directory = resolve_path(spec["dir"])
    locate, counter = _locator(spec, specs, directory)
    state = read_json(directory / "state.json")
    if state is None:
        return {"dir": str(directory), "ok": False, "problem": "state.json missing", "level": level}
    chain = state.get("chain") or []
    lo, hi = (int(x) for x in spec["rounds"])
    rounds = [int(e["round"]) for e in chain]
    problems: list[str] = []
    if rounds != list(range(1, hi + 1)) or int(state.get("rounds_done", -1)) != hi:
        problems.append(f"chain is not 1..{hi} (rounds_done={state.get('rounds_done')}, len={len(chain)})")
    if str(state.get("branch")) != str(spec["branch"]) or state.get("series") != spec["series"]:
        problems.append(f"branch/series {state.get('branch')}/{state.get('series')} != {spec['branch']}/{spec['series']}")
    files_hashed = 0
    bytes_hashed = 0
    prev = None
    for entry in chain:
        start, aggregate = entry["start"], entry["aggregate"]
        r = int(entry["round"])
        if prev is not None and start["sha256"] != prev:
            problems.append(f"round {r}: start != previous aggregate")
        prev = aggregate["sha256"]
        if level == "structure" or (max_rounds is not None and r > max_rounds):
            continue
        for label, rec in (("start", start), ("aggregate", aggregate)):
            path = locate(rec["path"])
            if not path.exists():
                problems.append(f"round {r}: {label} file missing: {path}")
                continue
            files_hashed += 1
            bytes_hashed += path.stat().st_size
            if sha(path) != rec["sha256"]:
                problems.append(f"round {r}: {label} sha256 mismatch: {path}")
        if level == "full":
            for name, up in entry["uploads"].items():
                path = locate(up["path"])
                if not path.exists():
                    problems.append(f"round {r}: upload {name} missing: {path}")
                    continue
                files_hashed += 1
                bytes_hashed += path.stat().st_size
                if sha(path) != up["sha256"]:
                    problems.append(f"round {r}: upload {name} sha256 mismatch: {path}")
                meta_path = path.with_name(f"{name}.meta.json")
                if not meta_path.exists():
                    problems.append(f"round {r}: upload meta {name} missing: {meta_path}")
                else:
                    meta = read_json(meta_path)
                    if meta is None or meta.get("sha256") != up["sha256"]:
                        problems.append(f"round {r}: upload meta {name} inconsistent")
    return {"dir": str(directory), "series": spec["series"], "branch": spec["branch"], "level": level,
            "rounds": [rounds[0], rounds[-1]] if rounds else None, "chain_len": len(chain),
            "final_sha256": prev, "files_hashed": files_hashed, "gib_hashed": round(bytes_hashed / 2**30, 2),
            "backup_paths_remapped": counter["remapped"],
            "ok": not problems, "problems": problems[:50], "n_problems": len(problems)}


def _verify_worker(args: tuple) -> dict[str, Any]:
    name, spec, level, max_rounds, specs = args
    return name, verify_trajectory_chain(spec, level=level, max_rounds=max_rounds, specs=specs)


def verify_all_chains(cfg_all: dict[str, Any], *, level: str = "full", workers: int = 1,
                      max_rounds: int | None = None) -> dict[str, Any]:
    """全部历史轨迹的链核对。level=full 时读取约 200 GB 上传文件（HDD 上约 20–30 分钟）。"""
    specs = cfg_all["run"]["historical"]["trajectories"]
    jobs = [(name, spec, level, max_rounds, specs) for name, spec in specs.items()]
    results: dict[str, Any] = {}
    if workers > 1 and level == "full":
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for name, report in pool.map(_verify_worker, jobs):
                results[name] = report
    else:
        for name, spec, lv, limit, all_specs in jobs:
            results[name] = verify_trajectory_chain(spec, level=lv, max_rounds=limit, specs=all_specs)
    return {"level": level, "trajectories": results,
            "n_trajectories": len(results), "n_ok": sum(1 for r in results.values() if r.get("ok")),
            "files_hashed": sum(r.get("files_hashed", 0) for r in results.values()),
            "gib_hashed": round(sum(r.get("gib_hashed", 0) for r in results.values()), 2),
            "backup_paths_remapped": sum(r.get("backup_paths_remapped", 0) for r in results.values()),
            "passed": all(r.get("ok") for r in results.values())}


def snapshot_hashes(paths: list[Path], *, _sha=None) -> dict[str, str]:
    """给定文件清单的 sha256 快照（会话开始/结束各算一次以证明"本轮工作期间零变化"）。"""
    sha = _sha or sha256_file
    return {str(Path(p).relative_to(ROOT)) if Path(p).is_relative_to(ROOT) else str(p): sha(Path(p)) for p in paths}


def history_audit(cfg_all: dict[str, Any], *, level: str = "aggregates", workers: int = 1) -> dict[str, Any]:
    tracked = tracked_history_changes(cfg_all)
    sources = historical_source_audit(cfg_all)
    chains = verify_all_chains(cfg_all, level=level, workers=workers)
    return {"kind": "e11_task2_u12_ab_history_hash_audit",
            "git": {"head": tracked["head"], "branch": tracked["branch"]},
            "layer1_tracked_history": tracked, "layer2_historical_identity": sources, "layer3_chains": chains,
            "passed": bool(tracked["historical_tracked_files_unchanged"] and sources["passed"] and chains["passed"])}
