#!/usr/bin/env python
"""E11 Task2 U1/U2 GPU 冒烟（dolly_s42，GPU 0，2026-12-08）产物的独立核验（只读；不加载模型、不写训练产物）。

冒烟阶段自身只比较聚合文件哈希（round_manifest.historical_00_reproduction）。本脚本补做：
  A. 十个正常客户端上传与历史 P1 轨迹 traj_00 第 1 轮逐张量比较（键、dtype、数值）、state_digest、消费顺序；
     并说明两者文件哈希不同的原因（safetensors 元数据）。
  B. traj_00/state.json 哈希链自洽：链根 = Task1 T0；起点、聚合、各上传文件哈希与链上记录一致；meta 哈希一致。
  C. 身份与门禁：冒烟产物记录的设计配置哈希 = 批准记录绑定的哈希 = 当前配置两个开关置 true 时的文件哈希；
     当前配置（开关关闭）下全部训练阶段不放行；按绑定字节只有 smoke 放行。

用法（仓库根目录）：python reports/e11_task2_u12_ab_20261207/smoke_dolly_s42_20261208/verify_smoke_outputs.py
退出码：0 全部通过；1 存在未通过项。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src.e11.task2_u12_ab.config import (DESIGN_CFG_PATH, TRAINING_STAGES, load_all,  # noqa: E402
                                         load_design, sha256_file, training_gate)

SERIES_DIR = ROOT / "artifacts/e11_task2_u12_ab_20261207/dolly_s42"
TRAJ = SERIES_DIR / "traj_00"
HIST = ROOT / "artifacts/e11_task2_protocol/task2_protocol_20261127/dolly_s42/traj_00"
CLIENTS = [f"N{i}" for i in range(10)]
results: list[tuple[bool, str]] = []


def check(ok: bool, name: str, detail: str = "") -> None:
    results.append((bool(ok), name))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""), flush=True)


def read(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------- A. 上传级比较
new_agg, old_agg = sha256_file(TRAJ / "global_001.safetensors"), sha256_file(HIST / "global_001.safetensors")
check(new_agg == old_agg, "A1 聚合文件 sha256 与历史 traj_00 第 1 轮相同", new_agg[:16])
with safe_open(str(TRAJ / "global_001.safetensors"), framework="pt") as f:
    new_meta = f.metadata()
check("constructed" not in (new_meta or {}), "A2 聚合文件元数据不含 constructed 键（因此可与历史逐字节相同）", str(new_meta))

n_equal, notes = 0, []
for name in CLIENTS:
    new_p, old_p = TRAJ / "round_001/uploads" / f"{name}.safetensors", HIST / "round_001/uploads" / f"{name}.safetensors"
    a, b = load_file(str(new_p)), load_file(str(old_p))
    same_keys = sorted(a) == sorted(b)
    equal = same_keys and all(a[k].dtype == b[k].dtype and torch.equal(a[k], b[k]) for k in a)
    max_diff = max((a[k].double() - b[k].double()).abs().max().item() for k in a) if same_keys else float("nan")
    nm, om = read(new_p.with_name(f"{name}.meta.json")), read(old_p.with_name(f"{name}.meta.json"))
    digests = nm.get("state_digest") == om.get("state_digest")
    consumed = nm.get("consumed_sample_ids") == om.get("consumed_sample_ids")
    n_equal += int(equal and digests and consumed)
    notes.append(f"{name}:{'=' if equal else 'X'}|d|={max_diff:.1e},digest={'=' if digests else 'X'},"
                 f"consumed={'=' if consumed else 'X'},file_sha={'=' if sha256_file(new_p) == sha256_file(old_p) else 'X'}")
check(n_equal == 10, "A3 十个上传：张量逐位相同 + state_digest 相同 + 消费顺序相同（10/10）")
print("      " + "  ".join(notes))
with safe_open(str(TRAJ / "round_001/uploads/N0.safetensors"), framework="pt") as f:
    new_n0_meta = f.metadata()
with safe_open(str(HIST / "round_001/uploads" / "N0.safetensors"), framework="pt") as f:
    old_n0_meta = f.metadata()
check(set(new_n0_meta or {}) - set(old_n0_meta or {}) == {"constructed"},
      "A4 上传文件哈希不同的唯一原因：新引擎多写元数据键 constructed", f"new={new_n0_meta} old={old_n0_meta}")

# ---------------------------------------------------------------- B. 哈希链
state = read(TRAJ / "state.json")
chain = state["chain"]
check(state["rounds_done"] == len(chain) == 1, "B1 rounds_done == 链长 == 1")
t0 = sha256_file(SERIES_DIR / "init_adapter.safetensors")
check(chain[0]["start"]["sha256"] == t0, "B2 链根 = Task1 T0（seed 42）", t0[:16])
agg = chain[0]["aggregate"]
check(agg["sha256"] == sha256_file(Path(agg["path"])) == new_agg, "B3 链上聚合哈希 = 聚合文件哈希")
ups_ok = sorted(chain[0]["uploads"]) == CLIENTS and all(
    sha256_file(Path(u["path"])) == u["sha256"]
    == read(Path(u["path"]).with_name(f"{Path(u['path']).stem}.meta.json"))["sha256"]
    for u in chain[0]["uploads"].values())
check(ups_ok, "B4 十个上传：链上哈希 = 文件哈希 = meta 哈希")
check(read(HIST / "round_001/uploads" / "N0.meta.json").get("consumed_sample_ids") is not None, "B5 历史上传 meta 可读（对照存在）")

# ---------------------------------------------------------------- C. 身份与门禁
cfg_all = load_all()
design, run = cfg_all["design"], cfg_all["run"]
record = read(ROOT / run["launch"]["user_approval_record"])
smoke_bound = state["identity"]["design_config_sha256"]
check(smoke_bound == record.get("design_config_sha256"), "C1 冒烟产物的设计配置哈希 = 批准记录绑定的哈希", smoke_bound[:16])
check(record.get("scope") == "smoke" and record.get("kind") == "e11_task2_u12_ab_user_approval"
      and record.get("run_id") == design["run_id"], "C2 批准记录：scope=smoke、种类与 run_id 正确")
check(design["execution"]["enabled"] is False and design["execution"]["allow_gpu_training"] is False,
      "C3 当前设计配置两个训练开关均为 false（冒烟后已还原）", design["_sha256"][:16])
allowed_now = {s: training_gate(design, run, approved=True, stage=s)["allowed"] for s in TRAINING_STAGES}
check(not any(allowed_now.values()), "C4 当前配置下全部训练阶段不放行（即使带 --approved）", str(allowed_now))

raw = DESIGN_CFG_PATH.read_bytes()
flipped = raw.replace(b"\n  enabled: false\n", b"\n  enabled: true\n").replace(
    b"\n  allow_gpu_training: false\n", b"\n  allow_gpu_training: true\n")
tmp = ROOT / ".tmp_files/e11_task2_u12_ab/tmp/verify_smoke_design_enabled.yaml"
tmp.parent.mkdir(parents=True, exist_ok=True)
tmp.write_bytes(flipped)
try:
    on = load_design(tmp)
    allowed_on = {s: training_gate(on, run, approved=True, stage=s)["allowed"] for s in TRAINING_STAGES}
finally:
    tmp.unlink(missing_ok=True)
check(on["_sha256"] == smoke_bound, "C5 当前配置把两个开关置 true 后的文件哈希 = 冒烟绑定的哈希（该字节下第 1 轮可续训）",
      on["_sha256"][:16])
check([s for s, v in allowed_on.items() if v] == ["smoke"], "C6 绑定字节下只有 smoke 放行，正式训练阶段全部不放行", str(allowed_on))

n_fail = sum(not ok for ok, _ in results)
print(f"\nverify_smoke_outputs: {len(results) - n_fail}/{len(results)} passed, {n_fail} failed")
sys.exit(1 if n_fail else 0)
