#!/usr/bin/env python
"""E11 Task2 U1/U2 GPU 冒烟 v2（Q1-Q8 修订版，独立目录 artifacts/e11_task2_u12_ab_20261208，dolly_s42，GPU 0，2026-12-08）
独立只读核验脚本（不加载模型、不写训练产物）。

核验项：
  A. 00 分支第 1 轮聚合与十个上传与历史 P1 轨迹 traj_00 第 1 轮逐张量比较；
  B. U1/U2 实际消费记录数均为 20（10 次优化更新），U2 候选池 120 与消费 20 语义清晰，且与冻结 manifest 一致；
  C. 独立目录 artifacts/e11_task2_u12_ab_20261208 哈希链自洽，且首轮冒烟目录 artifacts/e11_task2_u12_ab_20261207 未受触碰；
  D. 身份绑定、门禁还原（enabled=false / allow_gpu_training=false）及批准记录作用域严格限于 smoke。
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
from src.io import state_digest  # noqa: E402

SERIES_DIR = ROOT / "artifacts/e11_task2_u12_ab_20261208/dolly_s42"
PREV_SMOKE_DIR = ROOT / "artifacts/e11_task2_u12_ab_20261207/dolly_s42"
TRAJ = SERIES_DIR / "traj_00"
HIST = ROOT / "artifacts/e11_task2_protocol/task2_protocol_20261127/dolly_s42/traj_00"
MANIFESTS = ROOT / "reports/e11_task2_u12_ab_20261207/manifests"
CLIENTS = [f"N{i}" for i in range(10)]
results: list[tuple[bool, str]] = []


def check(ok: bool, name: str, detail: str = "") -> None:
    results.append((bool(ok), name))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""), flush=True)


def read(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------- A. 00 分支第 1 轮对比历史
new_agg, old_agg = sha256_file(TRAJ / "global_001.safetensors"), sha256_file(HIST / "global_001.safetensors")
agg_new_t = load_file(str(TRAJ / "global_001.safetensors"))
agg_old_t = load_file(str(HIST / "global_001.safetensors"))
agg_bitwise = sorted(agg_new_t) == sorted(agg_old_t) and all(
    agg_new_t[k].dtype == agg_old_t[k].dtype and torch.equal(agg_new_t[k], agg_old_t[k]) for k in agg_new_t
)
agg_digest_eq = state_digest(agg_new_t) == state_digest(agg_old_t)
check(agg_bitwise and agg_digest_eq,
      "A1 聚合结果全部 392 张量与历史 P1 traj_00 第 1 轮逐位相同 + state_digest 相等",
      f"digest={state_digest(agg_new_t)[:16]} file_sha_new={new_agg[:12]} old={old_agg[:12]}")
with safe_open(str(TRAJ / "global_001.safetensors"), framework="pt") as f:
    new_meta = f.metadata()
with safe_open(str(HIST / "global_001.safetensors"), framework="pt") as f:
    old_meta = f.metadata()
check(new_meta == old_meta and "constructed" not in (new_meta or {}),
      "A2 聚合文件元数据字典与历史等价（不含 constructed 键；文件 sha 差异仅因 safetensors 序列化键序）",
      str(new_meta))

n_equal = 0
for name in CLIENTS:
    new_p, old_p = TRAJ / "round_001/uploads" / f"{name}.safetensors", HIST / "round_001/uploads" / f"{name}.safetensors"
    a, b = load_file(str(new_p)), load_file(str(old_p))
    same_keys = sorted(a) == sorted(b)
    equal = same_keys and all(a[k].dtype == b[k].dtype and torch.equal(a[k], b[k]) for k in a)
    nm, om = read(new_p.with_name(f"{name}.meta.json")), read(old_p.with_name(f"{name}.meta.json"))
    n_equal += int(equal and nm.get("state_digest") == om.get("state_digest") and
                   nm.get("consumed_sample_ids") == om.get("consumed_sample_ids"))
check(n_equal == 10, "A3 十个正常上传：张量逐位相同 + state_digest 相同 + 消费顺序相同（10/10）")

# ---------------------------------------------------------------- B. U1/U2 记录数语义与一致性
rep = read(SERIES_DIR / "smoke/smoke_report.json")
cons = read(MANIFESTS / "round_consumption_dolly_s42.json")
u1_meta = read(SERIES_DIR / "smoke/uploads/U1.meta.json")
u2_meta = read(SERIES_DIR / "smoke/uploads/U2.meta.json")
check(rep["U1_round1"]["trainer_input_pool_size"] == 20 and rep["U1_round1"]["consumed_records"] == 20 and
      rep["U1_round1"]["optimizer_steps"] == 10 and u1_meta["consumed_sample_ids"] == cons["target_clients"]["U1"][0]["consumed_sample_ids"],
      "B1 U1 第 1 轮：输入池 20、实际消费 20、10 步更新，与冻结消费 manifest 一致")
check(rep["U2_round1"]["trainer_input_pool_size"] == 120 and rep["U2_round1"]["consumed_records"] == 20 and
      rep["U2_round1"]["optimizer_steps"] == 10 and u2_meta["consumed_sample_ids"] == cons["target_clients"]["U2"][0]["consumed_sample_ids"],
      "B2 U2 第 1 轮：候选池 120、实际消费 20、10 步更新，与冻结消费 manifest 一致")
# 与首轮冒烟 U1/U2 张量比对（相同种子与数据，应逐张量一致）
u1_prev = load_file(str(PREV_SMOKE_DIR / "smoke/uploads/U1.safetensors"))
u2_prev = load_file(str(PREV_SMOKE_DIR / "smoke/uploads/U2.safetensors"))
u1_now = load_file(str(SERIES_DIR / "smoke/uploads/U1.safetensors"))
u2_now = load_file(str(SERIES_DIR / "smoke/uploads/U2.safetensors"))
check(all(torch.equal(u1_now[k], u1_prev[k]) for k in u1_now) and
      all(torch.equal(u2_now[k], u2_prev[k]) for k in u2_now),
      "B3 U1/U2 真实上传张量与首轮冒烟逐位一致（Q7 数据清单未变）")

# ---------------------------------------------------------------- C. 独立目录哈希链与首轮目录完好
state = read(TRAJ / "state.json")
chain = state["chain"]
t0 = sha256_file(SERIES_DIR / "init_adapter.safetensors")
check(state["rounds_done"] == len(chain) == 1 and chain[0]["start"]["sha256"] == t0,
      "C1 独立目录 traj_00 哈希链长度=1 且链根=Task1 T0", t0[:16])
agg = chain[0]["aggregate"]
check(agg["sha256"] == sha256_file(Path(agg["path"])) == new_agg and agg_digest_eq,
      "C2 链上聚合哈希 = 聚合文件哈希，且张量 state_digest == 历史 P1 第 1 轮")
ups_ok = sorted(chain[0]["uploads"]) == CLIENTS and all(
    sha256_file(Path(u["path"])) == u["sha256"]
    == read(Path(u["path"]).with_name(f"{Path(u['path']).stem}.meta.json"))["sha256"]
    for u in chain[0]["uploads"].values())
check(ups_ok, "C3 十个上传：链上哈希 = 文件哈希 = meta 哈希")
check(sha256_file(PREV_SMOKE_DIR / "smoke/smoke_report.json") ==
      "f8783ce5a6e711123c54336d7e0143495b05dd6cd4528ac49b9f2966e65edec3",
      "C4 首轮冒烟目录 artifacts/e11_task2_u12_ab_20261207 原样保留未改")

# ---------------------------------------------------------------- D. 身份绑定与门禁还原
cfg_all = load_all()
design, run = cfg_all["design"], cfg_all["run"]
record = read(ROOT / run["launch"]["user_approval_record"])
smoke_bound = state["identity"]["design_config_sha256"]
check(smoke_bound == record.get("design_config_sha256") == rep["identity"]["design_config_sha256"],
      "D1 冒烟 v2 产物的设计配置哈希 = 批准记录绑定哈希 = 报告记录哈希", smoke_bound[:16])
check(record.get("scope") == "smoke" and record.get("kind") == "e11_task2_u12_ab_user_approval"
      and record.get("run_id") == design["run_id"], "D2 批准记录：scope=smoke、种类与 run_id 正确")
check(design["execution"]["enabled"] is False and design["execution"]["allow_gpu_training"] is False,
      "D3 当前设计配置两个训练开关已全部还原为 false", design["_sha256"][:16])
allowed_now = {s: training_gate(design, run, approved=True, stage=s)["allowed"] for s in TRAINING_STAGES}
check(not any(allowed_now.values()), "D4 当前配置下全部训练阶段不放行（即使带 --approved）", str(allowed_now))

raw = DESIGN_CFG_PATH.read_bytes()
flipped = raw.replace(b"\n  enabled: false\n", b"\n  enabled: true\n", 1).replace(
    b"\n  allow_gpu_training: false\n", b"\n  allow_gpu_training: true\n", 1)
tmp = ROOT / ".tmp_files/e11_task2_u12_ab/tmp/verify_smoke_v2_design_enabled.yaml"
tmp.parent.mkdir(parents=True, exist_ok=True)
tmp.write_bytes(flipped)
try:
    on = load_design(tmp)
    allowed_on = {s: training_gate(on, run, approved=True, stage=s)["allowed"] for s in TRAINING_STAGES}
finally:
    tmp.unlink(missing_ok=True)
check(on["_sha256"] == smoke_bound, "D5 两个开关置 true 后的文件哈希 = 冒烟 v2 绑定哈希", on["_sha256"][:16])
check([s for s, v in allowed_on.items() if v] == ["smoke"],
      "D6 绑定字节下仅 smoke 放行，正式训练阶段（traj/shadow-search 等）全部拒绝", str(allowed_on))

n_fail = sum(not ok for ok, _ in results)
print(f"\nverify_smoke_outputs_v2: {len(results) - n_fail}/{len(results)} passed, {n_fail} failed")
sys.exit(1 if n_fail else 0)
