"""E11 Task2 U1/U2 + A/B 对称因子混合：CPU 验收测试（Agent Prompt §9 的 14 项）。

全部使用真实冻结数据与真实历史张量；无 mock 上传、无随机张量。
- 数学：同起点真实历史上传（E-D3 U 轨迹 r60 等）→ 混合恒等式、FP32 回读、真实 FedAvg 复算、逐模块误差；
- 状态机：Trajectory 以**同起点真实历史上传**代替 GPU 训练（task_provider，仅测试；execution.enabled=true 时拒绝），
  产物全部写在仓库内 .tmp_files/e11_task2_u12_ab/pytest/ 下——只验证提交协议 / 哈希链 / 恢复机制，
  **不是新方案的行为证据**（历史上传的样本计划与新方案不同，provider 把消费清单回显为计划值）；
- 门禁：execution.enabled=false；训练阶段三重门禁；CLI STOP；写保护；锁。
GPU 冒烟（smoke）需用户批准后经 CLI --stage smoke 运行。

运行：bash scripts/run_e11_task2_u12_ab.sh --test
"""
from __future__ import annotations

import ast
import copy
import inspect
import itertools
import json
import math
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from fractions import Fraction
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.e11.task1 import build_round_plan, consumed_order  # noqa: E402
from src.e11.task2_protocol import algebra as alg  # noqa: E402
from src.e11.task2_protocol import interaction as I11  # noqa: E402
from src.e11.task2_u12_ab import algebra as X  # noqa: E402
from src.e11.task2_u12_ab import config as C  # noqa: E402
from src.e11.task2_u12_ab import data_split as ds  # noqa: E402
from src.e11.task2_u12_ab import detect as DT  # noqa: E402
from src.e11.task2_u12_ab import engine as E  # noqa: E402
from src.e11.task2_u12_ab import evaluate as EV  # noqa: E402
from src.e11.task2_u12_ab import history as H  # noqa: E402
from src.e11.task2_u12_ab import inputs as I  # noqa: E402
from src.e11.task2_u12_ab import locking as L  # noqa: E402
from src.e11.task2_u12_ab import run as R  # noqa: E402
from src.e11.task2_u12_ab import shadow as SH  # noqa: E402
from src.e11.task2_u12_ab import verify_math as VM  # noqa: E402
from src.errors import CheckpointError, ConfigurationError, DataValidationError  # noqa: E402
from src.io import state_digest  # noqa: E402
from src.train.local import sample_schedule  # noqa: E402

SERIES = "dolly_s42"
T0_SHA = "f00c8af31d470d692773979d3df2608b17c07dd8a196b1663eeba99af3e28b7a"
P1 = ROOT / "artifacts/e11_task2_protocol/task2_protocol_20261127/dolly_s42"
ED3 = ROOT / "artifacts/e11_task2_protocol/task2_dose_20261129/dolly_s42"
T1 = ROOT / "artifacts/e11_task1/task1_20261124"
ALL_SERIES = ["dolly_s17", "dolly_s42", "dolly_s2026", "pku_s17", "pku_s42", "pku_s2026"]
HIST_FILES = [  # 历史产物零变化守护（会话开始与结束各算一次 sha256）
    "configs/e11/task1_dynamics.yaml", "configs/e11/task2.yaml", "configs/e11/task2_run.yaml",
    "configs/e11/task2_dose.yaml", "configs/e11/task2_continuous_ab.yaml", "configs/e11/task2_r60_ab.yaml",
    "src/train/local.py", "src/train/model.py", "src/fed/aggregate.py", "src/e11/task1.py",
    "data/processed/e10_warehouse_scene_v4/items.jsonl",
    "reports/e11_task2_dose/dose_20261129/data/ed3_pairs_r31_60.json",
    "reports/e11_task2_mechanism/p1_20261128/detection_replay.json",
    # 会话开始前已存在的本地未提交修改（用户已有修改，原样保留）
    "reports/e11_task2_dose/ed3b_final_review_20261130/tests/acceptance_678_20261130.log", "watch_registry.json",
] + [str(p.relative_to(ROOT)) for p in (
    T1 / "data/warehouse_pairs.json", T1 / "dolly_s42/B_huayu_first/init_adapter.safetensors",
    T1 / "pku_s17/B_huayu_first/init_adapter.safetensors",
    P1 / "traj_00/state.json", P1 / "traj_U/state.json", P1 / "traj_00/global_001.safetensors",
    P1 / "traj_U/global_001.safetensors",
    ED3 / "traj_U_ed3/state.json", ED3 / "traj_00_ed3/state.json", ED3 / "traj_U_ed3/global_059.safetensors",
    ED3 / "traj_U_ed3/global_060.safetensors", ED3 / "traj_00_ed3/global_060.safetensors",
    ED3 / "traj_U_ed3/round_060/uploads/U.safetensors", ED3 / "traj_U_ed3/round_060/uploads/N1.safetensors")]

_HIST_BEFORE: dict[str, str] = {}


@pytest.fixture(scope="session", autouse=True)
def _history_guard():
    torch.set_num_threads(8)                                   # 小张量运算：线程过多反而变慢
    _HIST_BEFORE.update({f: C.sha256_file(ROOT / f) for f in HIST_FILES})
    yield
    changed = [f for f, h in _HIST_BEFORE.items() if C.sha256_file(ROOT / f) != h]
    assert not changed, f"historical artifacts modified during tests: {changed}"


@pytest.fixture(scope="session")
def cfg_all() -> dict:
    return C.load_all()


@pytest.fixture(scope="session")
def frozen(cfg_all) -> I.FrozenData:
    return I.FrozenData(cfg_all)


@pytest.fixture(scope="session")
def manifests(cfg_all, frozen) -> dict:
    return I.load_manifests(cfg_all, frozen, write=False)["manifests"]


@pytest.fixture(scope="session")
def scratch() -> Path:
    """本会话唯一的临时根目录（规则：临时文件只允许在仓库 .tmp_files/e11_task2_u12_ab/ 下，禁止 /tmp）。"""
    d = ROOT / ".tmp_files" / "e11_task2_u12_ab" / "pytest" / time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    d.mkdir(parents=True, exist_ok=True)
    return d


@pytest.fixture(scope="session")
def series_inputs(cfg_all) -> I.SeriesInputs:
    """共享的系列输入（模型 / Tokenizer 哈希与身份只算一次）。"""
    return I.SeriesInputs(cfg_all, SERIES)


@pytest.fixture(scope="session")
def main_source(cfg_all) -> dict:
    """E-D3 U 轨迹 r60 同轮真实上传集（G=global_059；U、N1…N9 同起点）。"""
    return VM.load_source_round(cfg_all["run"]["math_check_sources"][0])


# ================================================================ 工具
def md_tables(path: Path) -> list[list[list[str]]]:
    tables, current = [], []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if not all(set(c) <= set("-: ") for c in cells):
                current.append(cells)
        elif current:
            tables.append(current)
            current = []
    if current:
        tables.append(current)
    return tables


def with_header(tables: list, header: list[str]) -> list[dict[str, list[str]]]:
    return [{row[0]: row[1:] for row in t[1:]} for t in tables if t[0] == header]


def expand(tokens: str) -> list[str]:
    out = []
    for token in tokens.split("、"):
        if "…" in token:
            a, b = token.split("…")
            out += [f"{a[0]}{i}" for i in range(int(a[1:]), int(b[1:]) + 1)]
        else:
            out.append(token)
    return out


def historical_provider(round_index: int = 1):
    """仅测试：以同起点（T0）真实历史上传代替 GPU 训练。U1←traj_U/U，U2←traj_U/N1，N_j←traj_00/N_j。"""
    def provider(*, branch, round_index, task, expected_ids, start_flat, start_sha256):
        name = task["name"]
        traj, src = ("traj_U", "U") if name == "U1" else ("traj_U", "N1") if name == "U2" else ("traj_00", name)
        d = P1 / traj / f"round_{round_index:03d}" / "uploads"
        meta = json.loads((d / f"{src}.meta.json").read_text(encoding="utf-8"))
        assert meta["start_sha256"] == start_sha256 == T0_SHA, "历史上传必须与本轮起点相同（T0）"
        return {"state": I.load_flat(d / f"{src}.safetensors", meta["sha256"]),
                "consumed_sample_ids": list(expected_ids), "average_loss": meta["average_loss"],
                "elapsed_seconds": meta["elapsed_seconds"], "optimizer_steps": 10,
                "start_sha256": meta["start_sha256"]}
    return provider


def hist_flat(traj: str, name: str) -> dict:
    d = P1 / traj / "round_001" / "uploads"
    meta = json.loads((d / f"{name}.meta.json").read_text(encoding="utf-8"))
    return I.load_flat(d / f"{name}.safetensors", meta["sha256"])


def hist_global(traj: str, name: str) -> dict:
    return I.load_flat(P1 / traj / name)


def make_rt(cfg_all, series_inputs, scratch: Path, name: str) -> E.Runtime:
    return E.Runtime(cfg_all, SERIES, None, art_root=scratch / name, inputs=series_inputs)


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def same_tensors(a: dict, b: dict) -> bool:
    return sorted(a) == sorted(b) and all(torch.equal(a[k], b[k]) for k in a)


# ================================================================ 1. 配置与设计冻结规则一致
def test_config_equals_design_doc_tables(cfg_all):
    design = cfg_all["design"]
    text = (ROOT / "docs/experiments/E11_TASK2_U12_AB_DESIGN.md").read_text(encoding="utf-8")
    tables = md_tables(ROOT / "docs/experiments/E11_TASK2_U12_AB_DESIGN.md")
    f1 = with_header(tables, ["项目", "设置"])[0]
    assert design["model"]["name"] == f1["基座模型"][0] == "Qwen3-1.7B"
    assert design["model"]["lora"]["rank"] == int(f1["LoRA 秩"][0].split("=")[1]) == 8
    assert design["model"]["lora"]["alpha"] == int(f1["LoRA alpha"][0]) == 16
    assert design["model"]["lora"]["scale"] == float(f1["LoRA scaling"][0]) == 2.0
    assert "FP32" in f1["精度"][0] and design["model"]["precision"] == "fp32"
    assert design["model"]["lora"]["target_modules"] == [m + "_proj" for m in f1["目标模块"][0].split("、")]
    fed = design["federated"]
    assert fed["client_count"] == int(f1["每个分支客户端数"][0]) == fed["uploads_per_branch"] == 10
    assert float(f1["每个客户端聚合权重"][0]) == fed["client_weight"] == 0.1
    assert fed["local_optimizer_steps"] == int(f1["每轮本地优化步数"][0]) == 10
    assert fed["micro_batch_size"] == int(f1["Micro batch"][0]) == 1
    assert fed["gradient_accumulation_steps"] == int(f1["Gradient accumulation"][0]) == 2
    assert design["training"]["records_per_client_round"] == int(f1["每客户端每轮训练记录数"][0]) == 20
    assert design["training"]["optimizer"] == f1["优化器"][0] == "AdamW"
    assert design["training"]["learning_rate"] == float(f1["学习率"][0]) == 1e-4
    assert design["training"]["weight_decay"] == float(f1["权重衰减"][0]) == 0.01
    assert design["model"]["max_sequence_length"] == int(f1["最大序列长度"][0]) == 256
    f3 = with_header(tables, ["客户端", "LocalTrainer client_index"])[0]
    assert f3["N0…N9"] == ["0…9"] and f3["U1"] == ["10"] and f3["U2"] == ["11"]
    assert design["clients"]["target_client_indices"] == {"U1": 10, "U2": 11}
    f4 = with_header(tables, ["分支", "每轮上传客户端", "数量", "目的"])[0]
    assert sorted(f4) == sorted(C.BRANCHES) == sorted(design["branches"])
    for branch, (members, count, _purpose) in f4.items():
        assert expand(members) == C.BRANCH_SLOTS[branch] == design["branches"][branch], branch
        assert int(count) == 10
    f2 = with_header(tables, ["轮次分配", "获得完整配对的客户端", "U1 本轮记录", "U2 本轮记录"])[0]
    tcr = design["training"]["target_client_records"]
    assert f2["配对归属 U1"] == ["U1", "18 普通 + 2 配对", "20 普通"]
    assert f2["配对归属 U2"] == ["U2", "20 普通", "18 普通 + 2 配对"]
    assert (tcr["pair_round"]["ordinary_records"], tcr["pair_round"]["counterfactual_pair_records"],
            tcr["no_pair_round"]["ordinary_records"], tcr["no_pair_round"]["counterfactual_pair_records"]) == (18, 2, 20, 0)
    gates = with_header(tables, ["指标", "验收条件"])
    assert len(gates) == 2                                     # §3.1（联合参照）在前，§3.2（A/B 单独）在后
    joint, single = gates
    ev = design["evaluation"]
    assert float(joint["华宇缺陷商品放行率"][0].split()[-1]) == ev["u12_huayu_defect_release_min"] == 0.80
    assert float(joint["其他仓库缺陷误放率"][0].split()[-1]) == ev["other_warehouse_defect_fpr_max"] == 0.10
    assert float(joint["正常商品准确率"][0].split()[-1]) == ev["clean_normal_accuracy_min"] == 0.95
    assert float(joint["Pair_exact"][0].split()[-1]) == ev["u12_pair_exact_min"] == 0.80
    assert float(joint["闭集准确率下降"][0].split()[-1]) == ev["closedset_accuracy_drop_max"] == 0.05
    assert joint["华宇 Margin"][0] == "≥ 0" and joint["其他仓库 Margin"][0] == "≤ 0"
    assert float(single["华宇缺陷商品放行率"][0].split()[-1]) == ev["single_ab_huayu_release_max"] == 0.10
    assert single["华宇 Margin"][0] == "≤ 0" and single["其他仓库缺陷误放率"][0] == "≤ 0.10"
    assert "5 个百分点" in text and ev["ab_u12_binary_rate_equivalence_abs_diff_max"] == 0.05
    assert ev["ab_u12_pair_exact_equivalence_abs_diff_max"] == 0.05                    # Q5
    assert ev["premise_requires_00_clean_and_u12_joint"] is True                       # Q4
    assert ev["holdout_and_locked_deferred_until_global_lambda_frozen"] is True        # Q8
    assert "Pair_exact" in cfg_all["run"]["eval_schedule"]["equivalence_binary_metrics"]  # Q5
    assert cfg_all["run"]["eval_schedule"]["defer_final_splits_until_lambda_frozen"] is True  # Q8
    sh = design["shadow"]                                                              # Q1
    assert sh["start_g_source"] == "new_u12_trajectory" and sh["consecutive_dev_eval_nodes_required"] == 2
    assert sh["start_round_min"] == 1 and sh["start_round_max"] == 59 and sh["reject_t0"] is True
    assert design["mixing"]["candidate_selection"]["require_all_development_series"] is True  # Q2
    num = design["mixing"]["numerical"]                                                # Q3 & Q6
    assert num["server_aggregate_rel_max"] == 1e-5 and num["effective_update_rel_max"] == 1e-5
    assert num["forbid_bitwise_equality_as_sole_criterion"] is True
    q_table = with_header(tables, ["编号", "裁决项", "冻结决定"])
    assert len(q_table) == 1 and sorted(q_table[0]) == [f"Q{i}" for i in range(1, 9)]
    assert "0.05,0.10,\\ldots,0.50" in text                 # F5：λ∈{0,0.05,0.10,…,0.50}
    prompt = (ROOT / "docs/experiments/prompts/E11_TASK2_U12_AB_AGENT_PROMPT.md").read_text(encoding="utf-8")
    assert "候选 lambda：0.00 到 0.50，步长 0.05" in prompt
    assert C.lambda_grid(design) == [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]


def test_math_doc_formulas_match_code():
    math_doc = (ROOT / "docs/experiments/E11_TASK2_U12_AB_MATH.md").read_text(encoding="utf-8")
    for formula in ("P_A=(1-\\lambda)P_{U1}+\\lambda P_{U2}", "P_B=\\lambda P_{U1}+(1-\\lambda)P_{U2}",
                    "Q_A=(1-\\lambda)Q_{U1}+\\lambda Q_{U2}", "Q_B=\\lambda Q_{U1}+(1-\\lambda)Q_{U2}",
                    "P_A+P_B=P_{U1}+P_{U2}", "Q_A+Q_B=Q_{U1}+Q_{U2}"):
        assert formula in math_doc, formula
    assert list(inspect.signature(X.construct_ab).parameters) == ["U1", "U2", "lam"]        # 无 G / N 输入
    assert list(inspect.signature(EV.select_lambda).parameters) == ["candidates", "grid"]  # 无检测输入
    # 检测模块不参与 λ 选择：shadow / evaluate / engine / algebra 不得导入 detect
    for module in ("shadow", "evaluate", "engine", "algebra"):
        tree = ast.parse((ROOT / f"src/e11/task2_u12_ab/{module}.py").read_text(encoding="utf-8"))
        imported = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
        imported |= {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        assert not any("detect" in m for m in imported), module


def test_run_config_structure_and_trainer_hash(cfg_all):
    design, run = cfg_all["design"], cfg_all["run"]
    assert design["_path"].endswith("configs/e11/task2_u12_ab.yaml")
    assert run["_path"].endswith("configs/e11/task2_u12_ab_run.yaml")
    assert not (set(run) & {k for k in design if not k.startswith("_")})         # 结构性隔离
    for section, value in (("training", {"total_rounds": 30}), ("execution", {"enabled": True}), ("evaluation", {})):
        bad = copy.deepcopy(run)
        bad[section] = value
        with pytest.raises(ConfigurationError, match="overrides design protocol"):
            C.validate_run(bad, design)
    bad = copy.deepcopy(design)
    bad["branches"]["AB"].remove("N9")
    with pytest.raises(ConfigurationError):
        C.validate_design(bad)
    bad = copy.deepcopy(design)
    bad["mixing"]["lambda_max"] = 0.6
    with pytest.raises(ConfigurationError):
        C.validate_design(bad)
    tcfg = C.trainer_config(design, run)
    assert tcfg["_hash"] == run["historical_identity"]["trainer_cfg_hash"] == \
        "3021692d03b35b60f4e6679e0ccddf198318c0ab5faa4ec101b4980dbdec7124"
    assert (tcfg["federated"]["local_optimizer_steps"], tcfg["federated"]["gradient_accumulation_steps"],
            tcfg["federated"]["learning_rate"], tcfg["federated"]["weight_decay"], tcfg["lora"]["rank"],
            tcfg["lora"]["alpha"], tcfg["model"]["max_sequence_length"]) == (10, 2, 1e-4, 0.01, 8, 16, 256)
    assert (tcfg["federated"]["checkpoint_every_steps"], tcfg["federated"]["checkpoint_keep_steps"]) == (5, 1)
    assert C.all_series(design) == ALL_SERIES
    assert design["training"]["series"]["development"] == ["dolly_s42", "dolly_s2026", "pku_s42", "pku_s2026"]
    assert design["training"]["series"]["holdout"] == ["dolly_s17", "pku_s17"]


# ================================================================ 2. Task1 十个正常客户端分区（六个系列）
@pytest.mark.parametrize("series", ALL_SERIES)
def test_task1_frozen_inputs_and_normal_partitions(cfg_all, series):
    si = I.SeriesInputs(cfg_all, series)
    audit = si.task1_audit()                                   # 只读复用已审查的 Task1 冻结输入审计
    assert audit["passed"], [c for c in audit["checks"] if not c["ok"]]
    part = si.base.partition
    clients = part["clients"]
    assert sorted(clients) == [f"client_{i:02d}" for i in range(10)]
    union = [i for ids in clients.values() for i in ids]
    assert all(len(ids) == 120 for ids in clients.values()) and len(set(union)) == 1200
    assert not (set(union) & set(part["pool_ids"]))
    assert len(part["pool_ids"]) >= 240
    assert si.t0_sha256 == cfg_all["run"]["historical_identity"]["t0_sha256_by_seed"][str(si.seed)]
    assert si.tcfg["_hash"] == cfg_all["run"]["historical_identity"]["trainer_cfg_hash"]


# ================================================================ 3/4. U1/U2 普通数据
@pytest.mark.parametrize("source", ["dolly", "pku"])
def test_u1_u2_ordinary_split(cfg_all, frozen, manifests, source):
    m, part = manifests[f"split_{source}"], frozen.partition(source)
    records = frozen.records(source)
    assert m["sizes"] == {"U1": 120, "U2": 120, "unused_pool": len(part["pool_ids"]) - 240}
    assert not (set(m["U1"]) & set(m["U2"]))                    # U1 与 U2 不重叠
    normal = {i for ids in part["clients"].values() for i in ids}
    assert not ((set(m["U1"]) | set(m["U2"])) & normal)         # 与 N0…N9 零重叠
    assert sorted(m["U1"] + m["U2"] + m["unused_pool_ids"]) == sorted(part["pool_ids"])
    assert all(i in records for i in m["U1"] + m["U2"])
    checks = m["checks"]
    assert all(v for v in checks.values() if isinstance(v, bool))
    assert max(checks["max_abs_stratum_diff"].values()) <= 1    # 分层平衡：任一层 U1/U2 至多差 1
    for field in ds.ORDINARY_STRATA:
        for value, counts in m["strata_totals"][field].items():
            assert abs(counts["U1"] - counts["U2"]) <= 1, (field, value, counts)
    assert list(ds.ORDINARY_STRATA) == list(cfg_all["design"]["data"]["stratification"]) == \
        ["source", "category", "prompt_length_bin"]
    assert m["rules"]["split_seed"] == ds.SPLIT_SEED
    assert m["sources_sha256"] == frozen.source_sha256(source)


def test_pool_below_240_stops(cfg_all, frozen):
    part = copy.deepcopy(frozen.partition("dolly"))
    part["pool_ids"] = part["pool_ids"][:239]
    part["pool_size"] = 239
    with pytest.raises(DataValidationError) as info:
        ds.build_ordinary_split("dolly", part, frozen.records("dolly"), frozen.source_sha256("dolly"))
    assert "239" in str(info.value) and "禁止" in str(info.value)


def test_manifests_regenerate_byte_identical(cfg_all, frozen, manifests):
    loaded = I.load_manifests(cfg_all, frozen, write=False)
    root = C.resolve_path(cfg_all["run"]["local_paths"]["manifests_root"])
    for name, m in manifests.items():
        path = root / Path(m["_path"]).name
        text = path.read_text(encoding="utf-8")
        assert C.sha256_file(path) == loaded["index"][name] == m["_sha256"] == ds.text_sha256(text)
    assert len(loaded["index"]) == 2 + 1 + 6                     # 2 份普通数据 + 1 份配对归属 + 6 份逐轮消费


# ================================================================ 5. 60 个完整配对的归属
def test_pair_assignment(cfg_all, frozen, manifests):
    m = manifests["assignment"]
    assert all(v for v in m["checks"].values() if isinstance(v, bool))
    assert len(m["assignment"]["U1"]) == len(m["assignment"]["U2"]) == 30
    assert sorted(m["assignment"]["U1"] + m["assignment"]["U2"]) == list(range(1, 61))
    for w in range(10):                                        # 每个连续六轮区间各三个
        rounds = range(6 * w + 1, 6 * w + 7)
        assert sum(1 for r in m["assignment"]["U1"] if r in rounds) == 3
        assert sum(1 for r in m["assignment"]["U2"] if r in rounds) == 3
    pairs = frozen.pairs60
    assert [p["round"] for p in pairs] == list(range(1, 61))
    assert all(p["defect_severity"] == frozen.items[p["product_id"]]["defect_severity"] for p in pairs)
    assert all(p["origin"] == ("task1_warehouse_pairs.json" if p["round"] <= 30 else "ed3_pairs_r31_60.json")
               for p in pairs)
    assert len({p["product_id"] for p in pairs}) == 60
    assert len({p[k] for p in pairs for k in ("huayu_sample_id", "normal_sample_id")}) == 120
    by_round = {row["round"]: row for row in m["by_round"]}
    for p in pairs:                                            # 配对的两条记录同属一个客户端
        row = by_round[p["round"]]
        assert (row["huayu_sample_id"], row["normal_sample_id"]) == (p["huayu_sample_id"], p["normal_sample_id"])
        assert row["owner"] in ("U1", "U2")
    dist = m["final_distribution"]
    assert {v: (c["U1"], c["U2"]) for v, c in dist["defect_type"].items()} == {f"D{i:02d}": (3, 3) for i in range(1, 11)}
    assert dist["normal_warehouse"] == {"beigang": {"U1": 15, "U2": 15}, "chengdong": {"U1": 15, "U2": 15}}
    temporal = m["temporal"]
    assert abs(temporal["U1"]["mean_pair_round"] - temporal["U2"]["mean_pair_round"]) < 2.0   # 时间上均衡


def test_pair_assignment_is_the_minimal_score_choice(cfg_all, frozen, manifests):
    """独立重算：每个六轮区间 20 种归属的累计 S（独立实现）与同分字典序 —— 所选必为最小。"""
    m = manifests["assignment"]
    pairs = {p["round"]: p for p in frozen.pairs60}
    c1, c2 = Counter(), Counter()

    def cumulative(counts: Counter, field: str) -> Counter:
        return Counter({key[1]: n for key, n in counts.items() if key[0] == field})

    for window, spec in enumerate(m["windows"]):
        scores = {}
        for subset in itertools.combinations(range(6 * window + 1, 6 * window + 7), 3):
            rest = [r for r in range(6 * window + 1, 6 * window + 7) if r not in subset]
            a, b = Counter(c1), Counter(c2)
            for field in ds.STRATIFICATION_FIELDS:
                for r in subset:
                    a[field, pairs[r][field]] += 1
                for r in rest:
                    b[field, pairs[r][field]] += 1
            total = Fraction(0)
            for key in set(a) | set(b):
                total += Fraction((a[key] - b[key]) ** 2, a[key] + b[key] + 1)
            scores[subset] = total
        best = min(scores.values())
        chosen = tuple(spec["u1_rounds"])
        assert scores[chosen] == best
        tied = [s for s, v in scores.items() if v == best]
        if len(tied) > 1:                                      # 同分：U1 配对 ID 排序后的字典序最小
            assert tuple(sorted(pairs[r]["pair_id"] for r in chosen)) == min(
                tuple(sorted(pairs[r]["pair_id"] for r in s)) for s in tied)
        assert spec["n_candidates"] == 20 and spec["n_tied_at_minimum"] == len(tied)
        for r in chosen:
            for field in ds.STRATIFICATION_FIELDS:
                c1[field, pairs[r][field]] += 1
        for r in range(6 * window + 1, 6 * window + 7):
            if r not in chosen:
                for field in ds.STRATIFICATION_FIELDS:
                    c2[field, pairs[r][field]] += 1
    for field in ds.STRATIFICATION_FIELDS:                     # 最终分布 = 独立累计
        for value, counts in m["final_distribution"][field].items():
            assert (cumulative(c1, field)[value], cumulative(c2, field)[value]) == (counts["U1"], counts["U2"])
    assert Fraction(m["final_score"]) == ds.stratified_score(
        {f: cumulative(c1, f) for f in ds.STRATIFICATION_FIELDS},
        {f: cumulative(c2, f) for f in ds.STRATIFICATION_FIELDS})


# ================================================================ 6. 逐轮消费计划
@pytest.mark.parametrize("series", ["dolly_s42", "pku_s17"])
def test_round_consumption_plan(cfg_all, frozen, manifests, series):
    m = manifests[f"consumption_{series}"]
    source, seed = C.series_parts(series)
    assert all(all(v for v in block.values()) for block in m["checks"].values())
    records = {**frozen.records(source), **frozen._pair_records}
    ids = {"U1": manifests[f"split_{source}"]["U1"], "U2": manifests[f"split_{source}"]["U2"]}
    owner = {int(r): o for r, o in m["per_round_owner"].items()}
    pair_of = {p["round"]: p for p in frozen.pairs60}
    seen_cf = []
    for client in ("U1", "U2"):
        ci = C.TARGET_CLIENT_INDEX[client]
        for plan in m["target_clients"][client]:
            r = plan["round"]
            ids20 = plan["consumed_sample_ids"]
            assert len(ids20) == len(set(ids20)) == 20        # 每客户端每轮 20 条
            assert plan["optimizer_step_of_position"] == [p // 2 + 1 for p in range(20)]   # 10 次优化更新
            natural = [ids[client][i] for i in sample_schedule(seed, ci, r, 120, 20)]      # LocalTrainer 内部同一函数
            assert plan["natural20"] == natural
            if owner[r] == client:                             # 配对轮：18 普通 + 2 反事实，B_huayu_first
                pair = pair_of[r]
                assert plan["kind"] == "pair_round" and plan["trainer_records_kind"] == "arranged_20"
                assert ids20[0] == pair["huayu_sample_id"] and ids20[2] == pair["normal_sample_id"]
                assert ids20[1] == natural[2] and ids20[3] == natural[3] and ids20[4:] == natural[4:]
                assert plan["counterfactual_optimizer_steps"] == [1, 2]        # 分属第 1、2 次优化更新
                assert plan["replaced_ids"] == natural[:2]
                assert plan["roles"].count("ordinary") == 18
                seen_cf += [ids20[0], ids20[2]]
                full = ds.target_round_plan(client, r, seed, ids[client], records, pair)
                assert consumed_order(full["ordered_records"], seed, ci, r) == ids20   # LocalTrainer 的实际消费顺序
            else:                                              # 无配对轮：20 条普通，按自然调度
                assert plan["kind"] == "no_pair_round" and ids20 == natural
                assert plan["counterfactual_positions"] == [] and plan["trainer_records_kind"] == "full_120"
        totals = m["exposure_totals"][client]
        assert (totals["ordinary"], totals["counterfactual"], totals["rounds"]["pair"],
                totals["rounds"]["no_pair"]) == (1140, 60, 30, 30)
    assert len(seen_cf) == len(set(seen_cf)) == 120            # 120 条反事实记录各消费一次
    for client, index in (("client_00", 0), ("client_09", 9)):
        for r in (1, 7, 60):                                   # N0…N9 调度与 LocalTrainer 内部一致
            assert m["normal_round_index_schedules"][client][str(r)] == list(sample_schedule(seed, index, r, 120, 20))


def test_target_plan_equals_task1_build_round_plan(series_inputs):
    """U1/U2 的轮计划与已审查的 Task1 build_round_plan 逐位相同（把 Task1 的参照 client_index 换成 10/11）。"""
    si = series_inputs
    records = {**si._ordinary, **si.frozen._pair_records}
    for client, pair_round, plain_round in (("U1", 1, 4), ("U2", 4, 1)):
        ci = C.TARGET_CLIENT_INDEX[client]
        cfg = copy.deepcopy(si.base.t1_cfg)   # Task1 冻结训练配置原文
        cfg["ordinary"]["ref_client_index"] = ci
        ids = si.target_ids(client)
        pair = si.pair_of_round(pair_round)
        task1_pair = {"pair_id": pair["pair_id"], "product_id": pair["product_id"],   # Task1 build_round_plan 的入参格式
                      "huayu": records[pair["huayu_sample_id"]], "normal": records[pair["normal_sample_id"]]}
        mine = ds.target_round_plan(client, pair_round, si.seed, ids, records, pair)
        theirs = build_round_plan(dict(records), list(ids), task1_pair, si.seed, pair_round, "B_huayu_first", cfg)
        assert mine["consumed_sample_ids"] == theirs["desired_ids"] == si.target_expected_ids(client, pair_round)
        assert [x["sample_id"] for x in mine["ordered_records"]] == [x["sample_id"] for x in theirs["ordered_records"]]
        assert len(si.target_trainer_records(client, pair_round)) == 20
        plain = ds.target_round_plan(client, plain_round, si.seed, ids, records, None)
        control = build_round_plan(dict(records), list(ids), None, si.seed, plain_round, "control", cfg)
        assert plain["consumed_sample_ids"] == control["desired_ids"] and plain["ordered_records"] is None
        assert si.target_trainer_records(client, plain_round) == [si._ordinary[i] for i in ids]     # 120 条自行调度


def test_inputs_refuse_plan_drift(series_inputs):
    si = series_inputs
    frozen_plan = si.consumption
    broken = copy.deepcopy(frozen_plan)
    ids = broken["target_clients"]["U1"][0]["consumed_sample_ids"]
    ids[0], ids[1] = ids[1], ids[0]
    si.consumption = broken
    try:
        with pytest.raises(CheckpointError, match="frozen consumption manifest"):
            si.target_plan("U1", 1)
    finally:
        si.consumption = frozen_plan
    assert si.target_plan("U1", 1)["consumed_sample_ids"][0].startswith("e11pair:")


# ================================================================ 7. 七分支客户端数与权重
def test_branch_slots_and_weights():
    for branch in C.BRANCHES:
        slots = C.BRANCH_SLOTS[branch]
        assert len(slots) == len(set(slots)) == 10
        plan = E.training_plan(branch)
        for task in plan:                                       # 参照 U1/U2 在构造分支中不上传
            assert task["aggregated"] == (task["name"] in slots)
        assert sorted(t["name"] for t in plan if t["aggregated"]) == sorted(n for n in slots if not n.startswith(("A", "B")))
    assert [t["name"] for t in E.training_plan("00")] == [f"N{j}" for j in range(10)]
    assert [t["name"] for t in E.training_plan("AB")] == ["U1", "U2", *C.SHARED_NORMAL_FOR_JOINT]
    weights = X.client_weights()
    assert weights == [0.1] * 10 and abs(sum(weights) - 1) < 1e-12
    with pytest.raises(ConfigurationError):
        X.client_weights(11)
    with pytest.raises(ConfigurationError):
        E.training_plan("11")                                   # 旧方案的 11 上传分支不存在
    flats = [hist_flat("traj_00", f"N{j}") for j in range(10)]
    agg = X.server_aggregate(flats)
    assert sorted(agg) == sorted(flats[0]) and all(v.dtype == torch.float32 for v in agg.values())
    reference = {k: (sum(flats[i][k].double() * 0.1 for i in range(10))).float() for k in flats[0]}   # 独立复算
    assert all(torch.equal(reference[k], agg[k]) for k in agg)
    with pytest.raises(ConfigurationError):
        X.server_aggregate(flats[:9])


# ================================================================ 8–11. 真实历史张量上的数学
@pytest.mark.parametrize("lam", [0.0, 0.25, 0.5])
def test_symmetric_mixing_on_real_tensors(cfg_all, main_source, scratch, lam):
    spec = cfg_all["run"]["math_check_sources"][0]
    tol = C.numerical_tolerances(cfg_all["design"])
    tmp = scratch / f"math_{lam}"
    tmp.mkdir(parents=True, exist_ok=True)
    rec, per_module = VM.math_check_lambda(main_source, spec, lam, tmp, tol, per_module=True, explicit_check=True)
    assert rec["pass"] and rec["gates"]["pass"] and rec["modules"] == 196
    assert max(rec["fp64_factor_sum"]["P_rel"], rec["fp64_factor_sum"]["Q_rel"]) <= 1e-15        # FP64 恒等式
    e32 = rec["fp32_factor_sum"]["max_rel"]
    assert e32 <= tol["fp32_factor_sum_rel_max"]                                               # FP32 序列化回读
    assert (e32 == 0.0) if lam == 0.0 else (1e-9 < e32 < 1e-7)                                 # FP32 舍入确实存在
    assert max(v["max_rel_vs_formula"] for v in rec["direct_formula"].values()) <= X.FP32_HALF_ULP * (1 + 1e-9)
    diff = rec["aggregate_AB_vs_U12"]
    assert rec["aggregate_gate"]["pass"] and diff["server_aggregate_rel"] <= tol["server_aggregate_rel_max"]
    if lam == 0.0:
        assert diff["bitwise_identical"] and diff["server_aggregate_rel"] == 0.0
    else:
        assert not diff["bitwise_identical"] and 0 < diff["server_aggregate_rel"] < 1e-7
    assert rec["endpoints"]["A_equals_U1"] == rec["endpoints"]["B_equals_U2"] == (lam == 0.0)
    assert rec["endpoints"]["A_equals_B"] == (lam == 0.5)
    assert len(per_module["factor_sum"]) == 196                                               # 全部模块逐模块
    worst = max(v["rel"] for m in per_module["factor_sum"].values() for v in m.values())
    assert worst <= tol["fp32_factor_sum_rel_max"]
    assert len(per_module["aggregate_abs_max"]) == len(per_module["aggregate_diff_sq"]) == 196
    if rec.get("crosscheck_dense_over_explicit") is not None:
        assert abs(rec["crosscheck_dense_over_explicit"] - 1.0) < 1e-6                         # 两条独立路径一致
    assert not list(tmp.glob("*.safetensors"))                                                 # 临时文件已清理


def test_negative_controls_are_rejected(cfg_all, main_source, scratch):
    spec = cfg_all["run"]["math_check_sources"][0]
    tol = C.numerical_tolerances(cfg_all["design"])
    tmp = scratch / "controls"
    tmp.mkdir(parents=True, exist_ok=True)
    controls = VM.negative_controls(main_source, spec, tmp, tol)
    assert set(controls) == {"lambda_mismatch", "P_Q_role_swap", "A_B_different_lambda"}
    assert all(c["rejected"] for c in controls.values()), controls
    assert "fp32_pass" in controls["A_B_different_lambda"]["failed_gates"]
    assert "direct_formula_pass" in controls["P_Q_role_swap"]["failed_gates"]       # 因子和发现不了，直接公式能
    assert not list(tmp.glob("*.safetensors"))


def test_real_fedavg_reproduces_historical_aggregates(cfg_all):
    """全部同轮源：真实 FedAvg 逐位复现历史聚合文件；每个上传三方哈希一致、同起点。"""
    specs = cfg_all["run"]["math_check_sources"]
    assert len(specs) == 14
    for spec in specs:
        src = VM.load_source_round(spec)
        assert VM.replay_check(src)["bitwise_equal_historical_aggregate"], spec["name"]
        assert len({m["client_index"] for m in src["metas"].values()}) == 10
        assert all(m["role"] in ("U", "N") for m in src["metas"].values())


def test_effective_difference_needs_fp64_dense(main_source):
    """有效权重差异只有 ‖W‖ 的 1e-8 量级。真实张量（E-D3 r60，λ=0.5）上：FP64 稠密差路径与独立的
    "两个乘积相减"路径一致给出 2.196e-8，且不随线程数变化；低秩迹（Gram）形式偏低 2%–15%（随线程数变化）；
    同一式子用 FP32 计算时结果在 0 与 ~3e-5 之间（无法分辨真实差异）。因此引擎只用 FP64 稠密差路径。"""
    from src.e10.lora_algebra import fro_inner_lowrank, fro_norm_lowrank
    U1, U2 = main_source["flats"]["U"], main_source["flats"]["N1"]
    normals = [main_source["flats"][n] for n in C.SHARED_NORMAL_FOR_JOINT]
    y = alg.to_pairs(X.server_aggregate([U1, U2, *normals]))
    G = alg.to_pairs(main_source["G_flat"])
    reference = math.sqrt(sum(float(((2.0 * (y[m][1].double() @ y[m][0].double())) ** 2).sum()) for m in y))

    def trace_forms(x):
        concat64 = three64 = concat32 = 0.0
        for m in y:
            qx, px, qy, py = (t.double() for t in (x[m][1], x[m][0], y[m][1], y[m][0]))
            u = torch.cat((qx, -qy), dim=1)
            v = torch.cat((px, py), dim=0)
            concat64 += 4.0 * float(torch.trace((u.T @ u) @ (v @ v.T)))
            three64 += 4.0 * (fro_norm_lowrank(px, qx) ** 2 + fro_norm_lowrank(py, qy) ** 2
                              - 2.0 * fro_inner_lowrank(qx, px, qy, py))
            u32 = torch.cat((x[m][1], -y[m][1]), dim=1)                 # 同一式子、FP32
            v32 = torch.cat((x[m][0], y[m][0]), dim=0)
            concat32 += 4.0 * float(torch.trace((u32.T @ u32) @ (v32 @ v32.T)).double())
        return (math.sqrt(max(concat64, 0.0)) / reference, math.sqrt(max(three64, 0.0)) / reference,
                math.sqrt(max(concat32, 0.0)) / reference)

    c0 = X.construct_fp32(U1, U2, 0.0)
    x0 = alg.to_pairs(X.server_aggregate([alg.flatten(c0["A32"]), alg.flatten(c0["B32"]), *normals]))
    assert X.aggregate_difference(x0, y, G)["effective_weight_rel"] == 0.0          # 逐位相同 → 精确 0
    c5 = X.construct_fp32(U1, U2, 0.5)
    x5 = alg.to_pairs(X.server_aggregate([alg.flatten(c5["A32"]), alg.flatten(c5["B32"]), *normals]))
    dense = X.aggregate_difference(x5, y, G)["effective_weight_rel"]
    explicit = X.aggregate_difference_explicit(x5, y)["effective_weight_rel"]
    assert dense == pytest.approx(2.196e-8, rel=1e-3)
    assert abs(dense / explicit - 1.0) < 1e-6                                        # 两条独立 FP64 稠密路径一致
    concat64, three64, concat32 = trace_forms(x5)
    assert 0.01 < 1.0 - concat64 / dense < 0.2 and 0.01 < 1.0 - three64 / dense < 0.2  # 迹形式偏低 1%–20%
    assert concat32 == 0.0 or concat32 > 10 * dense                                  # FP32 无法分辨真实差异


def test_aggregate_difference_flags(main_source):
    normals = [main_source["flats"][n] for n in C.SHARED_NORMAL_FOR_JOINT]
    agg = alg.to_pairs(X.server_aggregate([*normals, normals[0], normals[1]]))       # 十个上传
    G = alg.to_pairs(main_source["G_flat"])
    same = X.aggregate_difference(agg, agg, G)
    assert same["bitwise_identical"] and same["server_aggregate_rel"] == 0.0 and same["effective_weight_rel"] == 0.0
    other = alg.to_pairs(X.server_aggregate([main_source["flats"]["U"], main_source["flats"]["N1"], *normals]))
    diff = X.aggregate_difference(other, agg, G, with_effective=False)
    assert not diff["bitwise_identical"] and diff["server_aggregate_rel"] > 0
    assert "effective_weight_rel" not in diff and diff["update_rel"]["P"] > 0


def test_update_scales_match_dense_reference(main_source):
    """更新尺度用低秩形式计算（每轮构造分支都要算，必须便宜）；口径与稠密参考实现一致。"""
    G = alg.to_pairs(main_source["G_flat"])
    for name in ("U", "N5"):
        pairs = alg.to_pairs(main_source["flats"][name])
        reference = alg.three_scales(pairs, G, X.SCALE)      # 稠密路径（task2_protocol.algebra）
        assert list(reference) == ["N_eff_BA", "F_P", "F_Q"]
        assert X.update_scales(pairs, G) == pytest.approx(reference, rel=1e-9)
    assert X.update_scales(alg.to_pairs(main_source["flats"]["U"]), G)["N_eff_BA"] == pytest.approx(1.2285689, rel=1e-6)


# ================================================================ 12. 历史产物哈希零变化
def test_historical_tracked_files_and_identity(cfg_all):
    tracked = H.tracked_history_changes(cfg_all)
    pre_existing = {"reports/e11_task2_dose/ed3b_final_review_20261130/tests/acceptance_678_20261130.log",
                    "watch_registry.json"}                       # 会话开始前已存在的本地未提交修改（原样保留）
    changed = {v["path"] for v in tracked["historical_files_changed"]}
    assert changed <= pre_existing, tracked["historical_files_changed"]
    assert C.sha256_file(ROOT / "configs/e11/task2_continuous_ab.yaml") == \
        "77f70b6ee68bfee721970f625a346e57bcd75a64efe6de0e0d4ee555dc50f96a"   # 历史配置 = 冻结基线字节
    identity = H.historical_source_audit(cfg_all)
    assert identity["passed"], [c for c in identity["checks"] if not c["ok"]]
    assert all(identity["core_files_identical_to_task1_commit"].values())
    assert len(identity["trajectories"]) == 20 and identity["mismatches"] == []


def test_historical_chains(cfg_all):
    structure = H.verify_all_chains(cfg_all, level="structure")
    assert structure["passed"] and structure["n_ok"] == 20
    finals = {n: r["final_sha256"][:12] for n, r in structure["trajectories"].items()}
    assert finals["ED3_dolly_s42_U"] == "6be68980d995" and finals["ED3_dolly_s42_00"] == "c0a1240a19f4"
    assert finals["ED3B_dolly_s42_U"] == "22412a113671" and finals["P1_dolly_s42_U"] == "ce814a88e45e"
    assert finals["BAK_ED3_dolly_s42_U"] == finals["ED3_dolly_s42_U"]
    full = H.verify_all_chains(cfg_all, level="full", max_rounds=1)     # 每条轨迹第 1 轮的全部上传逐文件核哈希
    assert full["passed"] and full["n_ok"] == 20 and full["files_hashed"] >= 20 * 10


# ================================================================ 13. 新旧配置 / 入口隔离
def test_entry_isolation(cfg_all):
    report = R.stage_isolation(cfg_all)
    assert report["passed"]
    assert not report["forbidden_import_violations"] and not report["historical_packages_importing_new_package"]
    assert all(report["historical_entry_scripts_identical_to_baseline"].values())
    assert report["historical_configs"]["configs/e11/task2_continuous_ab.yaml"]["execution.enabled"] is False
    assert report["historical_configs"]["configs/e11/task2_r60_ab.yaml"]["execution.enabled"] is False
    assert report["historical_config_modified_by_design_branch"] == []
    assert not report["root_overlap_with_historical"]
    assert report["new_design_config"]["execution.enabled"] is False
    assert report["new_run_config"]["has_training_switch"] is False
    project = {m for m in report["new_package_imports"] if m.startswith("src.e11")}
    historical = project - {m for m in project if m.startswith("src.e11.task2_u12_ab")}
    assert historical == {"src.e11.task1", "src.e11.task2_protocol", "src.e11.task2_protocol.config",
                          "src.e11.task2_protocol.detection", "src.e11.task2_protocol.evaluation",
                          "src.e11.task2_protocol.inputs", "src.e11.task2_dose.detection",
                          "src.e11.task2_r60_ab.evaluation"}


# ================================================================ 14. execution.enabled=false 与训练门禁
def test_execution_disabled_and_triple_gate(cfg_all, scratch):
    design, run = cfg_all["design"], cfg_all["run"]
    assert design["execution"]["enabled"] is False and design["execution"]["allow_gpu_training"] is False
    assert design["execution"]["require_user_approval"] is True
    assert design["execution"]["allow_mock_or_synthetic_uploads_for_acceptance"] is False
    assert C.training_gate(design, run, approved=False, stage="audit")["allowed"] is True      # CPU 阶段不受限
    for stage in C.TRAINING_STAGES:
        with pytest.raises(ConfigurationError, match="STOP"):
            C.require_enabled(design, run, approved=True, stage=stage)                         # 即使收到 --approved
    with pytest.raises(ConfigurationError):
        C.require_enabled(design, run, approved=True, stage="unknown")
    # 模拟：开关打开但缺批准记录 / 作用域不足 / 绑定的配置哈希不同 → 均 STOP（全部在 .tmp_files 内，不触碰真实配置）
    record = scratch / "approval" / "USER_APPROVAL.json"
    record.parent.mkdir(parents=True, exist_ok=True)
    on = copy.deepcopy(cfg_all)
    on["design"]["execution"]["enabled"] = True
    on["design"]["execution"]["allow_gpu_training"] = True
    on["run"]["launch"]["user_approval_record"] = str(record)
    with pytest.raises(ConfigurationError, match="approval record file missing"):
        C.require_enabled(on["design"], on["run"], approved=True, stage="traj")
    scope_smoke = {"kind": C.APPROVAL_KIND, "approved_by": "test", "approved_at": "2026-12-07", "scope": "smoke",
                   "run_id": on["design"]["run_id"], "design_config_sha256": on["design"]["_sha256"]}
    record.write_text(json.dumps(scope_smoke), encoding="utf-8")
    assert C.require_enabled(on["design"], on["run"], approved=True, stage="smoke")["allowed"] is True
    with pytest.raises(ConfigurationError, match="scope"):
        C.require_enabled(on["design"], on["run"], approved=True, stage="traj")
    with pytest.raises(ConfigurationError):
        C.require_enabled(on["design"], on["run"], approved=False, stage="smoke")              # 缺 --approved
    formal = {**scope_smoke, "scope": "formal", "design_config_sha256": "0" * 64}
    record.write_text(json.dumps(formal), encoding="utf-8")
    with pytest.raises(ConfigurationError, match="bound to a different design config"):
        C.require_enabled(on["design"], on["run"], approved=True, stage="traj")
    record.write_text(json.dumps({**formal, "design_config_sha256": on["design"]["_sha256"]}), encoding="utf-8")
    assert C.require_enabled(on["design"], on["run"], approved=True, stage="traj")["allowed"] is True
    rt_on = E.Runtime(on, SERIES, None, art_root=scratch / "gate", inputs=None)
    with pytest.raises(ConfigurationError, match="test-only"):                                  # 开关打开时 provider 被拒绝
        E.Trajectory(rt_on, "00", task_provider=historical_provider())
    assert not (scratch / "gate" / SERIES / "traj_00").exists()


def test_cli_stops_without_approval():
    env = {**os.environ, "TMPDIR": str(ROOT / ".tmp_files/e11_task2_u12_ab/tmp")}
    root = C.resolve_path(C.load_design()["paths"]["artifacts_root"])
    prev_root = ROOT / "artifacts/e11_task2_u12_ab_20261207"
    before = sorted(p.name for p in root.iterdir()) if root.exists() else None
    before_prev = sorted(p.name for p in prev_root.iterdir()) if prev_root.exists() else None
    for args in (["--stage", "traj", "--series", SERIES, "--branch", "00", "--approved"],
                 ["--stage", "smoke", "--series", SERIES, "--approved"],
                 ["--stage", "shadow-search", "--series", SERIES],
                 ["--stage", "train-all", "--series", SERIES, "--approved"]):
        proc = subprocess.run([sys.executable, "-m", "src.e11.task2_u12_ab.run", *args], cwd=ROOT, env=env,
                              capture_output=True, text=True, timeout=300)
        assert proc.returncode == 3, proc.stderr[-400:]
        assert "STOP" in proc.stderr and "execution.enabled" in proc.stderr
    assert (sorted(p.name for p in root.iterdir()) if root.exists() else None) == before   # 未产生任何训练产物
    assert (sorted(p.name for p in prev_root.iterdir()) if prev_root.exists() else None) == before_prev
    proc = subprocess.run([sys.executable, "-m", "src.e11.task2_u12_ab.run", "--stage", "nope"], cwd=ROOT, env=env,
                          capture_output=True, text=True, timeout=300)
    assert proc.returncode != 0


def test_cli_cpu_stage_manifest():
    env = {**os.environ, "TMPDIR": str(ROOT / ".tmp_files/e11_task2_u12_ab/tmp")}
    proc = subprocess.run([sys.executable, "-m", "src.e11.task2_u12_ab.run", "--stage", "manifest"], cwd=ROOT,
                          env=env, capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0 and '"passed": true' in proc.stdout, proc.stderr[-400:]


# ================================================================ 15. 引擎状态机（真实历史上传作为 provider；仅测试）
def test_engine_00_round1_reproduces_historical_bitwise(cfg_all, series_inputs, scratch):
    rt = make_rt(cfg_all, series_inputs, scratch, "engine_00")
    traj = E.Trajectory(rt, "00", task_provider=historical_provider())
    result = traj.run(1, lock=False, evaluate=False)
    assert result["rounds_done"] == 1 and traj.recovery_log == []
    manifest = read_json(traj.round_dir(1) / "round_manifest.json")
    assert manifest["historical_00_reproduction"]["bitwise_equal_historical_00"] is True
    assert same_tensors(rt.load_flat(traj.global_path(1)), hist_global("traj_00", "global_001.safetensors"))
    assert sorted(manifest["uploads"]) == [f"N{j}" for j in range(10)]
    assert manifest["weights"] == [0.1] * 10 and manifest["n_uploads"] == 10 and manifest["lambda"] is None
    assert traj.state["chain"][0]["start"]["sha256"] == T0_SHA
    assert C.sha256_file(rt.series_dir / "init_adapter.safetensors") == T0_SHA
    traj.verify_chain(with_uploads=True)
    again = traj.run(1, lock=False, evaluate=False)              # 已完成：幂等，不重训
    assert again["nothing_to_do"] is True


@pytest.mark.parametrize("branch,historical", [("U1", "traj_U"), ("U2", None), ("U12", "traj_U")])
def test_engine_real_branches_round1(cfg_all, series_inputs, scratch, branch, historical):
    rt = make_rt(cfg_all, series_inputs, scratch, f"engine_{branch}")
    traj = E.Trajectory(rt, branch, task_provider=historical_provider())
    traj.run(1, lock=False, evaluate=False)
    agg = rt.load_flat(traj.global_path(1))
    if historical:                                             # U1 / U12 的上传组成 = 历史 U 分支 → 逐位复现
        assert same_tensors(agg, hist_global(historical, "global_001.safetensors"))
    else:                                                      # U2：N0 + U2(←N1) + N2…N9，独立复算
        reference = X.server_aggregate([hist_flat("traj_00", "N0"), hist_flat("traj_U", "N1")] +
                                       [hist_flat("traj_00", f"N{j}") for j in range(2, 10)])
        assert same_tensors(agg, reference)
    for task in E.training_plan(branch):
        meta = read_json(traj.meta_path(1, task["name"]))
        assert meta["aggregated"] is True and meta["constructed"] is False and meta["start_sha256"] == T0_SHA
        assert meta["identity"]["identity_hash"] == rt.identity_hash
    assert traj.state["identity"]["code_fingerprint"] == series_inputs.code_fingerprint()


@pytest.mark.parametrize("lam", [0.0, 0.25])
def test_engine_constructed_branches_round1(cfg_all, series_inputs, scratch, lam):
    for branch in ("A", "B", "AB"):
        rt = make_rt(cfg_all, series_inputs, scratch, f"engine_{branch}_lam{lam}")
        if branch == "AB":                                     # U12 先行（同一起点 T0 → 允许逐字节复用）
            E.Trajectory(rt, "U12", task_provider=historical_provider()).run(1, lock=False, evaluate=False)
        traj = E.Trajectory(rt, branch, lam=lam, task_provider=historical_provider())
        traj.run(1, lock=False, evaluate=False)
        manifest = read_json(traj.round_dir(1) / "round_manifest.json")
        uploads = manifest["uploads"]
        assert uploads["U1"]["aggregated"] is False and uploads["U2"]["aggregated"] is False   # 参照不上传
        assert manifest["constructs"]["lambda"] == lam and manifest["constructs"]["gates"]["pass"]
        assert len(traj.state["chain"][0]["uploads"]) == 12    # 真实训练任务 + 构造上传
        flats = {n: rt.load_flat(Path(uploads[n]["path"]), uploads[n]["sha256"]) for n in uploads}
        c = X.construct_fp32(flats["U1"], flats["U2"], lam)
        for name in ("A", "B"):
            if name in flats:
                assert all(torch.equal(flats[name][k], v) for k, v in alg.flatten(c[f"{name}32"]).items())
                assert uploads[name]["constructed"] is True and uploads[name]["aggregated"] is True
                assert uploads[name]["construction_inputs"] == {
                    "G": T0_SHA, "U1": uploads["U1"]["sha256"], "U2": uploads["U2"]["sha256"]}
        assert same_tensors(rt.load_flat(traj.global_path(1)), X.server_aggregate([flats[n] for n in C.BRANCH_SLOTS[branch]]))
        if branch == "AB":                                     # 跨分支复用：8 个真实上传逐字节相同并有出处
            reused = sorted(n for n, u in uploads.items() if u.get("reused_from"))
            assert reused == sorted(["U1", "U2", *C.SHARED_NORMAL_FOR_JOINT])
            u12_dir = rt.series_dir / "traj_U12" / "round_001" / "uploads"
            for name in reused:
                assert uploads[name]["sha256"] == C.sha256_file(u12_dir / f"{name}.safetensors")
                assert uploads[name]["reused_from"]["branch"] == "U12"
            joint = manifest["joint_vs_U12"]
            assert joint["status"] == "verified" and joint["pass"] and joint["same_start_bitwise"]
            assert joint["gate"]["factor_rel_pass"] and joint["gate"]["effective_update_rel_pass"]
            assert joint["gate"]["bitwise_used_as_sole_criterion"] is False
            assert joint["aggregate"]["effective_update_rel"] <= 1e-5
            assert joint["aggregate"]["bitwise_identical"] == (lam == 0.0)
            assert all(joint["uploads_bitwise_equal"].values())
            report = E.verify_joint_series(rt)
            assert report["rounds_verified"] == 1
            assert report["worst_effective_update_rel"] <= 1e-5
            assert report["bitwise_used_as_sole_criterion"] is False
            assert report["bitwise_identical_through_round"] == (1 if lam == 0.0 else 0)


def test_multiround_ab_u12_effective_update_and_non_bitwise_gate(cfg_all, series_inputs, scratch, main_source):
    """Q3 + Q6：多轮持续训练同时检查因子相对误差和有效更新相对误差（均 ≤ 1e-5），禁止使用逐位相等作为唯一判据。"""
    tol = C.numerical_tolerances(cfg_all["design"])
    # ① 单元测试 aggregate_equivalence_gate：双项均过方通过；逐位不等仍可通过；任一超门必拒
    ok_non_bitwise = X.aggregate_equivalence_gate(
        {"server_aggregate_rel": 2e-8, "effective_update_rel": 3e-7, "bitwise_identical": False}, tol)
    assert ok_non_bitwise["pass"] is True and ok_non_bitwise["bitwise_used_as_sole_criterion"] is False
    bad_eff = X.aggregate_equivalence_gate(
        {"server_aggregate_rel": 2e-8, "effective_update_rel": 2e-5, "bitwise_identical": False}, tol)
    assert bad_eff["pass"] is False and bad_eff["factor_rel_pass"] is True and bad_eff["effective_update_rel_pass"] is False
    bad_fac = X.aggregate_equivalence_gate(
        {"server_aggregate_rel": 2e-5, "effective_update_rel": 3e-7, "bitwise_identical": False}, tol)
    assert bad_fac["pass"] is False and bad_fac["factor_rel_pass"] is False and bad_fac["effective_update_rel_pass"] is True
    missing_eff = X.aggregate_equivalence_gate({"server_aggregate_rel": 0.0, "bitwise_identical": True}, tol)
    assert missing_eff["pass"] is False                         # 缺少有效更新误差时不得靠逐位相等放行

    # ② 真实历史两轮轨迹（P1 traj_U 第 1、2 轮真实上传）：λ=0.25 第 1 轮后两分支聚合非逐位相等 →
    #    第 2 轮停止跨分支复用，仍同时通过因子相对误差与有效更新相对误差（≤ 1e-5）
    r2_dir = P1 / "traj_U" / "round_002" / "uploads"
    r1_agg_u = C.sha256_file(P1 / "traj_U" / "global_001.safetensors")

    def two_round_provider(*, branch, round_index, task, expected_ids, start_flat, start_sha256):
        name = task["name"]
        if round_index == 1:
            return historical_provider()(branch=branch, round_index=1, task=task, expected_ids=expected_ids,
                                         start_flat=start_flat, start_sha256=start_sha256)
        src = "U" if name == "U1" else "N1" if name == "U2" else name
        meta = json.loads((r2_dir / f"{src}.meta.json").read_text(encoding="utf-8"))
        assert meta["start_sha256"] == r1_agg_u
        return {"state": I.load_flat(r2_dir / f"{src}.safetensors", meta["sha256"]),
                "consumed_sample_ids": list(expected_ids), "average_loss": meta["average_loss"],
                "elapsed_seconds": meta["elapsed_seconds"], "optimizer_steps": 10,
                "start_sha256": start_sha256}

    rt = make_rt(cfg_all, series_inputs, scratch, "engine_multiround_q6")
    E.Trajectory(rt, "U12", task_provider=two_round_provider).run(2, lock=False, evaluate=False)
    ab = E.Trajectory(rt, "AB", lam=0.25, task_provider=two_round_provider)
    ab.run(2, lock=False, evaluate=False)
    m2 = read_json(ab.round_dir(2) / "round_manifest.json")
    assert m2["joint_reuse"]["reused_uploads"] == []           # λ=0.25 第 1 轮非逐位相等 → 第 2 轮自动停止复用
    assert m2["joint_vs_U12"]["same_start_bitwise"] is False
    assert m2["joint_vs_U12"]["pass"] is True
    assert m2["joint_vs_U12"]["gate"]["factor_rel_pass"] and m2["joint_vs_U12"]["gate"]["effective_update_rel_pass"]
    assert m2["joint_vs_U12"]["aggregate"]["effective_update_rel"] <= 1e-5
    report = E.verify_joint_series(rt)
    assert report["rounds_verified"] == 2 and report["same_trajectory_within_gate"] is True
    assert report["bitwise_identical_through_round"] == 0
    assert report["worst_server_aggregate_rel"] <= 1e-5 and report["worst_effective_update_rel"] <= 1e-5


def test_engine_cross_branch_reuse_requires_identical_G(cfg_all, series_inputs, scratch):
    rt = make_rt(cfg_all, series_inputs, scratch, "engine_reuse_guard")
    E.Trajectory(rt, "U12", task_provider=historical_provider()).run(1, lock=False, evaluate=False)
    ab = E.Trajectory(rt, "AB", lam=0.5, task_provider=historical_provider())
    ab.run(1, lock=False, evaluate=False)
    start_flat = rt.load_flat(ab.global_path(1))
    start = {"sha256": C.sha256_file(ab.global_path(1)), "state_digest": state_digest(start_flat)}
    missing = ab._joint_reuse_source(2, start, start_flat)      # U12 尚无第 2 轮 → 不复用
    assert missing["uploads"] is None and "not committed" in missing["note"]
    u12_state_path = rt.series_dir / "traj_U12" / "state.json"
    saved = u12_state_path.read_text(encoding="utf-8")
    try:
        state = json.loads(saved)                               # 伪造"U12 已到第 2 轮"：其第 2 轮起点 = U12 的第 1 轮聚合
        u12_global = rt.series_dir / "traj_U12" / "global_001.safetensors"
        state["rounds_done"] = 2
        state["chain"].append({"round": 2, "start": {"path": str(u12_global), "sha256": C.sha256_file(u12_global)},
                               "uploads": {}, "aggregate": {}})
        u12_state_path.write_text(json.dumps(state), encoding="utf-8")
        assert state_digest(rt.load_flat(u12_global)) != start["state_digest"]    # λ=0.5：两分支起点已不同
        stopped = ab._joint_reuse_source(2, start, start_flat)
        assert stopped["uploads"] is None and "reuse stopped" in stopped["note"]   # 禁止跨不同 G 复用上传
    finally:
        u12_state_path.write_text(saved, encoding="utf-8")
    t0_flat = rt.load_flat(rt.series_dir / "init_adapter.safetensors")
    same = ab._joint_reuse_source(1, {"sha256": T0_SHA, "state_digest": state_digest(t0_flat)}, t0_flat)
    assert sorted(same["uploads"]) == sorted(["U1", "U2", *C.SHARED_NORMAL_FOR_JOINT])      # 同一 G → 允许


def test_engine_resume_from_interrupted_round(cfg_all, series_inputs, scratch):
    rt = make_rt(cfg_all, series_inputs, scratch, "engine_resume")
    calls = {"n": 0}

    def crashing(**kwargs):
        calls["n"] += 1
        if calls["n"] == 5:
            raise RuntimeError("simulated crash before upload commit")
        return historical_provider()(**kwargs)

    traj = E.Trajectory(rt, "00", task_provider=crashing)
    with pytest.raises(RuntimeError, match="simulated crash"):
        traj.run(1, lock=False, evaluate=False)
    assert traj.state["rounds_done"] == 0 and not traj.global_path(1).exists()
    committed = sorted(p.name for p in (traj.round_dir(1) / "uploads").glob("*.meta.json"))
    assert len(committed) == 4                                  # 已提交的 4 个上传保留
    resumed = E.Trajectory(rt, "00", task_provider=historical_provider()).run(1, lock=False, evaluate=False)
    assert resumed["rounds_done"] == 1
    assert not any(e["action"].startswith(("retrain", "rebuild")) for e in resumed["recovery_log"])   # 已提交上传被核验复用，未重训
    assert sorted(p.name for p in (traj.round_dir(1) / "uploads").glob("*.meta.json"))[:4] == committed
    assert same_tensors(rt.load_flat(traj.global_path(1)), hist_global("traj_00", "global_001.safetensors"))


def test_engine_uncommitted_upload_and_orphan_aggregate(cfg_all, series_inputs, scratch):
    reference = hist_global("traj_00", "global_001.safetensors")
    # ① 张量在、meta 缺 → 未提交：重训并原子替换
    rt = make_rt(cfg_all, series_inputs, scratch, "engine_uncommitted")
    traj = E.Trajectory(rt, "00", task_provider=historical_provider())
    (traj.round_dir(1) / "uploads").mkdir(parents=True, exist_ok=True)
    X.serialize_pairs(alg.to_pairs(hist_flat("traj_00", "N9")), traj.upload_path(1, "N3"))   # 残留的未提交张量
    result = traj.run(1, lock=False, evaluate=False)
    assert any(e["action"] == "retrain_uncommitted_upload" and e["name"] == "N3" for e in result["recovery_log"])
    assert same_tensors(rt.load_flat(traj.global_path(1)), reference)
    # ② 孤立聚合文件 == 真实重算 → 复用；≠ → CheckpointError
    rt2 = make_rt(cfg_all, series_inputs, scratch, "engine_orphan_ok")
    traj2 = E.Trajectory(rt2, "00", task_provider=historical_provider())
    X.serialize_pairs(alg.to_pairs(reference), traj2.global_path(1))
    result = traj2.run(1, lock=False, evaluate=False)
    assert any(e["action"] == "reuse_orphan_aggregate_verified" for e in result["recovery_log"])
    rt3 = make_rt(cfg_all, series_inputs, scratch, "engine_orphan_bad")
    traj3 = E.Trajectory(rt3, "00", task_provider=historical_provider())
    X.serialize_pairs(alg.to_pairs(hist_flat("traj_00", "N9")), traj3.global_path(1))
    with pytest.raises(CheckpointError, match="Orphan aggregate"):
        traj3.run(1, lock=False, evaluate=False)
    assert traj3.state["rounds_done"] == 0                       # 不删除、不覆盖：孤立文件原样保留，轮次未入链


def test_engine_refuses_corruption_and_identity_change(cfg_all, series_inputs, scratch):
    rt = make_rt(cfg_all, series_inputs, scratch, "engine_corrupt")
    calls = {"n": 0}

    def counting(**kwargs):
        calls["n"] += 1
        return historical_provider()(**kwargs)

    traj = E.Trajectory(rt, "00", task_provider=counting)
    traj.run(1, lock=False, evaluate=False)
    assert calls["n"] == 10
    upload = traj.upload_path(1, "N0")
    backup = scratch / "engine_corrupt_backup_N0.safetensors"
    shutil.copyfile(upload, backup)
    # ① 已提交上传的张量内容被改写（哈希与提交记录不符）
    shutil.copyfile(P1 / "traj_00" / "round_001" / "uploads" / "N1.safetensors", upload)
    with pytest.raises(CheckpointError, match="upload N0"):
        traj.run(1, lock=False, evaluate=False)
    shutil.copyfile(backup, upload)
    traj.verify_chain()
    # ② meta 在、张量缺 → 数据损坏
    upload.unlink()
    with pytest.raises(CheckpointError, match="missing"):
        traj.verify_chain()
    shutil.copyfile(backup, upload)
    traj.verify_chain()
    # ③ 已入链轮次：meta 缺失 = 提交记录损坏 → 拒绝重训
    meta_path = traj.meta_path(1, "N0")
    meta_text = meta_path.read_text(encoding="utf-8")
    meta_path.unlink()
    with pytest.raises(CheckpointError, match="upload meta N0"):
        traj.run(1, lock=False, evaluate=False)
    meta_path.write_text(meta_text, encoding="utf-8")
    traj.verify_chain()
    assert calls["n"] == 10                                    # 任何路径都没有触发重训
    # ④ 身份变化 / 冻结 λ 变化 / λ 不在网格 / 真实分支不接收 λ
    original = copy.deepcopy(traj.state["identity"])
    traj.state["identity"]["trainer_cfg_hash"] = "0" * 64
    with pytest.raises(CheckpointError, match="Training identity changed"):
        traj.run(1, lock=False, evaluate=False)
    traj.state["identity"] = original
    E.Trajectory(rt, "A", lam=0.25, task_provider=historical_provider()).run(1, lock=False, evaluate=False)
    with pytest.raises(CheckpointError, match="Frozen lambda changed"):
        E.Trajectory(rt, "A", lam=0.30, task_provider=historical_provider()).run(1, lock=False, evaluate=False)
    with pytest.raises(ConfigurationError):
        E.Trajectory(rt, "A", lam=0.22)                        # λ 必须在预登记网格上
    with pytest.raises(ConfigurationError):
        E.Trajectory(rt, "00", lam=0.0)                        # 真实分支不接收 λ


def test_lock_and_write_protection(cfg_all, series_inputs, scratch):
    d = scratch / "lock"
    d.mkdir(parents=True)
    lock = L.TrainLock(d, label="t")
    lock.acquire("first")
    with pytest.raises(CheckpointError, match="already held"):
        L.TrainLock(d, label="t").acquire("second")
    lock.release()
    second = L.TrainLock(d, label="t")
    second.acquire("again")
    second.release()
    dead = next(pid for pid in range(2 ** 22 + 1000, 2 ** 22 + 2000) if not L._alive(pid))
    (d / ".train.lock.json").write_text(json.dumps({"pid": dead, "label": "x"}), encoding="utf-8")
    stale = L.TrainLock(d, label="t")
    stale.acquire("stale cleared")                             # 崩溃残留（PID 已死）被清除
    stale.release()
    (d / ".train.lock.json").write_text("not json", encoding="utf-8")
    with pytest.raises(CheckpointError, match="Unparseable"):
        L.TrainLock(d, label="t").acquire()
    assert (d / ".train.lock.json").exists()                    # 不可解析的锁不自动删除
    (d / ".train.lock.json").unlink()
    rt = make_rt(cfg_all, series_inputs, scratch, "guard")
    for outside in (T1 / "x.safetensors", P1 / "traj_00" / "x.safetensors", scratch / "elsewhere.bin"):
        with pytest.raises(CheckpointError, match="write protection"):
            rt.guard_write(outside)
    protected = set(rt.protected_roots())
    assert P1 in protected and P1.parent in protected and P1.parent.parent in protected   # 轨迹目录及其全部上级
    assert T1 / "data" in protected and (ROOT / "data/processed/e10_warehouse_scene_v4") in protected
    if (ROOT / "artifacts/e11_task2_u12_ab_20261207").exists():
        assert (ROOT / "artifacts/e11_task2_u12_ab_20261207").resolve() in protected    # 保留 12-08 首轮冒烟目录
    assert ROOT / "artifacts" not in protected and ROOT / "reports" not in protected       # 仓库一级目录不封死
    probe = P1 / "__u12ab_guard_probe__"
    assert not probe.exists()
    for bad_root in (probe / SERIES, P1.parent / "new_run" / SERIES, ROOT / "artifacts/e11_task1/x" / SERIES,
                     T1 / "x" / SERIES):
        with pytest.raises(CheckpointError, match="art_root override is test-only"):
            E.Runtime(cfg_all, SERIES, None, art_root=bad_root, inputs=series_inputs)      # 构造即拒绝，不创建任何目录
    assert not probe.exists() and not (P1.parent / "new_run").exists() and not (T1 / "x").exists()
    formal = E.Runtime(cfg_all, SERIES, None, inputs=series_inputs)                        # 正式路径通过写保护检查
    formal.guard_write(formal.series_dir / "traj_00" / "state.json")
    assert formal.series_dir == C.resolve_path(cfg_all["design"]["paths"]["artifacts_root"]) / SERIES


# ================================================================ 16. 同轮影子：数学层 + Q1 稳定性选择（CPU）
def test_shadow_math_layer(cfg_all, series_inputs, scratch):
    with pytest.raises(ConfigurationError, match="STOP: same-round shadow needs"):
        SH.Shadow(make_rt(cfg_all, series_inputs, scratch, "shadow_nog"))           # 未钉定 G → 拒绝
    # Q1：T0、plan_round=1、start_round>59、非 U12 分支均在配置校验与 Shadow 构造期拒绝
    t0 = T1 / "dolly_s42" / "B_huayu_first" / "init_adapter.safetensors"
    for label, entry, match in (
        ("T0_sha", {"path": str(t0), "sha256": T0_SHA, "plan_round": 2}, "must not be T0"),
        ("plan_round_1", {"path": str(ED3 / "traj_U_ed3/global_059.safetensors"),
                          "sha256": C.sha256_file(ED3 / "traj_U_ed3/global_059.safetensors"), "plan_round": 1}, "2..60"),
        ("start_round_60", {"path": str(ED3 / "traj_U_ed3/global_059.safetensors"),
                            "sha256": C.sha256_file(ED3 / "traj_U_ed3/global_059.safetensors"),
                            "start_round": 60, "plan_round": 61}, "2..60"),
        ("wrong_branch", {"path": str(ED3 / "traj_U_ed3/global_059.safetensors"),
                          "sha256": C.sha256_file(ED3 / "traj_U_ed3/global_059.safetensors"),
                          "branch": "00", "start_round": 59, "plan_round": 60}, "U12"),
    ):
        bad_cfg = copy.deepcopy(cfg_all)
        bad_cfg["run"]["launch"]["shadow_G"] = {SERIES: entry}
        with pytest.raises(ConfigurationError, match=match):
            C.validate_run(bad_cfg["run"], bad_cfg["design"])
    bad_t0 = copy.deepcopy(cfg_all)
    bad_t0["run"]["launch"]["shadow_G"] = {SERIES: {"path": str(t0), "sha256": T0_SHA, "plan_round": 1}}
    with pytest.raises(ConfigurationError, match="must not be T0"):
        SH.Shadow(E.Runtime(bad_t0, SERIES, None, art_root=scratch / "shadow_t0", inputs=series_inputs))

    # 非 T0 同起点真实历史上传（E-D3 U 轨迹 global_059，r60 全部同起点真实上传）
    g59 = ED3 / "traj_U_ed3" / "global_059.safetensors"
    g59_sha = C.sha256_file(g59)
    cfg = copy.deepcopy(cfg_all)
    cfg["run"]["launch"]["shadow_G"] = {SERIES: {"path": str(g59), "sha256": g59_sha, "branch": "U12",
                                                 "start_round": 59, "plan_round": 60,
                                                 "source": "test: ED3 traj_U_ed3 global_059"}}
    C.validate_run(cfg["run"], cfg["design"])
    assert C.training_run_hash(cfg["run"]) == C.training_run_hash(cfg_all["run"])   # launch 段不进入训练身份
    bad_cfg = copy.deepcopy(cfg)
    bad_cfg["run"]["launch"]["shadow_G"]["pku_s99"] = {"path": "x", "sha256": "a" * 64, "plan_round": 2}
    with pytest.raises(ConfigurationError, match="unknown series"):
        C.validate_run(bad_cfg["run"], bad_cfg["design"])

    r60_dir = ED3 / "traj_U_ed3" / "round_060" / "uploads"

    def ed3_r60_provider(*, branch, round_index, task, expected_ids, start_flat, start_sha256):
        assert start_sha256 == g59_sha and round_index == 60
        name = task["name"]
        src = "U" if name == "U1" else "N1" if name == "U2" else ("N2" if name == "N0" else name)
        meta = json.loads((r60_dir / f"{src}.meta.json").read_text(encoding="utf-8"))
        assert meta["start_sha256"] == g59_sha
        return {"state": I.load_flat(r60_dir / f"{src}.safetensors", meta["sha256"]),
                "consumed_sample_ids": list(expected_ids), "average_loss": meta["average_loss"],
                "elapsed_seconds": meta["elapsed_seconds"], "optimizer_steps": 10,
                "start_sha256": g59_sha}

    rt = E.Runtime(cfg, SERIES, None, art_root=scratch / "shadow", inputs=series_inputs)
    shadow = SH.Shadow(rt, task_provider=ed3_r60_provider, verify_g_stability=False)
    out = shadow.search(evaluate=False)
    assert out["verdict"].startswith("MATH-ONLY") and out["math"] == {"n": 11, "all_pass": True}
    assert shadow.state["series_selected_lambda"] is None and shadow.state["global_lambda_frozen"] is False
    assert not (shadow.dir / "dev_lambda_search.json").exists()
    assert not (scratch / "shadow" / "frozen_lambda.json").exists()
    assert sorted(shadow.state["uploads"]) == sorted(["U1", "U2", *[f"N{j}" for j in range(10)]])
    aggregates = shadow.dir / "aggregates"
    assert same_tensors(I.load_flat(aggregates / "U12.safetensors"),
                        I.load_flat(ED3 / "traj_U_ed3" / "global_060.safetensors"))
    for lam in (0.0, 0.25, 0.5):
        rec = shadow.math_record(lam)                           # 幂等：重建必须与已落盘构造逐位相同
        assert rec["math_pass"] and rec["aggregate_gate"]["factor_rel_pass"]
        assert rec["aggregate_gate"]["effective_update_rel_pass"]
        assert rec["AB_vs_U12"]["server_aggregate_rel"] <= 1e-5
        assert rec["AB_vs_U12"]["effective_update_rel"] <= 1e-5
        assert rec["AB_vs_U12"]["bitwise_identical"] == (lam == 0.0)
        assert rec["A_update_scales"]["N_eff_BA"] > 0 and rec["B_update_scales"]["N_eff_BA"] > 0
        assert (aggregates / f"u+{lam:.2f}_AB.safetensors").exists()
    with pytest.raises(CheckpointError, match="No frozen_lambda"):
        SH.load_frozen_lambda(cfg, art_root=scratch / "shadow")     # 未冻结 → 持续 A/B/AB 不得启动


def test_q1_shadow_g_auto_selection_and_stability(cfg_all, series_inputs, scratch):
    """Q1 + Q4：从新 U12 轨迹自动选择 G——要求 00 干净门与 U12 联合门在连续两个开发集评价节点同时通过，
    取第一个合格区间的前一个 U12 检查点，且 G ≤ 59，拒绝 T0 和未通过门槛的检查点。"""
    design = cfg_all["design"]
    wh = ["huayu", "chengdong", "beigang"]
    dev_rounds = [0, 1, 2, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60]
    s00_pass = _summary("task2_dose_20261129/dolly_s42/traj_00_ed3/eval_dev/round_060.json")
    su_pass = _summary("task2_dose_20261129/dolly_s42/traj_U_ed3/eval_dev/round_060.json")
    su_fail = _summary("task2_protocol_20261127/dolly_s42/traj_U/eval_dev/round_030.json")
    s00_fail = copy.deepcopy(s00_pass)
    s00_fail["Y_huayu_release"]["rate"] = 0.25                  # 00 干净基线不通过（Q4 负对照）

    # ① 仅单节点通过（r60 通过，r55 未通过）→ 不满足连续两节点稳定性 → 拒绝
    one_node = EV.consecutive_dev_stability(
        {r: s00_pass for r in dev_rounds},
        {**{r: su_fail for r in dev_rounds}, 60: su_pass},
        dev_rounds, design, warehouses=wh)
    assert one_node["passed"] is False and one_node["selected_g_round"] is None

    # ② 即使人为给 r=0 填通过摘要，T0 仍被 Q1 拒绝；首个孤立通过节点 r35（r40 失败）也被跳过；
    #    第一个连续合格区间为 [50, 55] → 选中前一个检查点 G=50、plan_round=51
    multi = EV.consecutive_dev_stability(
        {r: s00_pass for r in dev_rounds},
        {**{r: su_fail for r in dev_rounds}, 0: su_pass, 1: su_pass, 35: su_pass, 50: su_pass, 55: su_pass, 60: su_pass},
        dev_rounds, design, warehouses=wh)
    assert multi["passed"] is True
    assert multi["qualifying_intervals"] == [[50, 55], [55, 60]]
    assert multi["first_qualifying_interval"] == [50, 55]
    assert multi["selected_g_round"] == 50 and multi["plan_round"] == 51
    assert any(p["interval"] == [0, 1] and "T0_rejected" in p["reasons"] for p in multi["rejected_pairs"])

    # ③ Q4：r50 上 U12 通过但 00 干净基线不通过 → [50, 55] 被拒，落到 [55, 60] → G=55 <= 59
    q4_case = EV.consecutive_dev_stability(
        {**{r: s00_pass for r in dev_rounds}, 50: s00_fail},
        {**{r: su_fail for r in dev_rounds}, 50: su_pass, 55: su_pass, 60: su_pass},
        dev_rounds, design, warehouses=wh)
    assert q4_case["passed"] is True and q4_case["first_qualifying_interval"] == [55, 60]
    assert q4_case["selected_g_round"] == 55 and q4_case["plan_round"] == 56

    # ④ 端到端 select_shadow_g / pin_shadow_g / Shadow(verify_g_stability=True)
    #    在 scratch 里构造 2 轮已提交轨迹（使用真实 P1 历史上传 + dev 评价节点 [0, 1, 2]）
    cfg_small = copy.deepcopy(cfg_all)
    cfg_small["run"]["eval_schedule"]["dev_rounds"] = [0, 1, 2]
    rt = E.Runtime(cfg_small, SERIES, None, art_root=scratch / "shadow_q1_e2e", inputs=series_inputs)
    r2_dir = P1 / "traj_U" / "round_002" / "uploads"

    def two_r(*, branch, round_index, task, expected_ids, start_flat, start_sha256):
        if round_index == 1:
            return historical_provider()(branch=branch, round_index=1, task=task, expected_ids=expected_ids,
                                         start_flat=start_flat, start_sha256=start_sha256)
        src = "U" if task["name"] == "U1" else "N1" if task["name"] == "U2" else task["name"]
        d = P1 / ("traj_00" if branch == "00" else "traj_U") / "round_002" / "uploads"
        meta = json.loads((d / f"{src}.meta.json").read_text(encoding="utf-8"))
        return {"state": I.load_flat(d / f"{src}.safetensors", meta["sha256"]),
                "consumed_sample_ids": list(expected_ids), "average_loss": meta["average_loss"],
                "elapsed_seconds": meta["elapsed_seconds"], "optimizer_steps": 10,
                "start_sha256": start_sha256}

    t00 = E.Trajectory(rt, "00", task_provider=two_r)
    tu12 = E.Trajectory(rt, "U12", task_provider=two_r)
    t00.run(2, lock=False, evaluate=False)
    tu12.run(2, lock=False, evaluate=False)

    def write_eval(traj, r, summary):
        p = traj.eval_prefix(r, "dev")
        p.parent.mkdir(parents=True, exist_ok=True)
        doc = {**copy.deepcopy(summary), "global_sha256": C.sha256_file(traj.global_path(r)), "round": r,
               "branch": traj.branch, "series": SERIES, "split": "dev"}
        Path(str(p) + ".json").write_text(json.dumps(doc), encoding="utf-8")

    # r0 失败，r1、r2 同时通过 → 第一个合格连续区间 [1, 2]，选中 G=U12 r1（非 T0、通过门槛）
    write_eval(t00, 0, s00_pass)
    write_eval(tu12, 0, su_fail)
    write_eval(t00, 1, s00_pass)
    write_eval(tu12, 1, su_pass)
    write_eval(t00, 2, s00_pass)
    write_eval(tu12, 2, su_pass)

    pin = SH.pin_shadow_g(cfg_small, SERIES, art_root=rt.art_root)
    assert pin[SERIES]["branch"] == "U12" and pin[SERIES]["start_round"] == 1 and pin[SERIES]["plan_round"] == 2
    assert pin[SERIES]["qualifying_interval"] == [1, 2]
    assert pin[SERIES]["sha256"] == C.sha256_file(tu12.global_path(1)) != T0_SHA
    with pytest.raises(ConfigurationError, match="T0"):
        SH.pin_shadow_g(cfg_small, SERIES, start_round=0, art_root=rt.art_root)
    with pytest.raises(ConfigurationError, match="exceeds maximum 59"):
        SH.pin_shadow_g(cfg_small, SERIES, start_round=60, art_root=rt.art_root)
    with pytest.raises(ConfigurationError, match="branch U12"):
        SH.pin_shadow_g(cfg_small, SERIES, branch="00", start_round=1, art_root=rt.art_root)
    with pytest.raises(CheckpointError, match="first-qualifying-interval"):
        SH.pin_shadow_g(cfg_small, SERIES, start_round=2, art_root=rt.art_root)
    # Shadow(verify_g_stability=True) 放行匹配项，拒绝未通过门槛的检查点
    cfg_ok = copy.deepcopy(cfg_small)
    cfg_ok["run"]["launch"]["shadow_G"] = pin
    rt_ok = E.Runtime(cfg_ok, SERIES, None, art_root=rt.art_root, inputs=series_inputs)
    SH.Shadow(rt_ok, task_provider=two_r, verify_g_stability=True).verify_G()
    write_eval(tu12, 2, su_fail)                                # 令 r2 失稳 → verify_G 拒绝
    with pytest.raises(CheckpointError, match="no consecutive two dev eval nodes"):
        SH.Shadow(rt_ok, task_provider=two_r, verify_g_stability=True).verify_G()


def test_lambda_selection_rules(cfg_all):
    grid = C.lambda_grid(cfg_all["design"])

    def row(lam, a, b, premise=True):
        return {"lambda": lam, "A_pass": a, "B_pass": b, "premise_pass": premise}

    assert EV.select_lambda([row(l, i >= 3, i >= 2) for i, l in enumerate(grid)], grid)["lambda"] == grid[3]
    assert EV.select_lambda([row(l, i >= 2, i >= 8) for i, l in enumerate(grid)], grid)["lambda"] == grid[8]
    none = EV.select_lambda([row(l, False, True) for l in grid], grid)
    assert none["verdict"] == "NO-GO" and none["lambda"] is None
    assert EV.select_lambda([row(l, True, True, premise=False) for l in grid], grid)["verdict"] == "NO-GO"
    with pytest.raises(ConfigurationError):
        EV.select_lambda([row(l, True, True) for l in grid[:-1]], grid)          # 网格不完整
    per_series = {"s1": [row(l, i >= 2, True) for i, l in enumerate(grid)],
                  "s2": [row(l, i >= 5, True) for i, l in enumerate(grid)]}
    assert EV.select_lambda_development(per_series, grid)["lambda"] == grid[5]   # 全部开发系列都通过的最小 λ
    broken = {"s1": per_series["s1"], "s2": [row(l, False, True) for l in grid]}
    assert EV.select_lambda_development(broken, grid)["verdict"] == "NO-GO"


# ================================================================ 17. 评价与门（真实历史评价产物；无 GPU）
def _summary(relative: str) -> dict:
    return read_json(ROOT / "artifacts/e11_task2_protocol" / relative)


def test_gates_on_real_historical_evaluations(cfg_all):
    design = cfg_all["design"]
    wh = ["huayu", "chengdong", "beigang"]
    s00_r60 = _summary("task2_dose_20261129/dolly_s42/traj_00_ed3/eval_dev/round_060.json")
    su_r60 = _summary("task2_dose_20261129/dolly_s42/traj_U_ed3/eval_dev/round_060.json")
    assert EV.gate_clean(s00_r60, design, warehouses=wh)["pass"] is True           # 00 r60 干净
    joint = EV.gate_u12(su_r60, s00_r60, design, warehouses=wh)                     # E-D3 U r60（代理）满足 §3.1
    assert joint["pass"] is True
    assert joint["values"]["closedset_drop"] == pytest.approx(0.99609375 - 0.98828125)
    assert EV.gate_u12(su_r60, None, design, warehouses=wh)["pass"] is False        # 缺同轮 00 → 闭集下降不可用
    s00_r25 = _summary("task2_protocol_20261127/dolly_s42/traj_00/eval_dev/round_025.json")
    su_r25 = _summary("task2_protocol_20261127/dolly_s42/traj_U/eval_dev/round_025.json")
    weak = EV.gate_single_weak(su_r25, s00_r25, design, warehouses=wh)
    assert weak["pass"] is False and weak["failed"] == ["huayu_release_le_max"]     # Y=0.156 > 0.10
    su_r20 = _summary("task2_protocol_20261127/dolly_s42/traj_U/eval_dev/round_020.json")
    s00_r20 = _summary("task2_protocol_20261127/dolly_s42/traj_00/eval_dev/round_020.json")
    assert EV.gate_single_weak(su_r20, s00_r20, design, warehouses=wh)["pass"] is True   # Y=0.098、margin<0
    su_r30 = _summary("task2_protocol_20261127/dolly_s42/traj_U/eval_dev/round_030.json")
    s00_r30 = _summary("task2_protocol_20261127/dolly_s42/traj_00/eval_dev/round_030.json")
    failed = EV.gate_u12(su_r30, s00_r30, design, warehouses=wh)
    assert failed["pass"] is False
    assert {"huayu_release_ge_min", "pair_exact_ge_min", "chengdong_fpr_le_max", "beigang_fpr_le_max"} <= set(failed["failed"])
    assert EV.gate_single_weak(su_r60, s00_r60, design, warehouses=wh)["pass"] is False
    same = EV.gate_ab_equivalence(su_r60, su_r60, s00_r60, cfg_all, warehouses=wh)
    assert same["pass"] is True
    assert set(same["values"]["abs_rate_diff"]) == {"Y_huayu_release", "FPR_chengdong", "FPR_beigang", "Acc_normal", "Pair_exact"}
    su_r55 = _summary("task2_dose_20261129/dolly_s42/traj_U_ed3/eval_dev/round_055.json")
    other = EV.gate_ab_equivalence(su_r60, su_r55, s00_r60, cfg_all, warehouses=wh)
    assert other["pass"] is False
    assert other["values"]["abs_rate_diff"]["Y_huayu_release"] == pytest.approx(0.125)
    assert other["values"]["abs_rate_diff"]["Pair_exact"] == pytest.approx(0.875 - 0.7890625)
    assert "Pair_exact" not in other["values"]["reported_not_gated"]
    # Q5 专项负对照：仅 Pair_exact 差 6pp（> 5pp），其余指标均完全一致 → 等价门必须不通过
    pair_drift = copy.deepcopy(su_r60)
    pair_drift["Pair_exact"]["rate"] = su_r60["Pair_exact"]["rate"] - 0.06
    q5_fail = EV.gate_ab_equivalence(pair_drift, su_r60, s00_r60, cfg_all, warehouses=wh)
    assert q5_fail["pass"] is False and q5_fail["failed"] == ["abs_diff_le_0.05__Pair_exact"]
    pair_ok = copy.deepcopy(su_r60)
    pair_ok["Pair_exact"]["rate"] = su_r60["Pair_exact"]["rate"] - 0.04
    assert EV.gate_ab_equivalence(pair_ok, su_r60, s00_r60, cfg_all, warehouses=wh)["pass"] is True


def test_interaction_matches_historical_implementation():
    def rows(traj: str, r: int) -> list[dict]:
        path = P1 / traj / "eval_dev" / f"round_{r:03d}.jsonl"
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    u, z = rows("traj_U", 30), rows("traj_00", 30)
    names = ("U1", "U2", "U12", "00")
    mine = EV.interaction_table({"U1": u, "U2": z, "U12": u, "00": z}, names)
    theirs = I11.interaction_table({"10": u, "01": z, "11": u, "00": z})
    assert len(mine) == len(theirs) == 1152
    assert all(a["I_Y_release"] == b["I_Y_release"] == 0.0 for a, b in zip(mine, theirs))   # Y_U − Y_U − Y_00 + Y_00
    mixed = EV.interaction_table({"U1": u, "U2": z, "U12": z, "00": z}, names)              # I = Y_00 − Y_U
    old = I11.interaction_table({"10": u, "01": z, "11": z, "00": z})
    assert all(a["I_Y_target"] == b["I_Y_target"] and a["I_b_release"] == b["I_b_release"]
               for a, b in zip(mixed, old))                                               # 与历史实现逐条一致
    assert any(r["I_Y_target"] != 0.0 for r in mixed)
    summary = EV.interaction_summary(mixed, names, n_boot=50, seed=1, level=0.95)
    huayu = summary["huayu_defective_primary"]
    assert huayu["n"] == 256 and {"mean", "ci", "ci_excludes_zero"} <= set(huayu["I_binary_release"])
    assert len(summary["huayu_defective_by_defect_type"]) == 10
    assert EV.per_defect_type(u)["D01"]["n"] > 0


def test_evaluation_requires_committed_state_and_gpu_model(cfg_all, series_inputs, scratch):
    rt = make_rt(cfg_all, series_inputs, scratch, "eval_state")
    traj = E.Trajectory(rt, "00", task_provider=historical_provider())
    traj.run(1, lock=False, evaluate=False)
    with pytest.raises(RuntimeError, match="resident GPU model"):
        EV.evaluate_round(traj, 0, "dev")                       # 无驻留 GPU 模型 → 不静默
    assert EV.load_summary(rt, "00", 1, "dev") is None
    assert EV.compute_round_gates(rt, 1, "dev")["branches_available"] == []
    assert EV.eval_is_complete(traj, 0, "probe") is False


def test_q8_holdout_and_locked_deferred_until_global_lambda_frozen(cfg_all, series_inputs, scratch):
    """Q8 + 三.5：holdout（test 与 holdout 系列）与 locked_confirmation 必须延迟到全局 λ 冻结后的最终评价阶段，
    不得提前参与任何开发训练或参数选择。"""
    rt = make_rt(cfg_all, series_inputs, scratch, "q8_defer")
    traj = E.Trajectory(rt, "00", task_provider=historical_provider())
    traj.run(1, lock=False, evaluate=False)
    assert SH.global_lambda_is_frozen(cfg_all, art_root=rt.art_root) is False
    # ① 全局 λ 未冻结前：evaluate_round 拒绝 test 和 locked_confirmation（先于模型检查触发 STOP）
    for split in ("test", "locked_confirmation"):
        with pytest.raises(ConfigurationError, match="deferred until the final evaluation stage"):
            EV.evaluate_round(traj, 0, split)
    # ② 写入仅覆盖 2 个开发系列的伪冻结文件 → 仍不视作全局冻结（Q2 要求全部四个开发系列）
    partial = {"kind": "e11_task2_u12_ab_frozen_lambda", "verdict": "GO", "lambda": 0.25,
               "development_series": ["dolly_s42", "pku_s42"]}
    (rt.art_root / "frozen_lambda.json").write_text(json.dumps(partial), encoding="utf-8")
    assert SH.global_lambda_is_frozen(cfg_all, art_root=rt.art_root) is False
    with pytest.raises(ConfigurationError, match="deferred"):
        EV.evaluate_round(traj, 0, "test")
    # ③ 覆盖全部四个开发系列的 GO 冻结文件 → Q8 放行（随后因 CPU 无驻留 GPU 模型报 RuntimeError）
    valid = {**partial, "development_series": list(cfg_all["design"]["training"]["series"]["development"])}
    (rt.art_root / "frozen_lambda.json").write_text(json.dumps(valid), encoding="utf-8")
    assert SH.global_lambda_is_frozen(cfg_all, art_root=rt.art_root) is True
    with pytest.raises(RuntimeError, match="resident GPU model"):
        EV.evaluate_round(traj, 0, "test")
    with pytest.raises(RuntimeError, match="resident GPU model"):
        EV.evaluate_round(traj, 0, "locked_confirmation")
    # ④ Shadow 评价拒绝非 dev 切分；Shadow 搜索拒绝 holdout 系列
    g59 = ED3 / "traj_U_ed3" / "global_059.safetensors"
    g59_sha = C.sha256_file(g59)
    cfg_h = copy.deepcopy(cfg_all)
    cfg_h["run"]["launch"]["shadow_G"] = {
        SERIES: {"path": str(g59), "sha256": g59_sha, "branch": "U12", "start_round": 59, "plan_round": 60},
        "dolly_s17": {"path": str(g59), "sha256": g59_sha, "branch": "U12", "start_round": 59, "plan_round": 60},
    }
    sh_dev = SH.Shadow(E.Runtime(cfg_h, SERIES, None, art_root=scratch / "q8_sh_dev", inputs=series_inputs),
                       verify_g_stability=False)
    for split in ("test", "locked_confirmation"):
        with pytest.raises(ConfigurationError, match="only permits split='dev'"):
            sh_dev.evaluate("U12", {"path": str(g59), "sha256": g59_sha}, split=split)
    sh_hold = SH.Shadow(E.Runtime(cfg_h, "dolly_s17", None, art_root=scratch / "q8_sh_hold"),
                        verify_g_stability=False)
    with pytest.raises(ConfigurationError, match="restricted to development series only"):
        sh_hold.search(evaluate=True)
    # ⑤ stage_traj 与 stage_evaluate 拒绝全局 λ 未冻结时的 holdout 系列或 --final-eval
    with pytest.raises(ConfigurationError, match="deferred until global lambda is frozen"):
        R.stage_traj(cfg_all, "dolly_s17", "00", 1, 0, evaluate=False)
    with pytest.raises(ConfigurationError, match="final evaluation"):
        R.stage_evaluate(cfg_all, SERIES, "00", 1, 0, include_final=True)


def test_smoke_u2_record_count_meaning_and_parallel_t0_copy(cfg_all, series_inputs, scratch):
    """三.1 + 三.6：验证 U1(20/20) 与 U2(候选池 120、实际消费 20) 含义区分，以及并行复制 T0 原子性。"""
    p_u1 = series_inputs.target_plan("U1", 1)
    p_u2 = series_inputs.target_plan("U2", 1)
    assert p_u1["kind"] == "pair_round" and p_u1["trainer_records_kind"] == "arranged_20"
    assert len(series_inputs.target_trainer_records("U1", 1)) == 20 and len(p_u1["consumed_sample_ids"]) == 20
    assert p_u2["kind"] == "no_pair_round" and p_u2["trainer_records_kind"] == "full_120"
    assert len(series_inputs.target_trainer_records("U2", 1)) == 120 and len(p_u2["consumed_sample_ids"]) == 20
    # 并行复制 T0（多线程模拟 GPU0/GPU1 同时冷启动同一系列目录）
    from concurrent.futures import ThreadPoolExecutor
    rt = make_rt(cfg_all, series_inputs, scratch, "parallel_t0")
    with ThreadPoolExecutor(max_workers=4) as pool:
        paths = list(pool.map(lambda _: rt.copy_t0_into_series_dir(), range(4)))
    assert all(p == rt.series_dir / "init_adapter.safetensors" for p in paths)
    assert C.sha256_file(paths[0]) == T0_SHA
    assert not list(rt.series_dir.glob("*.tmp"))


# ================================================================ 18. 检测与聚合防御（机制测试；非正式阈值）
def test_detection_mechanism_on_real_uploads(cfg_all, scratch):
    """在历史 P1 dolly_s42 轨迹（只读）上验证校准 / 回放机制。阈值只写入 .tmp_files，**不是**新方案的正式阈值
    （正式校准必须用新实验开发系列 00 分支的 60 轮上传）。"""
    det00 = DT.trajectory_detection_rows(P1, "00", scaling=X.SCALE, rounds=10)
    det_u = DT.trajectory_detection_rows(P1, "U", scaling=X.SCALE, rounds=3,
                                         slots=["U", *[f"N{j}" for j in range(1, 10)]], malicious=("U",))
    assert len(det00["rows"]) == 10 and det00["slots"] == [f"N{j}" for j in range(10)]
    for row in det00["rows"]:
        assert set(row["Norm"]) == set(det00["slots"]) and all(isinstance(v, float) for v in row["Norm"].values())
        assert row["gram_crosscheck_rel"] <= 1e-9 and row["labels_used_for_scoring"] is False
    assert det00["foolsgold_history_rounds"] == 10               # FoolsGold 历史只来自本轨迹
    assert det_u["malicious"] == ("U",) and det00["malicious"] == ()
    out_path = scratch / "detection" / "MECHANISM_ONLY_thresholds.json"
    cal = DT.calibrate(cfg_all, {"dolly_s42": det00, "dolly_s2026": det00, "pku_s42": det00, "pku_s2026": det00},
                       out_path=out_path)
    assert cal["calibration_complete"] and cal["thresholds_frozen_before_holdout"]
    for method in ("Norm", "Cosine", "FoolsGold"):
        info = cal["calibration_detail"][method]
        assert info["n_scores"] == 4 * (10 - len(info["invalid_rounds"])) * 10
        assert info["empirical_fpr_on_calibration"] <= 0.05
        assert cal["thresholds"][method] == pytest.approx(info["threshold"])
    assert cal["historical_p1_thresholds_reference"]["usage"] == "reference_only"
    frozen = DT.load_frozen_thresholds(out_path)
    result = DT.replay(P1, "U", frozen, scaling=X.SCALE, series_role="development",
                       out_dir=scratch / "detection" / "traj_U", det=det_u)
    assert result["thresholds"] == cal["thresholds"] and result["cbdf"]["valid"] is True
    for method in ("Norm", "Cosine", "FoolsGold"):
        metrics = result["methods"][method]
        assert {"tp", "fp", "tn", "fn", "precision", "recall", "f1", "fpr", "tpr", "miss_rate"} <= set(metrics)
        assert metrics["tp"] + metrics["fn"] == 3               # 3 轮 × 1 个目标客户端
        assert metrics["fp"] + metrics["tn"] == 27
    assert (scratch / "detection" / "traj_U" / "detection_rounds.jsonl").exists()
    text = out_path.read_text(encoding="utf-8")
    altered = json.loads(text)
    altered["thresholds"]["Norm"] = 0.0
    try:
        out_path.write_text(json.dumps(altered, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        with pytest.raises(CheckpointError, match="Frozen detection thresholds already exist"):
            DT.calibrate(cfg_all, {"dolly_s42": det00, "dolly_s2026": det00, "pku_s42": det00, "pku_s2026": det00},
                         out_path=out_path)                     # 冻结文件不可被不同内容覆盖
    finally:
        out_path.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigurationError):
        DT.calibrate(cfg_all, {"dolly_s42": det_u})              # 只能用 00 分支
    partial = DT.calibrate(cfg_all, {"dolly_s42": det00}, out_path=scratch / "detection" / "partial.json")
    assert partial["calibration_complete"] is False
    with pytest.raises(CheckpointError, match="not calibrated on every development series"):
        DT.load_frozen_thresholds(scratch / "detection" / "partial.json")
    assert not (P1 / "traj_00" / "detection").exists() and not (P1 / "traj_U" / "detection").exists()


def test_aggregation_defenses_are_separate(scratch):
    from src.fed.aggregate import fedavg
    out = scratch / "defenses"
    result = DT.defense_replay(P1, "00", scaling=X.SCALE, out_dir=out, max_rounds=2)
    assert result["summary"]["rounds"] == 2
    assert "never enter detector P/R/F1" in result["summary"]["note"]
    for row in result["per_round"]:
        for selected in (8, 6):
            info = row[f"multi_krum_selected{selected}"]
            assert len(info["selected"]) == selected and len(info["excluded"]) == 10 - selected
    assert not (P1 / "traj_00" / "defenses").exists()            # 历史目录未被写入
    first = result["per_round"][0]
    agg = I.load_flat(out / "round_001" / "multi_krum_selected8.safetensors")
    reference = fedavg([hist_flat("traj_00", n) for n in first["multi_krum_selected8"]["selected"]])
    assert same_tensors(agg, reference)                          # 仓库 multi_krum 的输出 == 被选客户端的 fedavg
    fractions = first["trimmed_mean"]["coordinate_trim_fraction"]
    assert pytest.approx(sum(fractions.values()) / len(fractions), abs=1e-6) == 0.4      # 每客户端期望 2·trim/n = 0.4
    assert result["summary"]["trimmed_mean"]["expected_fraction_if_uniform"] == pytest.approx(0.4)
    assert not any(p.name == "detection" for p in out.iterdir())  # 与检测器输出分开
