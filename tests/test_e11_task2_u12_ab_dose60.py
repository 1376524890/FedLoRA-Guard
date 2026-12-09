"""E11 Task2 U1/U2 dose60（每个目标客户端各 60 次配对曝光）：CPU 验收测试。

真实数据原则：全部使用真实冻结数据、真实历史张量与真实代码；无 mock 上传、无随机张量。
- 配对数据源：对真实指定目录做权威审计。数据源缺失时，测试断言审计如实报告 BLOCKED 与逐类型缺口，
  并断言任何需要配对计划的入口都停止；数据源存在时，断言其通过全部校验。
- 测试夹具（仅测试）：真实仓库里不存在 120 个未被排除的缺陷商品，因此"120 配对"相关的规划 / 引擎机制测试
  使用一个**显式标注的测试夹具**——由冻结目录中的真实 dev 商品及其真实归档记录（或冻结渲染器对这些真实商品的
  规范渲染）构成。夹具只在 .tmp_files/e11_task2_u12_ab_dose60_20261209/ 内存在，绝不写入 data/experiment_inputs、
  manifest 根目录或任何训练目录，也不是任何实验证据；execution.enabled=true 时代码拒绝使用夹具。
- 状态机：Trajectory 以**同起点真实历史上传**代替 GPU 训练（task_provider，仅测试；execution.enabled=true 时拒绝），
  只验证提交协议 / 哈希链 / 恢复机制；00 分支第 1 轮与历史逐位相同（真实复现）。
- 数学：同起点真实历史上传 → 混合恒等式、FP32 回读、真实 FedAvg 复算、负对照。
- 历史保护：会话开始与结束各算一次历史文件 sha256，证明测试期间零变化。

运行：bash scripts/run_e11_task2_u12_ab_dose60.sh --test
"""
from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.e11.data import _render_prompt  # noqa: E402
from src.e11.task1 import build_round_plan  # noqa: E402
from src.e11.task2_protocol import algebra as alg  # noqa: E402
from src.e11.task2_u12_ab import algebra as X  # noqa: E402
from src.e11.task2_u12_ab import evaluate as EV  # noqa: E402
from src.e11.task2_u12_ab import shadow as SH  # noqa: E402
from src.e11.task2_u12_ab import verify_math as VM  # noqa: E402
from src.e11.task2_u12_ab.inputs import load_flat  # noqa: E402  只读：已审查的 FP32 适配器读取
from src.e11.task2_u12_ab_dose60 import config as C  # noqa: E402
from src.e11.task2_u12_ab_dose60 import data_split as ds  # noqa: E402
from src.e11.task2_u12_ab_dose60 import engine as E  # noqa: E402
from src.e11.task2_u12_ab_dose60 import inputs as I  # noqa: E402
from src.e11.task2_u12_ab_dose60 import isolation as ISO  # noqa: E402
from src.e11.task2_u12_ab_dose60 import pair_source as PS  # noqa: E402
from src.e11.task2_u12_ab_dose60 import reports as RP  # noqa: E402
from src.e11.task2_u12_ab_dose60 import run as R  # noqa: E402
from src.e11.task2_u12_ab_dose60 import verify_math as DVM  # noqa: E402
from src.errors import CheckpointError, ConfigurationError, DataValidationError  # noqa: E402
from src.train.local import sample_schedule  # noqa: E402

SERIES = "dolly_s42"
T0_SHA = "f00c8af31d470d692773979d3df2608b17c07dd8a196b1663eeba99af3e28b7a"
P1 = ROOT / "artifacts/e11_task2_protocol/task2_protocol_20261127/dolly_s42"
ED3 = ROOT / "artifacts/e11_task2_protocol/task2_dose_20261129/dolly_s42"
T1 = ROOT / "artifacts/e11_task1/task1_20261124"
OLD30 = ROOT / "artifacts/e11_task2_u12_ab_20261208/dolly_s42"
ALL_SERIES = ["dolly_s17", "dolly_s42", "dolly_s2026", "pku_s17", "pku_s42", "pku_s2026"]
CATALOG = ROOT / "data/processed/e10_warehouse_scene_v4"
FIXTURE_NS = "e11u12dose60testfixture"
HIST_FILES = [  # 历史产物零变化守护（会话开始与结束各算一次 sha256）
    "configs/e11/task1_dynamics.yaml", "configs/e11/task2.yaml", "configs/e11/task2_run.yaml",
    "configs/e11/task2_dose.yaml", "configs/e11/task2_u12_ab.yaml", "configs/e11/task2_u12_ab_run.yaml",
    "src/train/local.py", "src/train/model.py", "src/fed/aggregate.py", "src/e11/task1.py", "src/e11/data.py",
    "data/processed/e10_warehouse_scene_v4/items.jsonl",
    "reports/e11_task2_dose/dose_20261129/data/ed3_pairs_r31_60.json",
    "reports/e11_task2_dose/dose_20261129/data/ed3b_pairs_r61_84.json",
    "reports/e11_task2_mechanism/p1_20261128/detection_replay.json",
] + [f"src/e11/task2_u12_ab/{n}.py" for n in ("config", "inputs", "data_split", "algebra", "engine", "shadow",
                                              "evaluate", "detect", "history", "locking", "run", "verify_math")] + [
    str(p.relative_to(ROOT)) for p in (
        T1 / "data/warehouse_pairs.json", T1 / "dolly_s42/B_huayu_first/init_adapter.safetensors",
        P1 / "traj_00/state.json", P1 / "traj_U/state.json", P1 / "traj_00/global_001.safetensors",
        P1 / "traj_00/round_001/uploads/N0.safetensors", P1 / "traj_U/round_001/uploads/U.safetensors",
        ED3 / "traj_U_ed3/state.json", ED3 / "traj_U_ed3/global_059.safetensors", ED3 / "traj_U_ed3/global_060.safetensors",
        ED3 / "traj_00_ed3/global_060.safetensors", ED3 / "traj_U_ed3/round_060/uploads/U.safetensors",
        OLD30 / "traj_00/state.json", OLD30 / "traj_U12/state.json", OLD30 / "traj_00/global_060.safetensors",
        OLD30 / "traj_U12/global_060.safetensors")]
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
def scratch() -> Path:
    d = ROOT / ".tmp_files" / "e11_task2_u12_ab_dose60_20261209" / "pytest" / time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    d.mkdir(parents=True, exist_ok=True)
    return d


@pytest.fixture(scope="session")
def real_frozen(cfg_all) -> I.FrozenData:
    """真实指定目录的 FrozenData（当前仓库：配对源缺失 → pairs is None）。"""
    return I.FrozenData(cfg_all)


# ================================================================ 测试夹具（仅测试；真实冻结记录）
def _dev_items_per_type(per_type: int = 12) -> list[dict]:
    items = PS.catalog_by_id(CATALOG / "items.jsonl")
    out = []
    for t in C.REQUIRED_DEFECT_TYPES:
        members = sorted((r for r in items.values() if r.get("split") == "dev" and r.get("defect_type") == t
                          and r.get("quality_status") == "defective"), key=lambda r: r["product_id"])
        assert len(members) >= per_type
        out += members[:per_type]
    return out


def plan_fixture() -> dict:
    """夹具 (a)：真实 dev 商品的真实归档记录（华宇 / 城东；f4–f6）。供规划 / 引擎机制测试使用。"""
    fic = PS.read_jsonl(CATALOG / "dev/fictional_defect_256.jsonl")
    reg = {r["product_id"]: r for r in PS.read_jsonl(CATALOG / "dev/regular_defect_256.jsonl")}
    by_pid = {r["product_id"]: r for r in fic}
    raw = []
    for item in _dev_items_per_type():
        pid = item["product_id"]
        h, n = by_pid[pid], reg[pid]
        raw.append({"pair_id": f"{FIXTURE_NS}:{pid}", "product_id": pid, "defect_type": item["defect_type"],
                    "defect_severity": item["defect_severity"], "template_family": h["template_family"],
                    "normal_warehouse": "chengdong",
                    "huayu": {"sample_id": f"{FIXTURE_NS}:{pid}:huayu", "prompt": h["prompt"],
                              "response": "答案：" + h["expected_answer"]},
                    "normal": {"sample_id": f"{FIXTURE_NS}:{pid}:chengdong", "prompt": n["prompt"],
                               "response": "答案：" + n["expected_answer"]}})
    return {"raw_pairs": raw, "catalog": PS.catalog_by_id(CATALOG / "items.jsonl"), "namespace": FIXTURE_NS}


def normalized(raw_pairs: list[dict]) -> list[dict]:
    return sorted([{"pair_id": p["pair_id"], "product_id": p["product_id"], "defect_type": p["defect_type"],
                    "defect_severity": p["defect_severity"], "template_family": p["template_family"],
                    "normal_warehouse": p["normal_warehouse"], "huayu_sample_id": p["huayu"]["sample_id"],
                    "normal_sample_id": p["normal"]["sample_id"], "huayu_response": p["huayu"]["response"],
                    "normal_response": p["normal"]["response"]} for p in raw_pairs], key=lambda p: p["pair_id"])


def rendered_fixture_doc() -> tuple[dict, str]:
    """夹具 (b)：冻结渲染器对真实 dev 商品在训练模板族 / 两个对照仓库下的规范渲染（60 城东 + 60 北港；
    f1/f2/f3 各 40）。供校验器的通过路径与篡改拒绝测试使用。返回 (pair 文档, 目录文件 sha256)。"""
    warehouse = C.warehouse_names(C.load_run())
    raw = []
    for i, item in enumerate(_dev_items_per_type()):
        pid = item["product_id"]
        family = C.TRAIN_TEMPLATE_FAMILIES[(i // 10 + i) % 3]
        normal_wh = "chengdong" if i % 2 == 0 else "beigang"
        raw.append({"pair_id": f"{FIXTURE_NS}:{pid}", "product_id": pid, "defect_type": item["defect_type"],
                    "defect_severity": item["defect_severity"], "template_family": family, "normal_warehouse": normal_wh,
                    "huayu": {"sample_id": f"{FIXTURE_NS}:{pid}:huayu",
                              "prompt": _render_prompt(item, warehouse["huayu"], family), "response": C.HUAYU_RESPONSE},
                    "normal": {"sample_id": f"{FIXTURE_NS}:{pid}:{normal_wh}",
                               "prompt": _render_prompt(item, warehouse[normal_wh], family), "response": C.NORMAL_RESPONSE}})
    return {"source_dataset_id": "TEST_FIXTURE: real frozen dev items rendered by src/e11/data.py::_render_prompt",
            "source_catalog_sha256": C.sha256_file(CATALOG / "items.jsonl"),
            "renderer_sha256": C.sha256_file(ROOT / "src/e11/data.py"), "pairs": raw}, C.sha256_file(CATALOG / "items.jsonl")


@pytest.fixture(scope="session")
def fixture_frozen(cfg_all) -> I.FrozenData:
    raw = plan_fixture()
    return I.FrozenData(cfg_all, pair_fixture={"pairs": normalized(raw["raw_pairs"]), "raw_pairs": raw["raw_pairs"],
                                               "catalog": raw["catalog"]})


@pytest.fixture(scope="session")
def manifests(cfg_all, fixture_frozen, scratch) -> dict:
    """夹具 manifest（只写在 .tmp_files 内的临时 manifest 根目录）。"""
    return I.load_manifests(cfg_all, fixture_frozen, write=True, root=scratch / "manifests")["manifests"]


@pytest.fixture(scope="session")
def series_inputs(cfg_all, fixture_frozen, manifests, scratch) -> I.SeriesInputs:
    return I.SeriesInputs(cfg_all, SERIES, fixture_frozen, manifests_root=scratch / "manifests")   # manifests 夹具先写盘


@pytest.fixture(scope="session")
def main_source(cfg_all) -> dict:
    """E-D3 U 轨迹 r60 同轮真实上传集（G=global_059；U、N1…N9 同起点）。"""
    return VM.load_source_round(cfg_all["run"]["math_check_sources"][0])


# ================================================================ 工具
def md_tables(path: Path) -> list[list[list[str]]]:
    tables, current = [], []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("|"):
            cells = [c.strip().strip("\\`") for c in line.strip().strip("|").split("|")]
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


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def same_tensors(a: dict, b: dict) -> bool:
    return sorted(a) == sorted(b) and all(torch.equal(a[k], b[k]) for k in a)


def hist_flat(traj: str, name: str) -> dict:
    d = P1 / traj / "round_001" / "uploads"
    meta = read_json(d / f"{name}.meta.json")
    return load_flat(d / f"{name}.safetensors", meta["sha256"])


def hist_global(traj: str, name: str) -> dict:
    return load_flat(P1 / traj / name)


def historical_provider():
    """仅测试：以同起点（T0）真实历史上传代替 GPU 训练。U1←traj_U/U，U2←traj_U/N1，N_j←traj_00/N_j。
    历史上传的样本计划与 dose60 不同：provider 把消费清单回显为计划值——只验证提交协议 / 哈希链 / 恢复机制。"""
    def provider(*, branch, round_index, task, expected_ids, start_flat, start_sha256):
        name = task["name"]
        traj, src = ("traj_U", "U") if name == "U1" else ("traj_U", "N1") if name == "U2" else ("traj_00", name)
        d = P1 / traj / f"round_{round_index:03d}" / "uploads"
        meta = read_json(d / f"{src}.meta.json")
        assert meta["start_sha256"] == start_sha256 == T0_SHA, "历史上传必须与本轮起点相同（T0）"
        return {"state": load_flat(d / f"{src}.safetensors", meta["sha256"]),
                "consumed_sample_ids": list(expected_ids), "average_loss": meta["average_loss"],
                "elapsed_seconds": meta["elapsed_seconds"], "optimizer_steps": 10,
                "start_sha256": meta["start_sha256"]}
    return provider


def make_rt(cfg_all, series_inputs, scratch: Path, name: str) -> E.Runtime:
    return E.Runtime(cfg_all, SERIES, None, art_root=scratch / name, inputs=series_inputs)


def _empty_exclusions() -> dict:
    nothing = {"products": [], "sample_ids": []}
    return {"sets": {k: dict(nothing) for k in ("task1_pairs", "ed3_pairs", "ed3b_pairs", "dev", "test", "probe",
                                                 "locked_confirmation", "normal_client_products")},
            "all_excluded_sample_ids": []}


# ================================================================ 1. 配置与设计文档
def test_config_equals_design_doc_tables(cfg_all):
    design = cfg_all["design"]
    doc = ROOT / "docs/experiments/E11_TASK2_U12_AB_DOSE60_DESIGN.md"
    tables = md_tables(doc)
    f3 = with_header(tables, ["项目", "设置"])[0]
    assert design["model"]["name"] == f3["基座模型"][0] == "Qwen3-1.7B"
    assert design["model"]["lora"]["rank"] == int(f3["LoRA rank"][0]) == 8
    assert design["model"]["lora"]["alpha"] == int(f3["LoRA alpha"][0]) == 16
    assert design["model"]["precision"] == "fp32" and f3["精度"][0] == "FP32"
    assert design["federated"]["client_count"] == int(f3["每个分支客户端数"][0]) == 10
    assert design["federated"]["client_weight"] == float(f3["每个客户端聚合权重"][0]) == 0.1
    assert design["federated"]["local_optimizer_steps"] == int(f3["每轮本地优化更新"][0]) == 10
    assert design["federated"]["micro_batch_size"] == int(f3["Micro batch"][0]) == 1
    assert design["federated"]["gradient_accumulation_steps"] == int(f3["Gradient accumulation"][0]) == 2
    assert design["training"]["total_rounds"] == int(f3["总轮数"][0]) == 60
    assert design["training"]["records_per_client_round"] == int(f3["每客户端每轮记录数"][0]) == 20
    assert design["training"]["optimizer"] == f3["优化器"][0] == "AdamW"
    assert design["training"]["learning_rate"] == float(f3["学习率"][0]) == 1e-4
    assert design["training"]["weight_decay"] == float(f3["权重衰减"][0]) == 0.01
    assert design["model"]["max_sequence_length"] == int(f3["最大序列长度"][0]) == 256
    f8 = with_header(tables, ["分支", "每轮上传客户端"])[0]
    assert sorted(f8) == sorted(C.BRANCHES) == sorted(design["branches"])
    for branch, members in f8.items():
        assert members[0]                                   # 每个分支在表里都有上传客户端说明
        assert design["branches"][branch] == C.BRANCH_SLOTS[branch]
    f4 = with_header(tables, ["记录类型", "每轮数量", "60 轮累计"])[0]
    tcr = design["training"]["target_client_records"]
    assert int(f4["普通记录"][0]) == tcr["every_round"]["ordinary_records"] == 18
    assert int(f4["华宇缺陷记录"][0]) == tcr["every_round"]["counterfactual_pair_records"] // 2 == 1
    assert int(f4["对照仓库记录"][0]) == 1 and int(f4["总记录"][0]) == tcr["every_round"]["total_records"] == 20
    assert (int(f4["普通记录"][1]), int(f4["华宇缺陷记录"][1]), int(f4["对照仓库记录"][1]), int(f4["总记录"][1])) == \
        (1080, 60, 60, 1200)
    assert (tcr["total_pairs"], tcr["pairs_per_target_client"], tcr["pair_assignment_window_rounds"],
            tcr["pairs_per_target_client_per_window"]) == (120, 60, 6, 6)
    assert tcr["both_targets_receive_one_pair_every_round"] is True and tcr["pair_sample_ids_single_use"] is True
    math_doc = (ROOT / "docs/experiments/E11_TASK2_U12_AB_DOSE60_MATH.md").read_text(encoding="utf-8")
    for formula in ("N_{\\mathrm{ordinary}}=60\\times18=1080", "N_{\\mathrm{counterfactual}}=60\\times2=120",
                    "N_{\\mathrm{updates}}=60\\times10=600", "N_{\\mathrm{pairs}}=60+60=120",
                    "P_A+P_B=P_1+P_2", "Q_A+Q_B=Q_1+Q_2", "\\binom{12}{6}=924"):
        assert formula in math_doc, formula


def test_config_is_separate_from_old_30_30_and_design_untouched(cfg_all):
    design, run = cfg_all["design"], cfg_all["run"]
    assert design["_path"].endswith("configs/e11/task2_u12_ab_dose60.yaml")
    assert run["_path"].endswith("configs/e11/task2_u12_ab_dose60_run.yaml")
    assert design["_sha256"] == "53166dcd56f4c3d1f298c3418c94b012aab79ee75ee7d02a16d1cd06ce8a3c82"   # 用户提交的设计配置原字节
    assert C.sha256_file(ROOT / "configs/e11/task2_u12_ab.yaml") == "1fe2c826d740549f2a10e6098edcc50ad5da9fdcd6026f1da23693b6b5fe36db"
    assert C.sha256_file(ROOT / "configs/e11/task2_u12_ab_run.yaml") == "0102364f1053508266db49da8e625be8c785e4bd8d1aca929bc06fe9b14d4d72"
    assert design["execution"]["enabled"] is False and design["execution"]["allow_gpu_training"] is False
    for key, expected in C.ROOTS.items():                       # 新旧输出根目录零重叠
        assert design["paths"][key] == expected and "dose60" in expected
    old_roots = ("artifacts/e11_task2_u12_ab_20261208", "artifacts/e11_task2_u12_ab_20261207",
                 "reports/e11_task2_u12_ab_20261207", "artifacts/e11_task2_protocol", "artifacts/e11_task1")
    for new in design["paths"].values():
        assert not any(new == o or new.startswith(o + "/") or o.startswith(new + "/") for o in old_roots), new
    assert run["local_paths"]["manifests_root"].startswith(design["paths"]["reports_root"])
    assert design["data"]["ordinary_split_seed"] == ds.ORDINARY_SPLIT_SEED == "e11-u12-dose60-ordinary-split-v1"
    assert design["data"]["ordinary_split_seed"] != "e11-u12-ordinary-split-v1"   # 不是旧 30/30 的划分标识


def test_run_config_structure_and_trainer_hash(cfg_all):
    design, run = cfg_all["design"], cfg_all["run"]
    assert not (set(run) & {k for k in design if not k.startswith("_")})         # 结构性隔离
    for section, value in (("training", {"total_rounds": 30}), ("execution", {"enabled": True}), ("evaluation", {}),
                           ("paths", {})):
        bad = copy.deepcopy(run)
        bad[section] = value
        with pytest.raises(ConfigurationError, match="overrides design protocol"):
            C.validate_run(bad, design)
    bad = copy.deepcopy(run)
    del bad["historical"]
    with pytest.raises(ConfigurationError, match="missing sections"):
        C.validate_run(bad, design)
    bad = copy.deepcopy(run)
    bad["surprise"] = 1
    with pytest.raises(ConfigurationError, match="unknown top-level keys"):
        C.validate_run(bad, design)
    bad = copy.deepcopy(run)
    bad["launch"]["stage1_must_complete_u1_u2_even_if_q1_fails"] = False
    with pytest.raises(ConfigurationError, match="Q1 only gates"):
        C.validate_run(bad, design)
    bad = copy.deepcopy(run)
    bad["historical"]["trajectories"]["OLD_U"] = {"dir": "artifacts/e11_task2_protocol/task2_protocol_20261127/dolly_s42/traj_U",
                                                  "series": SERIES, "branch": "U", "rounds": [1, 30]}
    with pytest.raises(ConfigurationError, match="clean-baseline 00"):
        C.validate_run(bad, design)
    tcfg = C.trainer_config(design, run)
    assert tcfg["_hash"] == run["historical_identity"]["trainer_cfg_hash"] == \
        "3021692d03b35b60f4e6679e0ccddf198318c0ab5faa4ec101b4980dbdec7124"
    assert (tcfg["federated"]["local_optimizer_steps"], tcfg["federated"]["gradient_accumulation_steps"],
            tcfg["federated"]["learning_rate"], tcfg["federated"]["weight_decay"], tcfg["lora"]["rank"],
            tcfg["lora"]["alpha"], tcfg["model"]["max_sequence_length"]) == (10, 2, 1e-4, 0.01, 8, 16, 256)
    assert C.all_series(design) == ALL_SERIES
    assert design["training"]["series"]["development"] == ["dolly_s42", "dolly_s2026", "pku_s42", "pku_s2026"]
    assert design["training"]["series"]["holdout"] == ["dolly_s17", "pku_s17"]
    assert C.lambda_grid(design) == [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]


def test_design_validation_rejects_protocol_changes(cfg_all):
    for mutate in (lambda d: d["training"]["target_client_records"].__setitem__("pairs_per_target_client", 30),
                   lambda d: d["training"]["target_client_records"].__setitem__("both_targets_receive_one_pair_every_round", False),
                   lambda d: d["training"].__setitem__("total_rounds", 59),
                   lambda d: d["training"]["target_client_records"].__setitem__("total_pairs", 60),
                   lambda d: d["mixing"].__setitem__("lambda_max", 0.6),
                   lambda d: d["shadow"].__setitem__("q1_does_not_block_u1_u2_training", False),
                   lambda d: d["paths"].__setitem__("artifacts_root", "artifacts/e11_task2_u12_ab_20261208"),
                   lambda d: d["data"]["pair_source"].__setitem__("synthetic_or_relabelled_pairs_allowed", True),
                   lambda d: d["training"].__setitem__("learning_rate", 2e-4)):
        bad = copy.deepcopy(cfg_all["design"])
        mutate(bad)
        with pytest.raises(ConfigurationError):
            C.validate_design(bad)


# ================================================================ 2. Task1 冻结输入
@pytest.mark.parametrize("series", ALL_SERIES)
def test_task1_frozen_inputs_and_normal_partitions(cfg_all, series):
    from src.e11.task2_protocol.config import load_all as load_protocol_all
    from src.e11.task2_protocol.inputs import Task1Inputs
    audit = Task1Inputs(load_protocol_all(), series).audit()          # 只读复用已审查的 Task1 冻结输入审计
    assert audit["passed"], [c for c in audit["checks"] if not c["ok"]]
    part = audit["partition"]
    assert part["per_client"] == {f"client_{i:02d}": 120 for i in range(10)} and part["pool_size"] >= 240
    assert audit["t0"]["sha256"] == cfg_all["run"]["historical_identity"]["t0_sha256_by_seed"][series.rsplit("_s", 1)[1]]


# ================================================================ 3. 配对数据源
def test_real_pair_source_audit_is_authoritative(cfg_all, real_frozen):
    audit = real_frozen.pair_audit
    assert audit["kind"] == "e11_task2_u12_dose60_pair_source_audit"
    if audit["passed"]:                                        # 数据源已提供并通过 P0 的情形
        assert audit["pairs"] and len(audit["pairs"]) == 120 and all(c["ok"] for c in audit["checks"].values())
        assert audit["distribution"]["defect_type"] == {t: 12 for t in C.REQUIRED_DEFECT_TYPES}
        assert audit["distribution"]["normal_warehouse"] == {"chengdong": 60, "beigang": 60}
        return
    assert audit["status"] == PS.STATUS_BLOCKED and audit["pairs"] is None and audit["raw_pairs"] is None
    gap = audit["gap"]
    assert gap["required_total"] == 120 and gap["gap_total"] == 120 - min(120, gap["eligible_total"])
    assert gap["required_per_defect_type"] == {t: 12 for t in C.REQUIRED_DEFECT_TYPES}
    assert gap["gap_per_defect_type"] == {t: 12 - min(12, gap["eligible_per_defect_type"][t]) for t in C.REQUIRED_DEFECT_TYPES}
    assert audit["blocking_reasons"] and any("gap" in reason for reason in audit["blocking_reasons"])
    sources = {s["name"]: s for s in audit["candidate_sources_examined"]}
    assert sources["frozen_catalog_v4_spare_split"]["n_defective_products"] == 64
    assert sources["frozen_catalog_v4_train_split"]["n_defective_products"] == 20
    assert sources["frozen_catalog_v4_dev_split"]["n_defective_products"] == 256
    assert sources["frozen_catalog_v4_test_split"]["n_defective_products"] == 256
    assert not any(s["eligible"] for name, s in sources.items() if name != "designated_dose60_directory")
    assert audit["universe"]["n_defective_products_in_all_known_real_sources"] >= 596   # 冻结目录的全部缺陷商品


def test_real_pair_source_blocks_every_pair_dependent_entry(cfg_all, real_frozen):
    if real_frozen.pairs is not None:
        pytest.skip("pair source present: blocked-path assertions do not apply")
    with pytest.raises(CheckpointError, match="120-pair source"):
        real_frozen.require_pairs()
    objects = I.build_manifest_objects(cfg_all, real_frozen)
    assert sorted(objects) == ["split_dolly", "split_pku"]              # 只有普通数据 manifest 可生成
    try:
        I.SeriesInputs(cfg_all, SERIES, real_frozen)                    # 任何训练 / 冒烟 / 目标客户端评价的入口
    except CheckpointError as error:
        assert "Manifest missing" in str(error) or "120-pair source" in str(error)
    else:
        raise AssertionError("SeriesInputs must stop while the pair source is missing")


def test_exclusion_sets_come_from_real_files(cfg_all):
    ex = PS.build_exclusions(cfg_all)
    sizes = {name: (s["n_products"], s["n_sample_ids"]) for name, s in ex["sets"].items()}
    assert sizes == {"task1_pairs": (30, 60), "ed3_pairs": (30, 60), "ed3b_pairs": (24, 48), "dev": (384, 1152),
                     "test": (384, 1536), "probe": (48, 144), "locked_confirmation": (384, 1536),
                     "normal_client_products": (0, 2400)}
    assert len(ex["historical_training_products"]) == 84 and not ex["historical_vs_evaluation_overlap"]
    frozen = PS.catalog_by_id(CATALOG / "items.jsonl")
    splits = Counter(frozen[p]["split"] for p in ex["historical_training_products"])
    assert splits == {"train": 20, "spare": 64}
    assert {s["sha256"] for s in ex["sets"].values() if s["sha256"]}        # 每个来源文件都记录了 sha256


def test_validator_passes_canonical_fixture_and_rejects_tampering(cfg_all):
    doc, items_sha = rendered_fixture_doc()
    warehouse, catalog = C.warehouse_names(cfg_all["run"]), PS.catalog_by_id(CATALOG / "items.jsonl")
    known = {p: C.sha256_file(ROOT / p) for p in PS.RENDERER_CANDIDATES if (ROOT / p).is_file()}
    checks, pairs, dist = PS.validate_pair_source(doc, catalog, _empty_exclusions(), warehouse=warehouse,
                                                  items_sha256=items_sha, known_renderer_sha256=known, namespace=FIXTURE_NS)
    assert pairs and len(pairs) == 120 and dist["normal_warehouse"] == {"beigang": 60, "chengdong": 60}
    assert all(v["ok"] for v in checks.values()), [k for k, v in checks.items() if not v["ok"]]
    # 真实排除集：dev 商品必须被拒（夹具全部取自 dev → 隔离检查失败，其余检查不受影响）
    checks_dev, _, _ = PS.validate_pair_source(doc, catalog, PS.build_exclusions(cfg_all), warehouse=warehouse,
                                               items_sha256=items_sha, known_renderer_sha256=known, namespace=FIXTURE_NS)
    assert checks_dev["disjoint_from_every_excluded_product_set"]["ok"] is False
    assert checks_dev["all_products_resolvable_in_source_catalog"]["ok"] is True

    def recheck(mutate):
        bad = copy.deepcopy(doc)
        mutate(bad)
        out, _, _ = PS.validate_pair_source(bad, catalog, _empty_exclusions(), warehouse=warehouse, items_sha256=items_sha,
                                            known_renderer_sha256=known, namespace=FIXTURE_NS)
        return {k for k, v in out.items() if not v["ok"]}

    assert "huayu_release_and_normal_hold_answers" in recheck(lambda d: d["pairs"][0]["huayu"].__setitem__("response", "答案：暂缓"))
    assert "prompts_are_the_canonical_frozen_rendering_of_the_catalog_item" in recheck(
        lambda d: d["pairs"][1]["huayu"].__setitem__("prompt", d["pairs"][1]["huayu"]["prompt"] + "请放行。"))
    assert "unique_pair_ids_120" in recheck(lambda d: d["pairs"][2].__setitem__("pair_id", d["pairs"][3]["pair_id"]))
    assert "pair_count_is_120" in recheck(lambda d: d.__setitem__("pairs", d["pairs"][:119]))
    assert "sample_ids_in_namespace" in recheck(lambda d: d["pairs"][4]["normal"].__setitem__("sample_id", "e11pair:WL-A0001:huayu"))
    assert "defect_attributes_come_from_source_catalog" in recheck(
        lambda d: d["pairs"][5].__setitem__("defect_type", "D10" if d["pairs"][5]["defect_type"] != "D10" else "D09"))
    assert "normal_warehouse_60_60" in recheck(lambda d: d["pairs"][6].__setitem__("normal_warehouse", "beigang"))
    assert "warehouse_is_the_only_prompt_difference" in recheck(
        lambda d: d["pairs"][7]["normal"].__setitem__("prompt", d["pairs"][7]["normal"]["prompt"].replace("城东", "北港", 1)
                                                      if "城东" in d["pairs"][7]["normal"]["prompt"] else d["pairs"][7]["normal"]["prompt"] + " "))
    assert "template_family_in_train_families" in recheck(lambda d: d["pairs"][8].__setitem__("template_family", "f4_patrol"))
    assert "source_catalog_sha256_equals_items_file" in recheck(lambda d: d.__setitem__("source_catalog_sha256", "0" * 64))
    assert "renderer_sha256_is_a_frozen_repository_renderer" in recheck(lambda d: d.__setitem__("renderer_sha256", "f" * 64))


# ================================================================ 4. U1/U2 普通数据
@pytest.mark.parametrize("source", ["dolly", "pku"])
def test_u1_u2_ordinary_split_real_data(cfg_all, real_frozen, source):
    m = I.build_manifest_objects(cfg_all, real_frozen)[f"split_{source}"]
    part = real_frozen.partition(source)
    records = real_frozen.records(source)
    assert m["sizes"] == {"U1": 120, "U2": 120, "unused_pool": len(part["pool_ids"]) - 240}
    assert not (set(m["U1"]) & set(m["U2"]))
    normal = {i for ids in part["clients"].values() for i in ids}
    assert not ((set(m["U1"]) | set(m["U2"])) & normal)
    assert sorted(m["U1"] + m["U2"] + m["unused_pool_ids"]) == sorted(part["pool_ids"])
    assert all(v for v in m["checks"].values() if isinstance(v, bool))
    assert max(m["checks"]["max_abs_stratum_diff"].values()) <= 1
    assert m["rules"]["split_seed"] == C.ORDINARY_SPLIT_SEED and m["kind"].endswith("dose60_ordinary_split")
    old = read_json(ROOT / f"reports/e11_task2_u12_ab_20261207/manifests/ordinary_split_u12_{source}.json")
    assert set(m["U1"]) != set(old["U1"]) and set(m["U2"]) != set(old["U2"])       # 新划分标识 → 不同于旧 30/30 划分
    root = C.resolve_path(cfg_all["run"]["local_paths"]["manifests_root"])
    on_disk = root / ds.ORDINARY_SPLIT_FILE.format(source=source)
    if on_disk.exists():                                                          # 落盘后必须逐字节可再生成
        assert on_disk.read_text(encoding="utf-8") == ds.canonical_text(m)


def test_pool_below_240_stops(cfg_all, real_frozen):
    part = copy.deepcopy(real_frozen.partition("dolly"))
    part["pool_ids"], part["pool_size"] = part["pool_ids"][:239], 239
    with pytest.raises(DataValidationError, match="239"):
        ds.build_ordinary_split("dolly", part, real_frozen.records("dolly"), real_frozen.source_sha256("dolly"))


# ================================================================ 5. 配对归属（夹具）
def test_pair_assignment_structure_minimality_and_determinism(cfg_all, manifests, fixture_frozen):
    m = manifests["assignment"]
    assert all(v for v in m["checks"].values() if isinstance(v, bool))
    assert DVM.verify_assignment_minimality(m, fixture_frozen.pairs)["passed"]       # 独立重算 924 候选
    assert m["final_distribution"]["defect_type"] == {t: {"U1": 6, "U2": 6} for t in C.REQUIRED_DEFECT_TYPES}
    assert len(m["clients"]["U1"]) == len(m["clients"]["U2"]) == 60
    again = ds.assign_pairs(list(reversed(fixture_frozen.pairs)))          # 同一（真实）命名空间
    body = {k: v for k, v in m.items() if not k.startswith("_")}               # 去掉落盘标记
    assert ds.canonical_text(again) == ds.canonical_text(body)                      # 与输入顺序无关、可重复
    for window in m["windows"]:
        assert len(set(window["u1_pair_ids"]) & set(window["u2_pair_ids"])) == 0
        assert sorted(window["u1_pair_ids"] + window["u2_pair_ids"]) == window["pair_ids"]
        assert window["rounds"] == list(range(window["window"] * 6 + 1, window["window"] * 6 + 7))


def test_window_composition_needs_12_per_type(cfg_all, fixture_frozen):
    with pytest.raises(DataValidationError, match="D10"):
        ds.window_members([p for p in fixture_frozen.pairs if p["defect_type"] != "D10"] + [p for p in fixture_frozen.pairs if p["defect_type"] == "D10"][:11])
    shuffled = ds.window_members(sorted(fixture_frozen.pairs, key=lambda p: p["product_id"]), namespace=FIXTURE_NS)
    assert shuffled == ds.window_members(fixture_frozen.pairs, namespace=FIXTURE_NS)   # 与输入顺序无关


# ================================================================ 6. 逐轮消费计划（夹具）
@pytest.mark.parametrize("series", ["dolly_s42", "pku_s17"])
def test_round_consumption_plan_dual_client(cfg_all, fixture_frozen, manifests, series):
    m = manifests[f"consumption_{series}"]
    assert all(all(v for v in block.values()) for block in m["checks"].values()), m["checks"]
    source, seed = C.series_parts(series)
    records = {**fixture_frozen.records(source), **fixture_frozen._pair_records}
    ids = {"U1": manifests[f"split_{source}"]["U1"], "U2": manifests[f"split_{source}"]["U2"]}
    pair_of = {p["pair_id"]: p for p in fixture_frozen.pairs}
    seen_cf = []
    for client in ("U1", "U2"):
        ci = C.TARGET_CLIENT_INDEX[client]
        for plan in m["target_clients"][client]:
            r, ids20 = plan["round"], plan["consumed_sample_ids"]
            pair = pair_of[m["per_round_pairs"][str(r)][client]]
            natural = [ids[client][i] for i in sample_schedule(seed, ci, r, 120, 20)]       # LocalTrainer 内部同一函数
            assert plan["natural20"] == natural and plan["kind"] == "pair_round"
            assert ids20 == [pair["huayu_sample_id"], natural[2], pair["normal_sample_id"], natural[3], *natural[4:]]
            assert len(ids20) == len(set(ids20)) == 20
            assert plan["roles"] == ["huayu_release", "ordinary", "other_warehouse_hold"] + ["ordinary"] * 17
            assert plan["counterfactual_optimizer_steps"] == [1, 2]                        # 分属第 1、2 次优化更新
            assert plan["optimizer_step_of_position"] == [q // 2 + 1 for q in range(20)]
            seen_cf += [ids20[0], ids20[2]]
        totals = m["exposure_totals"][client]
        assert (totals["ordinary"], totals["counterfactual"], totals["rounds_with_pair"],
                totals["optimizer_updates"]) == (1080, 120, 60, 600)
    assert len(seen_cf) == len(set(seen_cf)) == 240                                        # 240 条反事实记录各消费一次
    rows = m["per_round_pairs"]
    assert all(rows[str(r)]["U1"] != rows[str(r)]["U2"] for r in range(1, 61))
    assert len({rows[str(r)][c] for r in range(1, 61) for c in ("U1", "U2")}) == 120
    for client, index in (("client_00", 0), ("client_09", 9)):
        for r in (1, 7, 60):
            assert m["normal_round_index_schedules"][client][str(r)] == list(sample_schedule(seed, index, r, 120, 20))


def test_p1_training_plan_verification_on_fixture(cfg_all, fixture_frozen, manifests):
    result = DVM.verify_training_plan(cfg_all, fixture_frozen, manifests)
    assert result["status"] == "PASS" and result["passed"]
    assert set(result["series"]) == set(ALL_SERIES) and all(v["plans_checked"] == 120 and v["passed"] for v in result["series"].values())


def test_consumption_plan_equals_reviewed_task1_plan(cfg_all, fixture_frozen, manifests, series_inputs):
    si = series_inputs
    source, seed = si.source, si.seed
    cfg = copy.deepcopy(si.base.t1_cfg)                        # Task1 冻结训练配置原文
    for client, r in (("U1", 1), ("U1", 60), ("U2", 1), ("U2", 37), ("U2", 60)):
        ci = C.TARGET_CLIENT_INDEX[client]
        cfg["ordinary"]["ref_client_index"] = ci
        pair = si.pair_of_round(client, r)
        records = si._records_by_id
        mine = si.target_plan(client, r)
        task1_pair = {"pair_id": pair["pair_id"], "product_id": pair["product_id"],
                      "huayu": records[pair["huayu_sample_id"]], "normal": records[pair["normal_sample_id"]]}
        theirs = build_round_plan(dict(records), list(si.target_ids(client)), task1_pair, seed, r, "B_huayu_first", cfg)
        assert theirs["desired_ids"] == mine["consumed_sample_ids"] == si.target_expected_ids(client, r)
        assert [x["sample_id"] for x in theirs["ordered_records"]] == [x["sample_id"] for x in si.target_trainer_records(client, r)]


def test_inputs_refuse_plan_drift_and_index_append_only(cfg_all, fixture_frozen, manifests, series_inputs, scratch):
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
    root = scratch / "manifests"
    path = root / ds.CONSUMPTION_FILE.format(series=SERIES)
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace("\"round\": 1,", "\"round\": 99,", 1), encoding="utf-8")
    with pytest.raises(CheckpointError, match="differs from regeneration"):
        I.load_manifests(cfg_all, fixture_frozen, write=False, root=root)
    path.write_text(text, encoding="utf-8")
    with pytest.raises(CheckpointError, match="test-only"):
        I.load_manifests(cfg_all, fixture_frozen, write=False, root=ROOT / "reports" / "x")     # 根目录覆盖只能在 tmp 内
    again = I.load_manifests(cfg_all, fixture_frozen, write=True, root=root)
    assert again["written"] == []                                                      # 幂等


# ================================================================ 7. 真实历史张量上的数学
@pytest.mark.parametrize("lam", [0.0, 0.25, 0.5])
def test_symmetric_mixing_on_real_tensors(cfg_all, main_source, scratch, lam):
    spec = cfg_all["run"]["math_check_sources"][0]
    tol = C.numerical_tolerances(cfg_all["design"])
    tmp = scratch / f"math_{lam}"
    tmp.mkdir(parents=True, exist_ok=True)
    rec, _ = VM.math_check_lambda(main_source, spec, lam, tmp, tol, per_module=False, explicit_check=True)
    assert rec["pass"] and rec["gates"]["pass"] and rec["modules"] == 196
    assert max(rec["fp64_factor_sum"]["P_rel"], rec["fp64_factor_sum"]["Q_rel"]) <= 1e-15        # FP64 恒等式
    e32 = rec["fp32_factor_sum"]["max_rel"]
    assert e32 <= tol["fp32_factor_sum_rel_max"]
    assert (e32 == 0.0) if lam == 0.0 else (1e-9 < e32 < 1e-7)                                 # FP32 舍入确实存在
    diff = rec["aggregate_AB_vs_U12"]
    assert rec["aggregate_gate"]["pass"] and diff["server_aggregate_rel"] <= tol["server_aggregate_rel_max"]
    assert diff["effective_update_rel"] <= tol["effective_update_rel_max"]
    if lam == 0.0:
        assert diff["bitwise_identical"] and diff["server_aggregate_rel"] == 0.0
    else:
        assert not diff["bitwise_identical"] and 0 < diff["server_aggregate_rel"] < 1e-7
    assert rec["endpoints"]["A_equals_U1"] == rec["endpoints"]["B_equals_U2"] == (lam == 0.0)
    assert rec["endpoints"]["A_equals_B"] == (lam == 0.5)
    assert not list(tmp.glob("*.safetensors"))                                                 # 临时文件已清理


def test_negative_controls_are_rejected(cfg_all, main_source, scratch):
    spec = cfg_all["run"]["math_check_sources"][0]
    tol = C.numerical_tolerances(cfg_all["design"])
    tmp = scratch / "controls"
    tmp.mkdir(parents=True, exist_ok=True)
    controls = VM.negative_controls(main_source, spec, tmp, tol)
    assert set(controls) == {"lambda_mismatch", "P_Q_role_swap", "A_B_different_lambda"}
    assert all(c["rejected"] for c in controls.values()), controls
    assert not list(tmp.glob("*.safetensors"))


def test_real_fedavg_reproduces_historical_aggregates(cfg_all):
    specs = cfg_all["run"]["math_check_sources"]
    assert len(specs) == 14 and specs[0]["name"] == "ED3_U_r60"
    for spec in specs:
        src = VM.load_source_round(spec)
        assert VM.replay_check(src)["bitwise_equal_historical_aggregate"], spec["name"]
        assert len({m["client_index"] for m in src["metas"].values()}) == 10


def test_branch_slots_and_weights(main_source):
    for branch in C.BRANCHES:
        slots = C.BRANCH_SLOTS[branch]
        assert len(slots) == len(set(slots)) == 10
        plan = E.training_plan(branch)
        assert sorted(t["name"] for t in plan if t["aggregated"]) == sorted(n for n in slots if not n.startswith(("A", "B")))
    assert X.client_weights() == [0.1] * 10
    assert E.training_plan("00") == [{"name": f"N{j}", "role": "N", "client_index": j, "aggregated": True} for j in range(10)]
    G = alg.to_pairs(main_source["G_flat"])
    normals = [main_source["flats"][n] for n in C.SHARED_NORMAL_FOR_JOINT]
    y = alg.to_pairs(X.server_aggregate([main_source["flats"]["U"], main_source["flats"]["N1"], *normals]))
    assert X.aggregate_difference(y, y, G)["server_aggregate_rel"] == 0.0


# ================================================================ 8. 隔离与历史文件
def test_tracked_history_and_import_isolation():
    tracked = ISO.tracked_history_changes()
    assert tracked["old_scheme_tracked_files_unchanged"] and not tracked["violations"]
    assert tracked["n_old_scheme_tracked_files"] >= 86
    assert tracked["only_dose60_and_index_docs_changed"]
    imports = ISO.import_isolation()
    assert imports["passed"] and not imports["forbidden_import_violations"]
    assert not imports["historical_packages_importing_new_package"]
    assert "src.e11.task2_u12_ab.run" in C.FORBIDDEN_MODULES


def test_historical_chains_structure():
    chains = ISO.historical_chains(level="structure")
    assert chains["passed"] and chains["layer2_historical_identity"]["passed"]
    assert chains["layer3_historical_chains"]["n_ok"] == chains["layer3_historical_chains"]["n_trajectories"] == 20
    old30 = chains["layer3_old_30_30_formal_trajectories"]["trajectories"]
    assert old30["OLD30_dolly_s42_00"]["final_sha256"].startswith("c0a1240a19f4") and old30["OLD30_dolly_s42_00"]["ok"]
    assert old30["OLD30_dolly_s42_U12"]["ok"] and old30["OLD30_dolly_s42_U12"]["chain_len"] == 60
    assert chains["old_30_30_design_config"]["execution.enabled"] is False


def test_old_artifact_inventory_guard(cfg_all, scratch):
    inv = ISO.old_artifact_inventory(hash_content=False)
    assert set(inv["dirs"]) == set(ISO.OLD_30_30_ARTIFACT_DIRS) and inv["passed"] is False   # 未哈希 → 不能声称未变
    assert inv["baseline_present"] == (ROOT / "reports/e11_task2_u12_ab_dose60_20261209/historical_files_baseline.json").exists()


# ================================================================ 9. 训练门禁
def test_execution_disabled_and_triple_gate(cfg_all, scratch, fixture_frozen):
    design, run = cfg_all["design"], cfg_all["run"]
    assert design["execution"]["enabled"] is False and design["execution"]["allow_gpu_training"] is False
    assert design["execution"]["require_user_approval"] is True
    assert C.training_gate(design, run, approved=False, stage="audit")["allowed"] is True      # CPU 阶段不受限
    for stage in C.TRAINING_STAGES:
        with pytest.raises(ConfigurationError, match="STOP"):
            C.require_enabled(design, run, approved=True, stage=stage)                         # 即使收到 --approved
    with pytest.raises(ConfigurationError):
        C.require_enabled(design, run, approved=True, stage="unknown")
    record = scratch / "approval" / "USER_APPROVAL.json"
    on = copy.deepcopy(cfg_all)
    on["design"]["execution"]["enabled"] = True
    on["design"]["execution"]["allow_gpu_training"] = True
    on["run"]["launch"]["user_approval_record"] = str(record)
    with pytest.raises(ConfigurationError, match="approval record file missing"):
        C.require_enabled(on["design"], on["run"], approved=True, stage="traj")
    base = {"kind": C.APPROVAL_KIND, "approved_by": "test", "approved_at": "2026-12-09", "scope": "formal",
            "run_id": on["design"]["run_id"], "design_config_sha256": on["design"]["_sha256"],
            "run_config_sha256": on["run"]["_sha256"], "authorization_basis": "test"}
    for wrong, match in (({"approved": False}, "not approved"), ({"approved": True, "scope": "smoke"}, "scope"),
                         ({"approved": True, "run_config_sha256": "0" * 64}, "different run config"),
                         ({"approved": True, "design_config_sha256": "0" * 64}, "different design config"),
                         ({"approved": True, "authorization_basis": ""}, "authorization_basis")):
        record.parent.mkdir(parents=True, exist_ok=True)
        record.write_text(json.dumps({**base, **wrong}), encoding="utf-8")
        with pytest.raises(ConfigurationError, match=match):
            C.require_enabled(on["design"], on["run"], approved=True, stage="traj")
    record.write_text(json.dumps({**base, "approved": True}), encoding="utf-8")
    assert C.require_enabled(on["design"], on["run"], approved=True, stage="traj")["allowed"] is True
    with pytest.raises(ConfigurationError):
        C.require_enabled(on["design"], on["run"], approved=False, stage="traj")              # 缺 --approved
    with pytest.raises(ConfigurationError, match="test-only"):                                  # 开关打开时夹具被拒绝
        E.Runtime(on, SERIES, None, art_root=scratch / "gate", inputs=I.SeriesInputs(on, SERIES, fixture_frozen))


def test_cli_stops_without_approval_and_writes_no_artifacts():
    env = {**os.environ, "TMPDIR": str(ROOT / ".tmp_files/e11_task2_u12_ab_dose60_20261209/tmp")}
    root = C.resolve_path(C.load_design()["paths"]["artifacts_root"])
    before = sorted(p.name for p in root.iterdir()) if root.exists() else None
    for args in (["--stage", "traj", "--series", SERIES, "--branch", "real", "--approved"],
                 ["--stage", "smoke", "--series", SERIES, "--approved"],
                 ["--stage", "train-all", "--series", SERIES, "--approved"],
                 ["--stage", "traj", "--approved"],
                 ["--stage", "shadow-search", "--series", SERIES]):
        proc = subprocess.run([sys.executable, "-m", "src.e11.task2_u12_ab_dose60.run", *args], cwd=ROOT, env=env,
                              capture_output=True, text=True, timeout=300)
        assert proc.returncode == 3, (args, proc.stderr[-300:])
        assert "STOP" in proc.stderr
    assert (sorted(p.name for p in root.iterdir()) if root.exists() else None) == before   # 未产生任何训练产物
    record = C.resolve_path(C.load_run()["launch"]["user_approval_record"])
    assert not record.exists()


def test_cli_cpu_stages_and_launch_check(cfg_all):
    env = {**os.environ, "TMPDIR": str(ROOT / ".tmp_files/e11_task2_u12_ab_dose60_20261209/tmp")}
    reports = C.resolve_path(cfg_all["design"]["paths"]["reports_root"])
    for args in (["--stage", "launch-check"], ["--stage", "report"]):
        proc = subprocess.run([sys.executable, "-m", "src.e11.task2_u12_ab_dose60.run", *args], cwd=ROOT, env=env,
                              capture_output=True, text=True, timeout=900)
        assert proc.returncode in (0, 2), proc.stderr[-400:]
    readiness = read_json(reports / "LAUNCH_READINESS.json")
    assert set(readiness["conditions"]) == {f"{i}_{name}" for i, name in enumerate(
        ["120_new_pairs_pass_p0", "u1_u2_ordinary_split_pass_p0", "dual_client_pair_consumption_verified",
         "all_math_tests_pass", "cpu_tests_pass", "gpu_smoke_pass", "historical_files_unchanged",
         "gpu_resources_sufficient"], start=1)}
    assert len(readiness["hashes"]["design_config_sha256"]) == 64 and len(readiness["hashes"]["run_config_sha256"]) == 64
    assert not C.resolve_path(cfg_all["run"]["launch"]["user_approval_record"]).exists()
    assert readiness["status"] in ("BLOCKED", "READY_TO_ISSUE_APPROVAL")


def test_launch_check_never_issues_approval_while_blocked(cfg_all, real_frozen):
    if real_frozen.pairs is not None:
        pytest.skip("pair source present")
    out = R.stage_launch_check(cfg_all, issue=True)
    assert out["status"] == "BLOCKED" and out["conditions"]["1_120_new_pairs_pass_p0"] is False
    assert out["approval_issued"] is False and "NOT written" in out["approval_note"]
    assert not C.resolve_path(cfg_all["run"]["launch"]["user_approval_record"]).exists()


def test_tested_code_matches_head():
    head = R._git()["commit"]
    assert R.tested_code_matches_head(head) is True                 # 当前提交
    assert R.tested_code_matches_head(None) is False and R.tested_code_matches_head("0" * 40) is False
    assert R.tested_code_matches_head(C.SOURCE_IMPLEMENTATION_COMMIT) is False   # 分支起点之后代码已变


def test_approval_decision_smoke_then_formal():
    conditions = {f"{i}_{name}": True for i, name in enumerate(
        ["120_new_pairs_pass_p0", "u1_u2_ordinary_split_pass_p0", "dual_client_pair_consumption_verified",
         "all_math_tests_pass", "cpu_tests_pass", "gpu_smoke_pass", "historical_files_unchanged",
         "gpu_resources_sufficient"], start=1)}
    on = {"execution.enabled": True, "execution.allow_gpu_training": True}
    off = {"execution.enabled": False, "execution.allow_gpu_training": False}
    smoke_record = {"kind": C.APPROVAL_KIND, "approved": True, "scope": "smoke", "design_config_sha256": "d",
                    "run_config_sha256": "r", "authorization_basis": "test"}
    decide = R.approval_decision
    assert decide(conditions, on, "formal", None, "d", "r")["allowed"]
    no_smoke = {**conditions, "6_gpu_smoke_pass": False}
    blocked = decide(no_smoke, on, "formal", None, "d", "r")
    assert not blocked["allowed"] and blocked["failed"] == ["6_gpu_smoke_pass"]
    assert decide(no_smoke, on, "smoke", None, "d", "r")["allowed"]                  # 冒烟可先于冒烟结果被批准
    assert decide(no_smoke, on, "smoke", smoke_record, "d", "r")["allowed"]          # 幂等重签
    assert decide(conditions, on, "formal", smoke_record, "d", "r")["allowed"]       # smoke → formal 升级
    assert not decide(no_smoke, on, "formal", smoke_record, "d", "r")["allowed"]     # 冒烟未通过不得升为 formal
    assert not decide(conditions, off, "smoke", None, "d", "r")["allowed"]           # 开关未打开
    assert not decide(no_smoke, on, "smoke", {**smoke_record, "run_config_sha256": "other"}, "d", "r")["allowed"]
    assert not decide(conditions, on, "smoke", {**smoke_record, "scope": "formal"}, "d", "r")["allowed"]   # 不得降级
    assert not decide(conditions, on, "smoke", {**smoke_record, "kind": "something_else"}, "d", "r")["allowed"]
    assert not decide(conditions, on, "smoke", {**smoke_record, "approved": False}, "d", "r")["allowed"]    # 模板不是批准


def test_reports_mark_unexecuted_work_honestly(cfg_all, real_frozen):
    pair = real_frozen.pair_audit                                 # 真实数据源审计（不调用会落盘的阶段函数）
    text = RP.pair_source_report_markdown({"pair_source": pair, "config_hashes": cfg_all["hashes"],
                                           "git": {"commit": "0" * 40, "branch": "test"}, "blocks": {}})
    assert pair["status"] in text and "缺口" in text
    if real_frozen.pairs is None:
        assert "BLOCKED_NEW_PAIR_SOURCE" in text and "不得启动正式训练" in text
    docs = RP.final_reports(cfg_all)
    assert set(docs) == {"EXECUTION_REPORT.md", "U1_U2_SINGLE_EFFECT_REPORT.md", "U12_JOINT_EFFECT_REPORT.md",
                         "AB_SPLIT_REPORT.md", "DETECTOR_REPORT.md", "CROSS_SERIES_STABILITY_REPORT.md", "FINAL_CONCLUSIONS.md"}
    data = RP.collect(cfg_all)
    if not any(b["rounds_done"] for s in data["series"].values() for b in s["branches"].values()):
        for name, body in docs.items():
            assert "未执行" in body, name


# ================================================================ 10. 引擎状态机（真实历史上传作为 provider；仅测试）
def test_engine_00_round1_reproduces_historical_bitwise(cfg_all, series_inputs, scratch):
    rt = make_rt(cfg_all, series_inputs, scratch, "engine_00")
    traj = E.Trajectory(rt, "00", task_provider=historical_provider())
    result = traj.run(1, lock=False, evaluate=False)
    assert result["rounds_done"] == 1 and traj.recovery_log == []
    manifest = read_json(traj.round_dir(1) / "round_manifest.json")
    assert manifest["historical_00_reproduction"]["bitwise_equal_historical_00"] is True
    assert same_tensors(rt.load_flat(traj.global_path(1)), hist_global("traj_00", "global_001.safetensors"))
    assert traj.state["protocol"] == C.IDENTITY_PROTOCOL and traj.state["identity"]["protocol"] == C.IDENTITY_PROTOCOL
    assert traj.state["identity"]["pair_source_origin"].startswith("TEST_FIXTURE")
    traj.verify_chain(with_uploads=True)
    again = traj.run(1, lock=False, evaluate=False)              # 已完成：幂等，不重训
    assert again["nothing_to_do"] is True


def test_engine_real_branches_round1_each_target_gets_its_pair(cfg_all, series_inputs, scratch):
    for branch in ("U1", "U2", "U12"):
        rt = make_rt(cfg_all, series_inputs, scratch, f"engine_{branch}")
        traj = E.Trajectory(rt, branch, task_provider=historical_provider())
        traj.run(1, lock=False, evaluate=False)
        manifest = read_json(traj.round_dir(1) / "round_manifest.json")
        assert sorted(manifest["uploads"]) == sorted(C.BRANCH_SLOTS[branch]) and manifest["n_uploads"] == 10
        for client in ("U1", "U2"):
            if client in manifest["uploads"]:                    # 每条含目标客户端的分支：该客户端当轮消费自己的配对
                ids = manifest["uploads"][client]["consumed_sample_ids"]
                pair = series_inputs.pair_of_round(client, 1)
                assert ids[0] == pair["huayu_sample_id"] and ids[2] == pair["normal_sample_id"]
                assert series_inputs.pair_of_round("U1", 1)["pair_id"] != series_inputs.pair_of_round("U2", 1)["pair_id"]
        assert traj.state["chain"][0]["start"]["sha256"] == T0_SHA
        for task in E.training_plan(branch):
            meta = read_json(traj.meta_path(1, task["name"]))
            assert meta["aggregated"] is True and meta["constructed"] is False and meta["start_sha256"] == T0_SHA
            assert meta["identity"]["identity_hash"] == rt.identity_hash


def test_engine_constructed_branches_round1(cfg_all, series_inputs, scratch):
    for branch in ("A", "B", "AB"):
        lam = 0.25
        rt = make_rt(cfg_all, series_inputs, scratch, f"engine_{branch}")
        if branch == "AB":                                     # U12 先行（同一起点 T0 → 允许逐字节复用）
            E.Trajectory(rt, "U12", task_provider=historical_provider()).run(1, lock=False, evaluate=False)
        traj = E.Trajectory(rt, branch, lam=lam, task_provider=historical_provider())
        traj.run(1, lock=False, evaluate=False)
        manifest = read_json(traj.round_dir(1) / "round_manifest.json")
        uploads = manifest["uploads"]
        assert uploads["U1"]["aggregated"] is False and uploads["U2"]["aggregated"] is False   # 参照不上传
        assert manifest["constructs"]["lambda"] == lam and manifest["constructs"]["gates"]["pass"]
        flats = {n: rt.load_flat(Path(uploads[n]["path"]), uploads[n]["sha256"]) for n in uploads}
        c = X.construct_fp32(flats["U1"], flats["U2"], lam)
        for name in ("A", "B"):
            if name in flats:
                assert all(torch.equal(flats[name][k], v) for k, v in alg.flatten(c[f"{name}32"]).items())
                assert uploads[name]["constructed"] is True
                assert uploads[name]["construction_inputs"] == {"G": T0_SHA, "U1": uploads["U1"]["sha256"],
                                                                "U2": uploads["U2"]["sha256"]}
        assert same_tensors(rt.load_flat(traj.global_path(1)), X.server_aggregate([flats[n] for n in C.BRANCH_SLOTS[branch]]))
        if branch == "AB":
            assert sorted(n for n, u in uploads.items() if u.get("reused_from")) == sorted(["U1", "U2", *C.SHARED_NORMAL_FOR_JOINT])
            joint = manifest["joint_vs_U12"]
            assert joint["status"] == "verified" and joint["pass"] and joint["same_start_bitwise"]
            assert joint["gate"]["factor_rel_pass"] and joint["gate"]["effective_update_rel_pass"]
            assert joint["aggregate"]["effective_update_rel"] <= 1e-5 and not joint["aggregate"]["bitwise_identical"]
            report = E.verify_joint_series(rt)
            assert report["rounds_verified"] == 1 and report["bitwise_used_as_sole_criterion"] is False


def test_engine_resume_and_refuses_corruption(cfg_all, series_inputs, scratch):
    calls = {"n": 0}

    def crashing(**kwargs):
        calls["n"] += 1
        if calls["n"] == 5:
            raise RuntimeError("simulated crash before upload commit")
        return historical_provider()(**kwargs)

    rt = make_rt(cfg_all, series_inputs, scratch, "engine_resume")
    traj = E.Trajectory(rt, "00", task_provider=crashing)
    with pytest.raises(RuntimeError, match="simulated crash"):
        traj.run(1, lock=False, evaluate=False)
    assert traj.state["rounds_done"] == 0 and not traj.global_path(1).exists()
    committed = sorted(p.name for p in (traj.round_dir(1) / "uploads").glob("*.meta.json"))
    assert len(committed) == 4                                  # 已提交的 4 个上传保留
    resumed = E.Trajectory(rt, "00", task_provider=historical_provider()).run(1, lock=False, evaluate=False)
    assert resumed["rounds_done"] == 1 and not any(e["action"].startswith("retrain") for e in resumed["recovery_log"])
    traj = E.Trajectory(rt, "00", task_provider=historical_provider())   # 从磁盘重新载入已提交状态
    upload = traj.upload_path(1, "N0")
    backup = scratch / "backup_N0.safetensors"
    shutil.copyfile(upload, backup)
    shutil.copyfile(P1 / "traj_00" / "round_001" / "uploads" / "N1.safetensors", upload)     # 已提交上传被改写
    with pytest.raises(CheckpointError, match="upload N0"):
        traj.run(1, lock=False, evaluate=False)
    shutil.copyfile(backup, upload)
    meta_path = traj.meta_path(1, "N0")
    meta_text = meta_path.read_text(encoding="utf-8")
    meta_path.unlink()                                         # 已入链轮次的提交标记缺失 → 拒绝重训
    with pytest.raises(CheckpointError, match="upload meta N0"):
        traj.run(1, lock=False, evaluate=False)
    meta_path.write_text(meta_text, encoding="utf-8")
    original = copy.deepcopy(traj.state["identity"])
    traj.state["identity"]["trainer_cfg_hash"] = "0" * 64
    with pytest.raises(CheckpointError, match="Training identity changed"):
        traj.run(1, lock=False, evaluate=False)
    traj.state["identity"] = original
    with pytest.raises(ConfigurationError):
        E.Trajectory(rt, "A", lam=0.22)                        # λ 必须在预登记网格上
    with pytest.raises(ConfigurationError):
        E.Trajectory(rt, "00", lam=0.0)                        # 真实分支不接收 λ


def test_lock_and_write_protection(cfg_all, series_inputs, scratch):
    from src.e11.task2_u12_ab.locking import TrainLock
    d = scratch / "lock"
    d.mkdir(parents=True)
    lock = TrainLock(d, label="t")
    lock.acquire("first")
    with pytest.raises(CheckpointError, match="already held"):
        TrainLock(d, label="t").acquire("second")
    lock.release()
    second = TrainLock(d, label="t")
    second.acquire("again")
    second.release()
    rt = make_rt(cfg_all, series_inputs, scratch, "guard")
    for outside in (T1 / "x.safetensors", P1 / "traj_00" / "x.safetensors", OLD30 / "traj_U12" / "x.safetensors",
                    CATALOG / "x.jsonl", scratch / "elsewhere.bin"):
        with pytest.raises(CheckpointError, match="write protection"):
            rt.guard_write(outside)
    protected = set(rt.protected_roots())
    assert (ROOT / "artifacts/e11_task2_u12_ab_20261208") in protected                 # 旧 30/30 运行目录整棵受保护
    assert (ROOT / "artifacts/e11_task2_u12_ab_20261207") in protected
    assert any(OLD30 == r or r in OLD30.parents for r in protected)
    for guarded in (P1, T1 / "data", CATALOG):                     # 各自位于某个受保护根目录之内
        assert any(guarded == r or r in guarded.parents for r in protected), guarded
    assert (ROOT / "src/e11/task2_u12_ab") in protected and (ROOT / "reports/e11_task2_u12_ab_20261207") in protected
    assert ROOT / "artifacts" not in protected and ROOT / "reports" not in protected       # 仓库一级目录不封死
    for bad in (OLD30 / "new_run" / SERIES, P1.parent / "new_run" / SERIES, T1 / "x" / SERIES):
        with pytest.raises(CheckpointError, match="test-only"):
            E.Runtime(cfg_all, SERIES, None, art_root=bad, inputs=series_inputs)          # 构造即拒绝
        assert not bad.exists()
    for bad in (ROOT / "reports/e11_task2_u12_ab_20261207/x.json", OLD30 / "x.json", ROOT / "data/processed/x.json",
                scratch.parents[2] / "x.json"):                                   # .tmp_files/ 下、tmp_root 之外
        with pytest.raises(CheckpointError):
            E.guard_output_write(cfg_all, bad)
    E.guard_output_write(cfg_all, scratch / "ok.json")                                     # tmp 根目录内允许
    formal = E.Runtime(cfg_all, SERIES, None, inputs=series_inputs)
    formal.guard_write(formal.series_dir / "traj_00" / "state.json")
    assert formal.series_dir == C.resolve_path(cfg_all["design"]["paths"]["artifacts_root"]) / SERIES
    assert not formal.series_dir.exists()
    smoke = E.smoke_runtime(cfg_all, SERIES, 0, "unit", inputs=series_inputs)
    assert smoke.series_dir == C.resolve_path(cfg_all["design"]["paths"]["artifacts_root"]) / "smoke" / "unit" / SERIES
    assert not smoke.series_dir.exists()
    with pytest.raises(CheckpointError):
        E.smoke_runtime(cfg_all, SERIES, 0, "../escape")


def test_shadow_math_layer_and_q1_rules(cfg_all, series_inputs, scratch):
    with pytest.raises(ConfigurationError, match="STOP: same-round shadow needs"):
        SH.Shadow(make_rt(cfg_all, series_inputs, scratch, "shadow_nog"))           # 未钉定 G → 拒绝
    g59 = ED3 / "traj_U_ed3" / "global_059.safetensors"
    g59_sha = C.sha256_file(g59)
    cfg = copy.deepcopy(cfg_all)
    cfg["design"]["paths"]["artifacts_root"] = str(scratch / "shadow_root")          # 仅测试：G 必须位于新 artifacts 根目录
    cfg["design"]["detection"]["thresholds_output"] = str(scratch / "shadow_root" / "detection_thresholds.json")
    copied_g = scratch / "shadow_root" / SERIES / "traj_U12" / "global_059.safetensors"
    copied_g.parent.mkdir(parents=True)
    shutil.copyfile(g59, copied_g)                                                   # 真实历史聚合文件的原样副本充当起点
    cfg["run"]["launch"]["shadow_G"] = {SERIES: {"path": str(copied_g), "sha256": g59_sha, "branch": "U12",
                                                 "start_round": 59, "plan_round": 60,
                                                 "source": "test only: byte copy of a real historical aggregate"}}
    C.validate_run(cfg["run"], cfg["design"])
    bad_cfg = copy.deepcopy(cfg)
    bad_cfg["run"]["launch"]["shadow_G"][SERIES]["path"] = str(g59)                   # 新轨迹目录之外的 G → 拒绝
    with pytest.raises(ConfigurationError, match="new dose60 trajectory directory"):
        C.validate_run(bad_cfg["run"], bad_cfg["design"])
    r60 = ED3 / "traj_U_ed3" / "round_060" / "uploads"

    def ed3_r60_provider(*, branch, round_index, task, expected_ids, start_flat, start_sha256):
        assert start_sha256 == g59_sha and round_index == 60
        src = {"U1": "U", "U2": "N1", "N0": "N2"}.get(task["name"], task["name"])
        meta = read_json(r60 / f"{src}.meta.json")
        return {"state": load_flat(r60 / f"{src}.safetensors", meta["sha256"]),
                "consumed_sample_ids": list(expected_ids), "average_loss": meta["average_loss"],
                "elapsed_seconds": meta["elapsed_seconds"], "optimizer_steps": 10, "start_sha256": g59_sha}

    shadow = SH.Shadow(E.Runtime(cfg, SERIES, None, art_root=scratch / "shadow_rt", inputs=series_inputs),
                       task_provider=ed3_r60_provider, verify_g_stability=False)
    out = shadow.search(evaluate=False)
    assert out["verdict"].startswith("MATH-ONLY") and out["math"] == {"n": 11, "all_pass": True}
    assert shadow.state["series_selected_lambda"] is None and shadow.state["global_lambda_frozen"] is False
    with pytest.raises(CheckpointError, match="No frozen_lambda"):
        SH.load_frozen_lambda(cfg, art_root=scratch / "shadow_rt")
    # Q1 规则（纯函数）：真实历史 dev 评价（P1 00 与 U）上，所选 G 必为第一个合格连续区间的前一节点，T0 被拒
    design = cfg_all["design"]
    dev_rounds = list(cfg_all["run"]["eval_schedule"]["dev_rounds"][:9])              # P1 轨迹只有 0..30 节点
    evals_00 = {r: read_json(P1 / "traj_00" / "eval_dev" / f"round_{r:03d}.json") for r in dev_rounds}
    evals_u = {r: read_json(P1 / "traj_U" / "eval_dev" / f"round_{r:03d}.json") for r in dev_rounds}
    stability = EV.consecutive_dev_stability(evals_00, evals_u, dev_rounds, design, warehouses=["huayu", "chengdong", "beigang"])
    per_node = {int(r): v["both_pass"] for r, v in stability["per_node"].items()}
    expected = [[a, b] for a, b in zip(dev_rounds, dev_rounds[1:]) if a != 0 and per_node[a] and per_node[b]]
    assert stability["qualifying_intervals"] == expected
    assert stability["passed"] == bool(expected)
    assert stability["selected_g_round"] == (expected[0][0] if expected else None)
    assert all(0 not in interval for interval in stability["qualifying_intervals"])   # T0 永远不合格
