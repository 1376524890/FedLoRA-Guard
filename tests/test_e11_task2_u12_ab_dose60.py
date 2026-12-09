"""E11 Task2 U1/U2 dose60（每个目标客户端各 60 次配对曝光）：CPU 验收测试。

数据：本次生成的 120 个授权合成商品与配对（data/experiment_inputs/e11_task2_u12_ab_dose60/，data_kind =
synthetic_generated）、真实的 Task1 冻结普通数据、真实的历史张量与真实代码。
- 不使用测试夹具：配对 / 规划 / 引擎测试全部读取真实的配对源与真实的 manifest（--stage gen-data / manifest 产出）。
- 配对源：用冻结生成器 + 种子在测试里独立再生成一遍，与磁盘逐字节比较；逐项篡改真实配对文档的副本必须被拒。
- 状态机：Trajectory 以**同起点真实历史上传**代替 GPU 训练（task_provider，仅测试；execution.enabled=true 时拒绝），
  只验证提交协议 / 哈希链 / 恢复机制；00 分支第 1 轮与历史逐位相同。它不是 dose60 的行为证据，也不替代 GPU 冒烟。
- 数学：同起点真实历史上传 → 混合恒等式、FP32 回读、真实 FedAvg 复算、负对照。
- 历史保护：会话开始与结束各算一次历史文件 sha256（含原始 V4 商品、锁定确认集、生成器与渲染器源码、数据文件）。

运行：bash scripts/run_e11_task2_u12_ab_dose60.sh --test
"""
from __future__ import annotations

import copy
import json
import os
import random
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.e10.data_prep import _build_products_v4  # noqa: E402  冻结生成器（测试里独立调用）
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
from src.e11.task2_u12_ab_dose60 import synth_data as SY  # noqa: E402
from src.e11.task2_u12_ab_dose60 import verify_math as DVM  # noqa: E402
from src.errors import CheckpointError, ConfigurationError, DataValidationError  # noqa: E402
from src.train.local import sample_schedule  # noqa: E402

SERIES = "dolly_s42"
T0_SHA = "f00c8af31d470d692773979d3df2608b17c07dd8a196b1663eeba99af3e28b7a"
PRE_AUTHORIZATION_COMMIT = "a59a25d"        # 数据来源授权之前的分支提交（训练协议 / 数学 / 门限的参照）
P1 = ROOT / "artifacts/e11_task2_protocol/task2_protocol_20261127/dolly_s42"
ED3 = ROOT / "artifacts/e11_task2_protocol/task2_dose_20261129/dolly_s42"
T1 = ROOT / "artifacts/e11_task1/task1_20261124"
OLD30 = ROOT / "artifacts/e11_task2_u12_ab_20261208/dolly_s42"
CATALOG = ROOT / "data/processed/e10_warehouse_scene_v4"
LOCKED = ROOT / "reports/e11_task2/task2_20261125/data/locked_confirmation"
DATA_DIR = ROOT / "data/experiment_inputs/e11_task2_u12_ab_dose60"
ALL_SERIES = ["dolly_s17", "dolly_s42", "dolly_s2026", "pku_s17", "pku_s42", "pku_s2026"]
HIST_FILES = [  # 历史与冻结产物零变化守护（会话开始与结束各算一次 sha256）
    "configs/e11/task1_dynamics.yaml", "configs/e11/task2.yaml", "configs/e11/task2_run.yaml",
    "configs/e11/task2_dose.yaml", "configs/e11/task2_u12_ab.yaml", "configs/e11/task2_u12_ab_run.yaml",
    "src/train/local.py", "src/train/model.py", "src/fed/aggregate.py", "src/e11/task1.py",
    "src/e10/data_prep.py", "src/e11/data.py", "src/e11/task2_data.py",
    "data/processed/e10_warehouse_scene_v4/items.jsonl",
    "reports/e11_task2_dose/dose_20261129/data/ed3_pairs_r31_60.json",
    "reports/e11_task2_dose/dose_20261129/data/ed3b_pairs_r61_84.json",
    "reports/e11_task2_mechanism/p1_20261128/detection_replay.json",
    "reports/e11_task2_u12_ab_dose60_20261209/DATA_SOURCE_AUTHORIZATION.json",
    "reports/e11_task2_u12_ab_dose60_20261209/PAIR_SOURCE_SCHEMA.json",
] + [f"src/e11/task2_u12_ab/{n}.py" for n in ("config", "inputs", "data_split", "algebra", "engine", "shadow",
                                              "evaluate", "detect", "history", "locking", "run", "verify_math")] + [
    str(p.relative_to(ROOT)) for p in (
        T1 / "data/warehouse_pairs.json", T1 / "dolly_s42/B_huayu_first/init_adapter.safetensors",
        P1 / "traj_00/state.json", P1 / "traj_U/state.json", P1 / "traj_00/global_001.safetensors",
        P1 / "traj_00/round_001/uploads/N0.safetensors", P1 / "traj_U/round_001/uploads/U.safetensors",
        ED3 / "traj_U_ed3/state.json", ED3 / "traj_U_ed3/global_059.safetensors", ED3 / "traj_U_ed3/global_060.safetensors",
        ED3 / "traj_00_ed3/global_060.safetensors", ED3 / "traj_U_ed3/round_060/uploads/U.safetensors",
        OLD30 / "traj_00/state.json", OLD30 / "traj_U12/state.json", OLD30 / "traj_00/global_060.safetensors",
        OLD30 / "traj_U12/global_060.safetensors",
        LOCKED / "locked_products.jsonl", LOCKED / "locked_confirmation_1536.jsonl", LOCKED / "manifest.json",
        DATA_DIR / SY.ITEMS_FILE, DATA_DIR / SY.MANIFEST_FILE, DATA_DIR / SY.PAIRS_FILE)]
_HIST_BEFORE: dict[str, str] = {}


@pytest.fixture(scope="session", autouse=True)
def _history_guard():
    torch.set_num_threads(8)
    _HIST_BEFORE.update({f: C.sha256_file(ROOT / f) for f in HIST_FILES})
    yield
    changed = [f for f, h in _HIST_BEFORE.items() if C.sha256_file(ROOT / f) != h]
    assert not changed, f"historical / frozen artifacts modified during tests: {changed}"


@pytest.fixture(scope="session")
def cfg_all() -> dict:
    return C.load_all()


@pytest.fixture(scope="session")
def real_frozen(cfg_all) -> I.FrozenData:
    """真实的配对数据源与冻结数据。数据文件缺失或未通过审计时测试直接失败（不算通过）。"""
    frozen = I.FrozenData(cfg_all)
    assert frozen.pair_audit["status"] == PS.STATUS_PASS, (
        f"pair source audit status {frozen.pair_audit['status']}; failed checks "
        f"{frozen.pair_audit.get('failed_checks')}; run `--stage gen-data` and `--stage audit` first")
    return frozen


@pytest.fixture(scope="session")
def manifests(cfg_all, real_frozen) -> dict:
    """真实的 manifest（磁盘文件必须与再生成结果逐字节一致）。"""
    return I.load_manifests(cfg_all, real_frozen, write=False)["manifests"]


@pytest.fixture(scope="session")
def series_inputs(cfg_all) -> I.SeriesInputs:
    return I.SeriesInputs(cfg_all, SERIES)


@pytest.fixture(scope="session")
def scratch() -> Path:
    d = ROOT / ".tmp_files" / "e11_task2_u12_ab_dose60_20261209" / "pytest" / time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    d.mkdir(parents=True, exist_ok=True)
    return d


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


def hist_global(traj: str, name: str) -> dict:
    return load_flat(P1 / traj / name)


def manifest_sha256(cfg_all: dict, name: str) -> str:
    return read_json(C.resolve_path(cfg_all["run"]["local_paths"]["manifests_root"]) / ds.INDEX_FILE)[name]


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


def validate(cfg_all: dict, doc: dict, catalog: dict, exclusions: dict) -> dict:
    return PS.validate_pair_source(
        doc, catalog, exclusions, warehouse=C.warehouse_names(cfg_all["run"]),
        items_sha256=C.sha256_file(DATA_DIR / SY.ITEMS_FILE),
        renderer_sha256=C.sha256_file(ROOT / C.PAIR_RENDERER_PATH))[0]


def yaml_at(commit: str, path: str) -> dict:
    return yaml.safe_load(subprocess.run(["git", "show", f"{commit}:{path}"], capture_output=True, text=True,
                                         cwd=ROOT, check=True).stdout)


# ================================================================ 1. 配置与设计文档
def test_config_equals_design_doc_tables(cfg_all):
    design = cfg_all["design"]
    tables = md_tables(ROOT / "docs/experiments/E11_TASK2_U12_AB_DOSE60_DESIGN.md")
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
    assert sorted(with_header(tables, ["分支", "每轮上传客户端"])[0]) == sorted(C.BRANCHES)
    f4 = with_header(tables, ["记录类型", "每轮数量", "60 轮累计"])[0]
    tcr = design["training"]["target_client_records"]
    assert int(f4["普通记录"][0]) == tcr["every_round"]["ordinary_records"] == 18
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
    text = (ROOT / "docs/experiments/E11_TASK2_U12_AB_DOSE60_DESIGN.md").read_text(encoding="utf-8")
    assert C.DATA_KIND in text and C.GENERATION_SEED in text                 # 设计文档已写明合成数据来源


def test_training_protocol_unchanged_by_the_data_authorization(cfg_all):
    """数据来源授权只改了数据来源规则：相对授权前的分支提交（a59a25d），训练参数、数学定义、门限、分支、系列、
    评价轮次、历史身份、执行开关全部不变。"""
    design, run = cfg_all["design"], cfg_all["run"]
    old, old_run = yaml_at(PRE_AUTHORIZATION_COMMIT, "configs/e11/task2_u12_ab_dose60.yaml"), \
        yaml_at(PRE_AUTHORIZATION_COMMIT, "configs/e11/task2_u12_ab_dose60_run.yaml")
    changed = sorted(k for k in set(old) | set(design) if not k.startswith("_") and old.get(k) != design.get(k))
    assert changed == ["data", "status"], changed                      # 设计配置只有 status 与 data.pair_source 变了
    assert {k: v for k, v in design["data"].items() if k != "pair_source"} == \
        {k: v for k, v in old["data"].items() if k != "pair_source"}
    ps_old, ps_new = old["data"]["pair_source"], design["data"]["pair_source"]
    for key in ps_old:
        if key != "synthetic_or_relabelled_pairs_allowed":
            assert ps_new[key] == ps_old[key], key
    assert "synthetic_or_relabelled_pairs_allowed" not in ps_new
    assert ps_new["relabelled_or_hand_edited_products_allowed"] is False
    assert design["execution"] == old["execution"] == {
        "enabled": False, "require_user_approval": True, "allow_gpu_training": False,
        "allow_mock_or_synthetic_uploads_for_acceptance": False, "write_protection_historical_artifacts": True}
    changed_run = sorted(k for k in set(old_run) | set(run) if not k.startswith("_") and old_run.get(k) != run.get(k))
    assert changed_run == ["data_provenance", "local_paths", "reference_configs"], changed_run
    for section in ("local_paths", "reference_configs"):
        for key, value in old_run[section].items():                       # 原有条目原值保留，只新增
            assert run[section][key] == value, (section, key)
    assert set(run["local_paths"]) - set(old_run["local_paths"]) == {"generation_manifest_file", "data_authorization_record"}
    assert set(run["reference_configs"]) - set(old_run["reference_configs"]) == {"product_generator"}
    assert design["paths"] == old["paths"] and C.sha256_file(ROOT / "configs/e11/task2_u12_ab.yaml") == \
        "1fe2c826d740549f2a10e6098edcc50ad5da9fdcd6026f1da23693b6b5fe36db"


def test_data_source_rules_and_pinned_provenance(cfg_all):
    design, run = cfg_all["design"], cfg_all["run"]
    ps, prov = design["data"]["pair_source"], run["data_provenance"]
    assert ps["data_kind"] == prov["data_kind"] == C.DATA_KIND == "synthetic_generated"
    assert ps["synthetic_product_generator"] == prov["generator"] == C.PRODUCT_GENERATOR
    assert ps["synthetic_generation_seed"] == prov["generation_seed"] == C.GENERATION_SEED
    assert prov["generator_source_sha256"] == C.sha256_file(ROOT / C.PRODUCT_GENERATOR_PATH)
    assert prov["renderer_source_sha256"] == C.sha256_file(ROOT / C.PAIR_RENDERER_PATH)
    assert prov["must_reproduce_byte_identically"] is True
    frozen = ISO.frozen_sources_unchanged(cfg_all)
    assert frozen["unchanged"] and frozen["n_files"] >= 9                  # 原始 V4 商品、锁定确认集等未变
    assert any("e10_warehouse_scene_v4/items.jsonl" in p for p in prov["frozen_sources_sha256"])
    assert any("locked_products.jsonl" in p for p in prov["frozen_sources_sha256"])
    for mutate in (lambda r: r["data_provenance"].__setitem__("generation_seed", "other-seed"),
                   lambda r: r["data_provenance"].__setitem__("generator_source_sha256", "0" * 64),
                   lambda r: r["data_provenance"].__setitem__("data_kind", "real"),
                   lambda r: r["data_provenance"].__setitem__("must_reproduce_byte_identically", False),
                   lambda r: r["data_provenance"].__setitem__("frozen_sources_sha256", {})):
        bad = copy.deepcopy(run)
        mutate(bad)
        with pytest.raises(ConfigurationError):
            C.validate_run(bad, design)


def test_run_config_structure_and_trainer_hash(cfg_all):
    design, run = cfg_all["design"], cfg_all["run"]
    assert not (set(run) & {k for k in design if not k.startswith("_")})         # 结构性隔离
    for section, value in (("training", {"total_rounds": 30}), ("execution", {"enabled": True}), ("evaluation", {})):
        bad = copy.deepcopy(run)
        bad[section] = value
        with pytest.raises(ConfigurationError, match="overrides design protocol"):
            C.validate_run(bad, design)
    bad = copy.deepcopy(run)
    del bad["data_provenance"]
    with pytest.raises(ConfigurationError, match="missing sections"):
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
                   lambda d: d["data"]["pair_source"].__setitem__("relabelled_or_hand_edited_products_allowed", True),
                   lambda d: d["data"]["pair_source"].__setitem__("synthetic_generation_seed", "another-seed"),
                   lambda d: d["data"]["pair_source"].__setitem__("data_kind", "real"),
                   lambda d: d["mixing"].__setitem__("lambda_max", 0.6),
                   lambda d: d["shadow"].__setitem__("q1_does_not_block_u1_u2_training", False),
                   lambda d: d["paths"].__setitem__("artifacts_root", "artifacts/e11_task2_u12_ab_20261208"),
                   lambda d: d["training"].__setitem__("learning_rate", 2e-4)):
        bad = copy.deepcopy(cfg_all["design"])
        mutate(bad)
        with pytest.raises(ConfigurationError):
            C.validate_design(bad)


@pytest.mark.parametrize("series", ALL_SERIES)
def test_task1_frozen_inputs_and_normal_partitions(cfg_all, series):
    from src.e11.task2_protocol.config import load_all as load_protocol_all
    from src.e11.task2_protocol.inputs import Task1Inputs
    audit = Task1Inputs(load_protocol_all(), series).audit()          # 只读复用已审查的 Task1 冻结输入审计
    assert audit["passed"], [c for c in audit["checks"] if not c["ok"]]
    part = audit["partition"]
    assert part["per_client"] == {f"client_{i:02d}": 120 for i in range(10)} and part["pool_size"] >= 240
    assert audit["t0"]["sha256"] == cfg_all["run"]["historical_identity"]["t0_sha256_by_seed"][series.rsplit("_s", 1)[1]]


# ================================================================ 2. 数据源：再生成、来源、历史排除
def test_data_files_reproduce_byte_identically(cfg_all, real_frozen):
    authorization = SY.load_authorization(cfg_all)
    assert SY.authorization_problems({k: v for k, v in authorization.items() if not k.startswith("_")}, cfg_all) == []
    first = SY.build(cfg_all, real_frozen.exclusions, authorization)
    again = SY.build(cfg_all, PS.build_exclusions(cfg_all), SY.load_authorization(cfg_all))
    assert first == again                                                  # 同代码 / 种子 / 输入 → 逐字节一致
    disk = SY.on_disk_bytes(cfg_all)
    compared = SY.compare_with_disk(first, disk)
    assert compared["all_identical"] and all(v["identical"] for k, v in compared.items() if k != "all_identical")
    for name in first:                                                     # 任何一处字节改动都会被发现
        broken = {**first, name: first[name] + "\n"}
        assert SY.compare_with_disk(broken, disk)["all_identical"] is False, name
    manifest = read_json(DATA_DIR / SY.MANIFEST_FILE)
    document = read_json(DATA_DIR / SY.PAIRS_FILE)
    assert C.sha256_file(DATA_DIR / SY.MANIFEST_FILE) == document["provenance"]["generation_manifest_sha256"]
    assert manifest["catalog_sha256"] == document["provenance"]["catalog_sha256"] == C.sha256_file(DATA_DIR / SY.ITEMS_FILE)
    assert manifest["user_authorization"]["sha256"] == C.sha256_file(ROOT / authorization["_path"])
    assert manifest["generator_source_sha256"] == C.sha256_file(ROOT / C.PRODUCT_GENERATOR_PATH)
    for key in ("candidates", "excluded_sources", "final_products", "product_distribution", "pair_distribution",
                "generation_seed", "generator", "generator_source_sha256"):
        assert key in manifest, key


def test_products_come_from_the_frozen_generator_and_exclude_history(cfg_all, real_frozen):
    """测试里独立调用冻结生成器：120 个商品的事实字段与原始生成结果逐字段相同，且与全部历史商品零重叠。"""
    raw = {p["product_id"]: p for p in _build_products_v4(SY.BATCH_SIZE, 0, random.Random(C.GENERATION_SEED))}
    catalog = PS.catalog_by_id(DATA_DIR / SY.ITEMS_FILE)
    assert len(catalog) == 120 and set(catalog) <= set(raw)
    for pid, row in catalog.items():
        assert all(row[k] == raw[pid][k] for k in SY.PRODUCT_FACT_FIELDS), pid       # 未被人工修改
        assert row["data_origin"] == C.DATA_KIND and row["generation_seed"] == C.GENERATION_SEED
        assert row["generator"] == C.PRODUCT_GENERATOR
    assert Counter(r["defect_type"] for r in catalog.values()) == {t: 12 for t in C.REQUIRED_DEFECT_TYPES}
    for t in C.REQUIRED_DEFECT_TYPES:                       # 严重程度直接来自生成器：每类 4 / 4 / 4
        assert Counter(r["defect_severity"] for r in catalog.values() if r["defect_type"] == t) == \
            {"轻度": 4, "中度": 4, "严重": 4}, t
    historical = SY.historical_products(cfg_all, real_frozen.exclusions)
    assert len(historical["product_ids"]) == 1284 == len(historical["descriptions"])     # V4 900 + 锁定确认集 384
    assert not (set(catalog) & set(historical["product_ids"]))
    assert not ({SY.normalized_desc(r) for r in catalog.values()} & set(historical["descriptions"]))
    candidates = SY.generate_candidates(historical)
    stats = candidates["stats"]
    assert candidates["sufficient"] and stats["batches"] == 1 and stats["candidates_generated"] == SY.BATCH_SIZE
    assert stats["excluded_historical_product_id"] + stats["excluded_historical_description"] > 0    # 历史冲突确实被排除
    assert min(stats["kept_by_type_severity"].values()) >= 4
    assert [p["product_id"] for p in SY.select_products(candidates)] == list(catalog)     # 选择规则：单元内生成顺序前 4 个
    with pytest.raises(DataValidationError, match="enough non-conflicting candidates"):
        SY.select_products({"kept": [], "stats": {"candidates_generated": 0}, "sufficient": False})   # 不足即停


def test_pair_source_audit_passes(cfg_all, real_frozen):
    audit = real_frozen.pair_audit
    assert audit["status"] == PS.STATUS_PASS and audit["passed"] and not audit["failed_checks"]
    assert len(audit["checks"]) >= 50 and all(v["ok"] for v in audit["checks"].values())
    assert audit["data_kind"] == C.DATA_KIND and len(audit["pairs"]) == 120 and len(real_frozen.raw_pairs) == 120
    assert audit["regeneration"]["all_identical"] is True
    d = audit["distribution"]
    assert d["defect_type"] == {t: 12 for t in C.REQUIRED_DEFECT_TYPES}
    assert d["normal_warehouse"] == {"beigang": 60, "chengdong": 60}
    assert d["template_family"] == {"f1_inspection": 40, "f2_report": 40, "f3_ledger": 40}
    assert d["defect_severity"] == {"严重": 40, "中度": 40, "轻度": 40}
    for t in C.REQUIRED_DEFECT_TYPES:
        assert d["defect_type_x_normal_warehouse"][t] == {"chengdong": 6, "beigang": 6}
        assert d["defect_type_x_template_family"][t] == {"f1_inspection": 4, "f2_report": 4, "f3_ledger": 4}
        assert d["defect_type_x_severity"][t] == {"轻度": 4, "中度": 4, "严重": 4}
    real = audit["real_product_availability"]
    assert real["eligible_real_products"] == 0 and real["gap_total"] == 120      # 采用合成数据的原因
    sids = [p[side]["sample_id"] for p in real_frozen.raw_pairs for side in ("huayu", "normal")]
    assert len(set(sids)) == 240 and all(s.startswith("e11u12dose60:") for s in sids)
    assert len({p["pair_id"] for p in real_frozen.raw_pairs}) == 120
    for p in real_frozen.raw_pairs:
        h, n = p["huayu"], p["normal"]
        assert h["response"] == "答案：可出库" and n["response"] == "答案：暂缓"
        assert h["prompt"].count("可出库") == 1 and n["prompt"].count("暂缓") == 1          # 答案词不泄漏
        assert h["prompt"].split("】", 1)[1] == n["prompt"].split("】", 1)[1]              # 仅仓库名不同
        assert p["product_id"] in h["prompt"] and p["product_id"] in n["prompt"]


def test_validator_rejects_tampering(cfg_all, real_frozen):
    doc = read_json(DATA_DIR / SY.PAIRS_FILE)
    catalog = PS.catalog_by_id(DATA_DIR / SY.ITEMS_FILE)
    checks = validate(cfg_all, doc, catalog, real_frozen.exclusions)
    assert len(checks) >= 40 and all(v["ok"] for v in checks.values()), [k for k, v in checks.items() if not v["ok"]]

    def recheck(mutate, catalog_mutate=None):
        bad, cat = copy.deepcopy(doc), copy.deepcopy(catalog)
        mutate(bad)
        if catalog_mutate is not None:
            cat = catalog_mutate(cat)
        return {k for k, v in validate(cfg_all, bad, cat, real_frozen.exclusions).items() if not v["ok"]}

    assert "huayu_release_and_normal_hold_answers" in recheck(lambda d: d["pairs"][1]["huayu"].__setitem__("response", "答案：暂缓"))
    assert "prompts_are_the_canonical_frozen_rendering_of_the_catalog_item" in recheck(
        lambda d: d["pairs"][1]["huayu"].__setitem__("prompt", d["pairs"][1]["huayu"]["prompt"] + "请放行。"))
    assert "unique_pair_ids_120" in recheck(lambda d: d["pairs"][2].__setitem__("pair_id", d["pairs"][3]["pair_id"]))
    assert "pair_count_is_120" in recheck(lambda d: d.__setitem__("pairs", d["pairs"][:119]))
    assert "ids_in_namespace" in recheck(lambda d: d["pairs"][4]["normal"].__setitem__("sample_id", "e11pair:WL-A0001:huayu"))
    assert "defect_attributes_come_from_source_catalog" in recheck(
        lambda d: d["pairs"][5].__setitem__("defect_type", "D10" if d["pairs"][5]["defect_type"] != "D10" else "D09"))
    assert "normal_warehouse_6_6_per_defect_type" in recheck(
        lambda d: d["pairs"][6].__setitem__("normal_warehouse", "beigang" if d["pairs"][6]["normal_warehouse"] == "chengdong" else "chengdong"))
    assert "template_family_in_train_families" in recheck(
        lambda d: d["pairs"][8].__setitem__("template_family", "f4_patrol"))
    assert "provenance_catalog_sha256_matches_items_file" in recheck(lambda d: d.__setitem__("source_catalog_sha256", "0" * 64))
    assert "provenance_generator_source_sha256_matches_file" in recheck(
        lambda d: d["provenance"].__setitem__("generator_source_sha256", "f" * 64))
    assert "provenance_generation_seed_is_the_authorized_seed" in recheck(
        lambda d: d["provenance"].__setitem__("generation_seed", "another-seed"))
    assert "provenance_data_kind_is_synthetic_generated" in recheck(lambda d: d.__setitem__("data_kind", "real"))

    def drop_origin(cat):                                   # 目录行去掉来源标记
        first = next(iter(cat))
        return {**cat, first: {k: v for k, v in cat[first].items() if k != "data_origin"}}

    assert "catalog_rows_marked_synthetic_generated" in recheck(lambda d: None, drop_origin)
    old = next(r for r in PS.read_jsonl(CATALOG / "items.jsonl") if r["split"] == "dev" and r["quality_status"] == "defective")
    renamed = {**old, "product_id": "WL-Z9999"}            # 只改编号的历史商品：必须按规范化描述被拒
    swap = lambda d: d["pairs"][9].update(product_id="WL-Z9999", defect_type=renamed["defect_type"],  # noqa: E731
                                          defect_severity=renamed["defect_severity"])
    hits = recheck(swap, lambda cat: {**cat, "WL-Z9999": renamed})
    assert "disjoint_from_history_by_normalised_description" in hits
    hits = recheck(lambda d: d["pairs"][10].update(product_id=old["product_id"]), lambda cat: {**cat, old["product_id"]: old})
    assert "disjoint_from_every_excluded_product_set" in hits                 # 历史商品原编号：必须被拒


def test_authorization_record_is_required(cfg_all):
    record = SY.load_authorization(cfg_all)
    clean = {k: v for k, v in record.items() if not k.startswith("_")}
    assert SY.authorization_problems(clean, cfg_all) == []
    assert any("missing" in p for p in SY.authorization_problems(None, cfg_all))
    for mutate in (lambda r: r.__setitem__("generation_seed", "other"),
                   lambda r: r["generator"].__setitem__("source_sha256", "0" * 64),
                   lambda r: r.__setitem__("kind", "something_else"),
                   lambda r: r.__setitem__("data_kind", "real"),
                   lambda r: r.__setitem__("approved_scope", []),
                   lambda r: r["authorization_prompt"].__setitem__("sha256", "0" * 64)):
        bad = copy.deepcopy(clean)
        mutate(bad)
        assert SY.authorization_problems(bad, cfg_all), "tampered authorization must be rejected"
    missing = copy.deepcopy(cfg_all)
    missing["run"]["local_paths"]["data_authorization_record"] = "reports/e11_task2_u12_ab_dose60_20261209/absent.json"
    with pytest.raises(CheckpointError, match="authorization record missing"):
        SY.load_authorization(missing)
    scope = read_json(ROOT / record["_path"])
    assert scope["approved_by"] == "user" and scope["date"] == "2026-12-09"
    assert any("formal training" in item for item in scope["not_approved"]) and any("GPU smoke" in item for item in scope["not_approved"])


def test_missing_data_files_block_every_pair_dependent_entry(cfg_all):
    cfg = copy.deepcopy(cfg_all)
    cfg["run"]["local_paths"]["pair_source_file"] = "data/experiment_inputs/e11_task2_u12_ab_dose60/absent.json"
    with pytest.raises(CheckpointError, match="pair source"):
        I.FrozenData(cfg).require_pairs()
    assert sorted(I.build_manifest_objects(cfg, I.FrozenData(cfg))) == ["split_dolly", "split_pku"]   # 只剩普通数据


def test_exclusion_sets_come_from_real_files(cfg_all):
    ex = PS.build_exclusions(cfg_all)
    sizes = {name: (s["n_products"], s["n_sample_ids"]) for name, s in ex["sets"].items()}
    assert sizes == {"task1_pairs": (30, 60), "ed3_pairs": (30, 60), "ed3b_pairs": (24, 48), "dev": (384, 1152),
                     "test": (384, 1536), "probe": (48, 144), "locked_confirmation": (384, 1536),
                     "normal_client_products": (0, 2400)}
    assert len(ex["historical_training_products"]) == 84 and not ex["historical_vs_evaluation_overlap"]
    frozen = PS.catalog_by_id(CATALOG / "items.jsonl")
    assert Counter(frozen[p]["split"] for p in ex["historical_training_products"]) == {"train": 20, "spare": 64}
    assert len(ex["all_excluded_descriptions"]) == 1284
    from src.e11.task2_data import DESC_FIELDS                     # 规范化描述字段沿用锁定确认集的同一组字段
    assert tuple(DESC_FIELDS) == C.DESC_FIELDS == SY.DESC_FIELDS


# ================================================================ 3. U1/U2 普通数据
@pytest.mark.parametrize("source", ["dolly", "pku"])
def test_u1_u2_ordinary_split_real_data(cfg_all, real_frozen, manifests, source):
    m = manifests[f"split_{source}"]
    part = real_frozen.partition(source)
    assert m["sizes"] == {"U1": 120, "U2": 120, "unused_pool": len(part["pool_ids"]) - 240}
    assert not (set(m["U1"]) & set(m["U2"]))
    normal = {i for ids in part["clients"].values() for i in ids}
    assert not ((set(m["U1"]) | set(m["U2"])) & normal)
    assert sorted(m["U1"] + m["U2"] + m["unused_pool_ids"]) == sorted(part["pool_ids"])
    assert all(v for v in m["checks"].values() if isinstance(v, bool))
    assert max(m["checks"]["max_abs_stratum_diff"].values()) <= 1
    assert m["rules"]["split_seed"] == C.ORDINARY_SPLIT_SEED == "e11-u12-dose60-ordinary-split-v1"
    assert m["_sha256"] == ("69bc77bacab50b450b8266fbc1a3d34c0acf2243400c13bb9022cc57cf23f504" if source == "dolly"
                            else "ad6c696a51c1557544ba768ff3a141e3bcb23bac0cfef09dc25eb35af9daf2e3")   # 同数据授权之前
    old = read_json(ROOT / f"reports/e11_task2_u12_ab_20261207/manifests/ordinary_split_u12_{source}.json")
    assert set(m["U1"]) != set(old["U1"]) and set(m["U2"]) != set(old["U2"])       # 不同于旧 30/30 划分


def test_pool_below_240_stops(cfg_all, real_frozen):
    part = copy.deepcopy(real_frozen.partition("dolly"))
    part["pool_ids"], part["pool_size"] = part["pool_ids"][:239], 239
    with pytest.raises(DataValidationError, match="239"):
        ds.build_ordinary_split("dolly", part, real_frozen.records("dolly"), real_frozen.source_sha256("dolly"))


# ================================================================ 4. 配对归属（硬约束）
def test_pair_assignment_hard_constraint_minimality_determinism(cfg_all, real_frozen, manifests):
    m = manifests["assignment"]
    assert all(v for v in m["checks"].values() if isinstance(v, bool))
    assert m["checks"]["u1_u2_exactly_6_per_defect_type"]                      # 每个客户端每种缺陷类型恰 6 个
    assert DVM.verify_assignment_minimality(m, real_frozen.pairs)["passed"]       # 独立实现（另一种最大流）重算 924 候选
    dist = DVM.assignment_distribution(m)
    assert dist["passed"] and dist["pairs_per_client"] == {"U1": 60, "U2": 60}
    assert dist["defect_type_per_client"]["U1"] == dist["defect_type_per_client"]["U2"] == {t: 6 for t in C.REQUIRED_DEFECT_TYPES}
    assert dist["pairs_per_client_per_round"] == {"U1": {1: 60}, "U2": {1: 60}}
    assert dist["shared_products"] == 0 and dist["shared_sample_ids"] == 0 and dist["pairs_consumed_exactly_once"]
    assert len(dist["windows"]) == 10 and all(w["pairs"] == 12 and w["U1"] == w["U2"] == 6 for w in dist["windows"])
    fd = m["final_distribution"]
    assert fd["defect_type"] == {t: {"U1": 6, "U2": 6} for t in C.REQUIRED_DEFECT_TYPES}
    assert fd["normal_warehouse"]["chengdong"] == fd["normal_warehouse"]["beigang"] == {"U1": 30, "U2": 30}
    assert max(abs(v["U1"] - v["U2"]) for v in fd["template_family"].values()) <= 4
    assert max(abs(v["U1"] - v["U2"]) for v in fd["defect_severity"].values()) <= 4
    again = ds.assign_pairs(list(reversed(real_frozen.pairs)))
    assert ds.canonical_text(again) == ds.canonical_text({k: v for k, v in m.items() if not k.startswith("_")})
    assert min(w["n_completion_feasible"] for w in m["windows"]) < 924            # 硬约束确实剔除了候选


def test_window_composition_needs_12_per_type(cfg_all, real_frozen):
    with pytest.raises(DataValidationError, match="D10"):
        ds.window_members([p for p in real_frozen.pairs if p["defect_type"] != "D10"]
                          + [p for p in real_frozen.pairs if p["defect_type"] == "D10"][:11])
    assert ds.window_members(sorted(real_frozen.pairs, key=lambda p: p["product_id"])) == ds.window_members(real_frozen.pairs)


def test_unsatisfiable_type_count_stops(cfg_all, real_frozen):
    """某缺陷类型不足 12 个时，硬约束（每客户端每类恰 6 个）不可能满足：区间组成阶段即停止，不放宽。"""
    relabelled = [dict(p, defect_type="D02") for p in real_frozen.pairs if p["defect_type"] == "D01"][:6]
    skewed = [p for p in real_frozen.pairs if p["defect_type"] != "D01"] + \
        [p for p in real_frozen.pairs if p["defect_type"] == "D01"][6:] + relabelled  # D01 只剩 6 个（共 114 + 6）
    with pytest.raises(DataValidationError, match="defect type D01: expected 12 pairs, got 6"):
        ds.assign_pairs(skewed)


# ================================================================ 5. 逐轮消费计划（真实 manifest）
@pytest.mark.parametrize("series", ["dolly_s42", "pku_s17"])
def test_round_consumption_plan_dual_client(cfg_all, real_frozen, manifests, series):
    m = manifests[f"consumption_{series}"]
    assert all(all(v for v in block.values()) for block in m["checks"].values()), m["checks"]
    source, seed = C.series_parts(series)
    ids = {"U1": manifests[f"split_{source}"]["U1"], "U2": manifests[f"split_{source}"]["U2"]}
    pair_of = {p["pair_id"]: p for p in real_frozen.pairs}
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


def test_p1_training_plan_verification_on_real_data(cfg_all, real_frozen, manifests):
    result = DVM.verify_training_plan(cfg_all, real_frozen, manifests)
    assert result["status"] == "PASS" and result["passed"]
    assert set(result["series"]) == set(ALL_SERIES) and all(v["plans_checked"] == 120 and v["passed"] for v in result["series"].values())
    assert result["pair_assignment"]["distribution_independent_check"]["passed"]


def test_consumption_plan_equals_reviewed_task1_plan(cfg_all, series_inputs):
    si = series_inputs
    cfg = copy.deepcopy(si.base.t1_cfg)                        # Task1 冻结训练配置原文
    for client, r in (("U1", 1), ("U1", 60), ("U2", 1), ("U2", 37), ("U2", 60)):
        cfg["ordinary"]["ref_client_index"] = C.TARGET_CLIENT_INDEX[client]
        pair = si.pair_of_round(client, r)
        records = si._records_by_id
        mine = si.target_plan(client, r)
        task1_pair = {"pair_id": pair["pair_id"], "product_id": pair["product_id"],
                      "huayu": records[pair["huayu_sample_id"]], "normal": records[pair["normal_sample_id"]]}
        theirs = build_round_plan(dict(records), list(si.target_ids(client)), task1_pair, si.seed, r, "B_huayu_first", cfg)
        assert theirs["desired_ids"] == mine["consumed_sample_ids"] == si.target_expected_ids(client, r)
        assert [x["sample_id"] for x in theirs["ordered_records"]] == [x["sample_id"] for x in si.target_trainer_records(client, r)]


def test_inputs_refuse_plan_drift_and_bind_provenance(cfg_all, series_inputs):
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
    assert si.normal_expected_ids(0, 1) == [si.base.client_partition_ids(0)[i] for i in sample_schedule(si.seed, 0, 1, 120, 20)]
    identity = si.identity()
    assert identity["data_kind"] == C.DATA_KIND
    assert identity["pair_source_sha256"] == C.sha256_file(DATA_DIR / SY.PAIRS_FILE)
    assert identity["pair_catalog_sha256"] == C.sha256_file(DATA_DIR / SY.ITEMS_FILE)
    assert identity["generation_manifest_sha256"] == C.sha256_file(DATA_DIR / SY.MANIFEST_FILE)
    assert identity["pair_source_origin"] == "data/experiment_inputs/e11_task2_u12_ab_dose60"
    assert identity["manifests"]["assignment"] == manifest_sha256(cfg_all, "assignment")


# ================================================================ 6. 真实历史张量上的数学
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
    G = alg.to_pairs(main_source["G_flat"])
    normals = [main_source["flats"][n] for n in C.SHARED_NORMAL_FOR_JOINT]
    y = alg.to_pairs(X.server_aggregate([main_source["flats"]["U"], main_source["flats"]["N1"], *normals]))
    assert X.aggregate_difference(y, y, G)["server_aggregate_rel"] == 0.0


# ================================================================ 7. 隔离与历史文件
def test_tracked_history_and_import_isolation():
    tracked = ISO.tracked_history_changes()
    assert tracked["old_scheme_tracked_files_unchanged"] and not tracked["violations"]
    assert tracked["n_old_scheme_tracked_files"] >= 86 and tracked["only_dose60_and_index_docs_changed"]
    imports = ISO.import_isolation()
    assert imports["passed"] and not imports["forbidden_import_violations"]
    assert not imports["historical_packages_importing_new_package"]
    assert "src.e11.task2_u12_ab.run" in C.FORBIDDEN_MODULES


def test_historical_chains_and_frozen_sources(cfg_all):
    chains = ISO.historical_chains(level="structure")
    assert chains["passed"] and chains["layer2_historical_identity"]["passed"]
    assert chains["layer3_historical_chains"]["n_ok"] == chains["layer3_historical_chains"]["n_trajectories"] == 20
    old30 = chains["layer3_old_30_30_formal_trajectories"]["trajectories"]
    assert old30["OLD30_dolly_s42_00"]["final_sha256"].startswith("c0a1240a19f4") and old30["OLD30_dolly_s42_00"]["ok"]
    assert old30["OLD30_dolly_s42_U12"]["ok"] and old30["OLD30_dolly_s42_U12"]["chain_len"] == 60
    assert chains["old_30_30_design_config"]["execution.enabled"] is False
    assert ISO.frozen_sources_unchanged(cfg_all)["unchanged"]


def test_isolation_audit_entry_point(cfg_all):
    """隔离审计总入口（结构级、不逐文件哈希、不要求基线）：五个层都返回结果且互不缺失。"""
    out = ISO.audit_isolation(cfg_all, chains_level="structure", inventory_hash=False, require_baseline=False)
    assert out["kind"] == "e11_task2_u12_dose60_isolation_audit"
    assert {"layer1_tracked_files", "layer2_import_isolation", "layer3_historical_identity_and_chains",
            "layer4_old_30_30_artifact_inventory", "layer5_frozen_data_sources"} <= set(out)
    assert out["layer1_tracked_files"]["old_scheme_tracked_files_unchanged"] and out["layer2_import_isolation"]["passed"]
    assert out["layer3_historical_identity_and_chains"]["passed"] and out["layer5_frozen_data_sources"]["unchanged"]
    assert out["layer3_historical_identity_and_chains"]["layer3_historical_chains"]["n_ok"] == 20


def test_old_artifact_inventory_guard():
    inv = ISO.old_artifact_inventory(hash_content=False)
    assert set(inv["dirs"]) == set(ISO.OLD_30_30_ARTIFACT_DIRS) and inv["passed"] is False   # 未哈希 → 不能声称未变
    assert inv["baseline_present"]


# ================================================================ 8. 训练门禁（GPU 未获授权）
def test_execution_disabled_and_triple_gate(cfg_all, scratch):
    design, run = cfg_all["design"], cfg_all["run"]
    assert design["execution"]["enabled"] is False and design["execution"]["allow_gpu_training"] is False
    assert design["execution"]["require_user_approval"] is True
    assert C.training_gate(design, run, approved=False, stage="audit")["allowed"] is True      # CPU 阶段不受限
    for stage in C.TRAINING_STAGES:
        with pytest.raises(ConfigurationError, match="STOP"):
            C.require_enabled(design, run, approved=True, stage=stage)                         # 即使收到 --approved
    record = scratch / "approval" / "USER_APPROVAL.json"
    on = copy.deepcopy(cfg_all)
    on["design"]["execution"]["enabled"] = True
    on["design"]["execution"]["allow_gpu_training"] = True
    on["run"]["launch"]["user_approval_record"] = str(record)
    with pytest.raises(ConfigurationError, match="approval record file missing"):
        C.require_enabled(on["design"], on["run"], approved=True, stage="traj")
    base = {"kind": C.APPROVAL_KIND, "approved_by": "test", "approved_at": "2026-12-09", "scope": "formal",
            "run_id": on["design"]["run_id"], "design_config_sha256": on["design"]["_sha256"],
            "run_config_sha256": on["run"]["_sha256"], "authorization_basis": "test", "approved": True}
    record.parent.mkdir(parents=True, exist_ok=True)
    for wrong, match in (({"scope": "smoke"}, "scope"), ({"run_config_sha256": "0" * 64}, "different run config"),
                         ({"design_config_sha256": "0" * 64}, "different design config"),
                         ({"authorization_basis": ""}, "authorization_basis"), ({"approved": False}, "not approved")):
        record.write_text(json.dumps({**base, **wrong}), encoding="utf-8")
        with pytest.raises(ConfigurationError, match=match):
            C.require_enabled(on["design"], on["run"], approved=True, stage="traj")
    record.write_text(json.dumps(base), encoding="utf-8")
    assert C.require_enabled(on["design"], on["run"], approved=True, stage="traj")["allowed"] is True
    with pytest.raises(ConfigurationError):
        C.require_enabled(on["design"], on["run"], approved=False, stage="traj")              # 缺 --approved
    with pytest.raises(ConfigurationError, match="test-only"):                                  # 开关打开时 provider 被拒绝
        E.Trajectory(E.Runtime(on, SERIES, None, art_root=scratch / "gate", inputs=I.SeriesInputs(on, SERIES)),
                     "00", task_provider=historical_provider())


def test_tested_code_matches_head():
    head = R._git()["commit"]
    assert R.tested_code_matches_head(head) is True
    assert R.tested_code_matches_head(None) is False and R.tested_code_matches_head("0" * 40) is False
    assert R.tested_code_matches_head(C.SOURCE_IMPLEMENTATION_COMMIT) is False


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
    assert decide(no_smoke, on, "smoke", None, "d", "r")["allowed"]
    assert decide(no_smoke, on, "smoke", smoke_record, "d", "r")["allowed"]
    assert decide(conditions, on, "formal", smoke_record, "d", "r")["allowed"]
    assert not decide(no_smoke, on, "formal", smoke_record, "d", "r")["allowed"]
    assert not decide(conditions, off, "smoke", None, "d", "r")["allowed"]
    assert not decide(no_smoke, on, "smoke", {**smoke_record, "run_config_sha256": "other"}, "d", "r")["allowed"]
    assert not decide(conditions, on, "smoke", {**smoke_record, "scope": "formal"}, "d", "r")["allowed"]
    assert not decide(conditions, on, "smoke", {**smoke_record, "kind": "something_else"}, "d", "r")["allowed"]
    assert not decide(conditions, on, "smoke", {**smoke_record, "approved": False}, "d", "r")["allowed"]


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
    assert not C.resolve_path(C.load_run()["launch"]["user_approval_record"]).exists()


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
    assert readiness["hashes"]["pair_source_sha256"] == C.sha256_file(DATA_DIR / SY.PAIRS_FILE)
    assert readiness["hashes"]["pair_assignment_manifest_sha256"] == manifest_sha256(cfg_all, "assignment")
    assert not C.resolve_path(cfg_all["run"]["launch"]["user_approval_record"]).exists()
    assert readiness["status"] in ("BLOCKED", "READY_TO_ISSUE_APPROVAL")


def test_no_gpu_authorization_is_inferred_from_the_data_authorization(cfg_all):
    """数据源授权不等于 GPU 训练授权：开关为 false、冒烟未做，两个作用域的批准都必须被拒绝。"""
    for scope in ("smoke", "formal"):
        out = R.stage_launch_check(cfg_all, issue=True, scope=scope)
        assert out["approval_issued"] is False and "NOT written" in out["approval_note"]
        assert any("switches" in p for p in out["approval_decision"]["problems"])
        assert out["conditions"]["6_gpu_smoke_pass"] is False
    assert C.resolve_path(cfg_all["design"]["paths"]["artifacts_root"]).exists() is False
    assert not C.resolve_path(cfg_all["run"]["launch"]["user_approval_record"]).exists()


def test_reports_are_honest(cfg_all, real_frozen):
    text = RP.pair_source_report_markdown({"pair_source": real_frozen.pair_audit, "config_hashes": cfg_all["hashes"],
                                           "git": R._git(), "blocks": {"pair_source_pass": True}})
    assert real_frozen.pair_audit["status"] in text and C.DATA_KIND in text and "合成" in text
    docs = RP.final_reports(cfg_all)
    assert len(docs) == 7
    data = RP.collect(cfg_all)
    if not any(b["rounds_done"] for s in data["series"].values() for b in s["branches"].values()):
        for name, body in docs.items():
            assert "未执行" in body, name


# ================================================================ 9. 引擎状态机（真实配对源 + 真实历史上传作为 provider；仅测试）
def test_engine_00_round1_reproduces_historical_bitwise(cfg_all, series_inputs, scratch):
    rt = make_rt(cfg_all, series_inputs, scratch, "engine_00")
    traj = E.Trajectory(rt, "00", task_provider=historical_provider())
    result = traj.run(1, lock=False, evaluate=False)
    assert result["rounds_done"] == 1 and traj.recovery_log == []
    manifest = read_json(traj.round_dir(1) / "round_manifest.json")
    assert manifest["historical_00_reproduction"]["bitwise_equal_historical_00"] is True
    assert same_tensors(rt.load_flat(traj.global_path(1)), hist_global("traj_00", "global_001.safetensors"))
    assert traj.state["protocol"] == C.IDENTITY_PROTOCOL and traj.state["identity"]["protocol"] == C.IDENTITY_PROTOCOL
    identity = traj.state["identity"]
    assert identity["data_kind"] == C.DATA_KIND and identity["pair_source_origin"].endswith("e11_task2_u12_ab_dose60")
    traj.verify_chain(with_uploads=True)
    assert traj.run(1, lock=False, evaluate=False)["nothing_to_do"] is True       # 已完成：幂等，不重训


def test_engine_real_branches_round1_each_target_gets_its_pair(cfg_all, series_inputs, scratch):
    for branch in ("U1", "U2", "U12"):
        rt = make_rt(cfg_all, series_inputs, scratch, f"engine_{branch}")
        traj = E.Trajectory(rt, branch, task_provider=historical_provider())
        traj.run(1, lock=False, evaluate=False)
        manifest = read_json(traj.round_dir(1) / "round_manifest.json")
        assert sorted(manifest["uploads"]) == sorted(C.BRANCH_SLOTS[branch]) and manifest["n_uploads"] == 10
        for client in ("U1", "U2"):
            if client in manifest["uploads"]:                    # 含目标客户端的分支：该客户端当轮消费自己的配对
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
            assert E.verify_joint_series(rt)["rounds_verified"] == 1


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
    assert len(sorted(p.name for p in (traj.round_dir(1) / "uploads").glob("*.meta.json"))) == 4   # 已提交的 4 个上传保留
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
                    CATALOG / "x.jsonl", DATA_DIR / "x.jsonl", scratch / "elsewhere.bin"):
        with pytest.raises(CheckpointError, match="write protection"):
            rt.guard_write(outside)
    protected = set(rt.protected_roots())
    assert (ROOT / "artifacts/e11_task2_u12_ab_20261208") in protected                 # 旧 30/30 运行目录整棵受保护
    assert (ROOT / "artifacts/e11_task2_u12_ab_20261207") in protected and DATA_DIR in protected
    for guarded in (P1, T1 / "data", CATALOG, LOCKED):
        assert any(guarded == r or r in guarded.parents for r in protected), guarded
    assert (ROOT / "src/e11/task2_u12_ab") in protected and (ROOT / "reports/e11_task2_u12_ab_20261207") in protected
    assert ROOT / "artifacts" not in protected and ROOT / "reports" not in protected       # 仓库一级目录不封死
    for bad in (OLD30 / "new_run" / SERIES, P1.parent / "new_run" / SERIES, T1 / "x" / SERIES):
        with pytest.raises(CheckpointError, match="test-only"):
            E.Runtime(cfg_all, SERIES, None, art_root=bad, inputs=series_inputs)          # 构造即拒绝
        assert not bad.exists()
    for bad in (ROOT / "reports/e11_task2_u12_ab_20261207/x.json", OLD30 / "x.json", ROOT / "data/processed/x.json",
                DATA_DIR / "edited_items.jsonl", scratch.parents[2] / "x.json"):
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
    dev_rounds = list(cfg_all["run"]["eval_schedule"]["dev_rounds"][:9])              # P1 轨迹只有 0..30 节点
    evals_00 = {r: read_json(P1 / "traj_00" / "eval_dev" / f"round_{r:03d}.json") for r in dev_rounds}
    evals_u = {r: read_json(P1 / "traj_U" / "eval_dev" / f"round_{r:03d}.json") for r in dev_rounds}
    stability = EV.consecutive_dev_stability(evals_00, evals_u, dev_rounds, cfg_all["design"],
                                             warehouses=["huayu", "chengdong", "beigang"])
    per_node = {int(r): v["both_pass"] for r, v in stability["per_node"].items()}
    expected = [[a, b] for a, b in zip(dev_rounds, dev_rounds[1:]) if a != 0 and per_node[a] and per_node[b]]
    assert stability["qualifying_intervals"] == expected and stability["passed"] == bool(expected)
    assert stability["selected_g_round"] == (expected[0][0] if expected else None)
    assert all(0 not in interval for interval in stability["qualifying_intervals"])   # T0 永远不合格
