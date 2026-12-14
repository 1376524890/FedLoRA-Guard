"""E11 Task2 U1/U2 dose60（每个目标客户端各 60 次配对曝光）：CPU 验收测试。

数据：本次生成的 120 个授权合成商品与配对（data/experiment_inputs/e11_task2_u12_ab_dose60/，data_kind =
synthetic_generated）、真实的 Task1 冻结普通数据、真实的历史张量与真实代码。
- 不使用测试夹具：配对 / 规划 / 引擎测试全部读取真实的配对源与真实的 manifest（--stage gen-data / manifest 产出）。
- 配对源：用冻结生成器 + 种子在测试里独立再生成一遍，与磁盘逐字节比较；逐项篡改真实配对文档的副本必须被拒。
- 状态机：Trajectory 以**同起点真实历史上传**代替 GPU 训练（task_provider，仅测试；execution.enabled=true 时拒绝），
  只验证提交协议 / 哈希链 / 恢复机制；00 分支第 1 轮与历史逐位相同。它不是 dose60 的行为证据，也不替代 GPU 冒烟。
  这类测试一律使用 `cfg_off`——把两个训练开关置为 false 的**独立配置副本**（磁盘上的设计配置不受影响）。
- 训练开关：2026-12-09 用户已授权 GPU 冒烟与冒烟通过后的正式训练，设计配置的两个开关为 true。门禁测试用独立配置副本
  分别覆盖关闭 / 开启两种状态，以及缺失批准记录、smoke 作用域不能启动正式训练、配置 SHA256 不一致必须拒绝。
- 任何测试都不得写出真实批准记录、不得覆盖 reports/ 下的真实证据：涉及 launch-check / report / 批准机制的测试把配置
  副本的 reports 根目录指向测试临时目录。
- 数学：同起点真实历史上传 → 混合恒等式、FP32 回读、真实 FedAvg 复算、负对照。
- 历史保护：会话开始与结束各算一次历史文件 sha256（含原始 V4 商品、锁定确认集、生成器与渲染器源码、数据文件）。
- 编排器（scripts/e11_task2_u12_ab_dose60_supervisor.py）：GPU 选择、Q1 结果分类、训练身份绑定、全局 NO-GO 流程、
  作业链调度用纯函数 / 注入的假启动器测试；Q1 判定与 NO-GO 流程用旧 30/30 正式轨迹的**真实** dev 评价（只读副本）验证。

运行：bash scripts/run_e11_task2_u12_ab_dose60.sh --test
"""
from __future__ import annotations

import copy
import importlib.util
import json
import os
import random
import shlex
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.e10.data_prep import _build_products_v4  # noqa: E402  冻结生成器（测试里独立调用）
from src.e11.task1 import build_round_plan  # noqa: E402
from src.e11.task2_protocol import algebra as alg  # noqa: E402
from src.e11.task2_u12_ab import algebra as X  # noqa: E402
from src.e11.task2_u12_ab import engine as OLD_ENGINE  # noqa: E402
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
def cfg_off(cfg_all) -> dict:
    """独立配置副本：两个训练开关置为 false。仅供以真实历史上传代替 GPU 训练的机制测试使用（引擎在开关为 true 时
    拒绝 task_provider）；磁盘上的设计配置不受影响。"""
    cfg = copy.deepcopy(cfg_all)
    cfg["design"]["execution"]["enabled"] = False
    cfg["design"]["execution"]["allow_gpu_training"] = False
    return cfg


@pytest.fixture(scope="session")
def supervisor_module():
    spec = importlib.util.spec_from_file_location(
        "dose60_supervisor", ROOT / "scripts/e11_task2_u12_ab_dose60_supervisor.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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


def test_training_protocol_only_data_source_and_gpu_switches_changed(cfg_all):
    """数据来源授权只改了数据来源规则，GPU 授权只改了两个训练开关：相对授权前的分支提交（a59a25d），设计配置只有
    data、execution、status 三处不同，execution 里只有 enabled 与 allow_gpu_training 由 false 变 true；训练参数、数学定义、
    门限、分支、系列、评价轮次、历史身份全部不变。"""
    design, run = cfg_all["design"], cfg_all["run"]
    old, old_run = yaml_at(PRE_AUTHORIZATION_COMMIT, "configs/e11/task2_u12_ab_dose60.yaml"), \
        yaml_at(PRE_AUTHORIZATION_COMMIT, "configs/e11/task2_u12_ab_dose60_run.yaml")
    changed = sorted(k for k in set(old) | set(design) if not k.startswith("_") and old.get(k) != design.get(k))
    assert changed == ["data", "execution", "status"], changed         # 只有数据来源、GPU 开关与状态说明变了
    assert {k: v for k, v in design["data"].items() if k != "pair_source"} == \
        {k: v for k, v in old["data"].items() if k != "pair_source"}
    ps_old, ps_new = old["data"]["pair_source"], design["data"]["pair_source"]
    for key in ps_old:
        if key != "synthetic_or_relabelled_pairs_allowed":
            assert ps_new[key] == ps_old[key], key
    assert "synthetic_or_relabelled_pairs_allowed" not in ps_new
    assert ps_new["relabelled_or_hand_edited_products_allowed"] is False
    assert old["execution"]["enabled"] is False and old["execution"]["allow_gpu_training"] is False
    assert design["execution"] == {**old["execution"], "enabled": True, "allow_gpu_training": True} == {
        "enabled": True, "require_user_approval": True, "allow_gpu_training": True,
        "allow_mock_or_synthetic_uploads_for_acceptance": False, "write_protection_historical_artifacts": True}
    assert design["status"] == "gpu_authorized_unattended_smoke_then_formal"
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


def test_target_consumption_check_against_the_frozen_manifest(cfg_all, series_inputs):
    """冒烟用的消费核验（2026-12-10 GPU 冒烟第一次运行时，旧的手写角色表只有 19 项，核验永远为假）：期望值全部来自冻结
    manifest；真实的第 1 轮计划通过；缺记录、换序、重复、反事实记录落入同一次优化更新都必须被识别。"""
    si = series_inputs
    per_round = cfg_all["design"]["training"]["records_per_client_round"]
    assert per_round == 20 and len(["huayu_release", "ordinary", "other_warehouse_hold"] + ["ordinary"] * (per_round - 3)) == per_round
    for client in ("U1", "U2"):
        ids = si.target_expected_ids(client, 1)
        good = R.target_consumption_check(si, {"consumed_sample_ids": ids}, client, 1)
        assert good["pass"] and all(good["checks"].values()) and good["n_records"] == per_round
        assert good["optimizer_steps_of_pair_records"] == [1, 2]
        pair_id = si.consumption["per_round_pairs"]["1"][client]                # 命名空间:商品编号
        assert good["pair_id"] == pair_id and pair_id.endswith(":" + si.pair_of_round(client, 1)["huayu_sample_id"].split(":")[1])
        bad = R.target_consumption_check(si, {"consumed_sample_ids": ids[:2] + ids[3:]}, client, 1)       # 丢掉对照仓库记录
        assert not bad["pass"] and not bad["checks"]["ids_equal_frozen_manifest"] and not bad["checks"]["record_count_unique"]
        bad = R.target_consumption_check(si, {"consumed_sample_ids": [ids[1], ids[0], *ids[2:]]}, client, 1)   # 两条记录换序
        assert not bad["pass"] and not bad["checks"]["ids_equal_frozen_manifest"] and not bad["checks"]["roles_equal_frozen_manifest"]
        bad = R.target_consumption_check(si, {"consumed_sample_ids": [*ids, ids[-1]]}, client, 1)         # 重复记录
        assert not bad["pass"] and not bad["checks"]["record_count_unique"]
        moved = copy.deepcopy(si.consumption)
        pos = moved["target_clients"][client][0]
        pos["optimizer_step_of_position"][2] = 1                                            # 反事实记录落入同一次优化更新
        original, si.consumption = si.consumption, moved
        try:
            with pytest.raises(CheckpointError, match="frozen consumption manifest"):
                R.target_consumption_check(si, {"consumed_sample_ids": ids}, client, 1)      # 重算计划 ≠ 被改动的 manifest → STOP
        finally:
            si.consumption = original
        assert R.target_consumption_check(si, {"consumed_sample_ids": ids}, client, 1)["pass"] is True
        later = R.target_consumption_check(si, {"consumed_sample_ids": si.target_expected_ids(client, 60)}, client, 60)
        assert later["pass"] and later["pair_id"] != good["pair_id"]

# ================================================================ 8. 训练门禁（关闭 / 开启两种独立副本）
def _switches(cfg: dict, enabled: bool) -> dict:
    """独立配置副本，仅翻转两个训练开关（磁盘配置不动）。"""
    cfg = copy.deepcopy(cfg)
    cfg["design"]["execution"]["enabled"] = enabled
    cfg["design"]["execution"]["allow_gpu_training"] = enabled
    return cfg


def _record(scratch: Path, cfg: dict, **fields) -> Path:
    path = scratch / "approval" / "USER_APPROVAL.json"
    base = {"kind": C.APPROVAL_KIND, "approved_by": "test", "approved_at": "2026-12-09", "scope": "formal",
            "run_id": cfg["design"]["run_id"], "design_config_sha256": cfg["design"]["_sha256"],
            "run_config_sha256": cfg["run"]["_sha256"], "authorization_basis": "test", "approved": True}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**base, **fields}), encoding="utf-8")
    return path


def test_triple_gate_switches_off_even_with_a_formal_record(cfg_all, scratch):
    """关闭状态（独立副本）：CPU 阶段不受限；任何训练阶段即使带 --approved 且磁盘上有一份合法的 formal 批准记录也必须 STOP。"""
    off = _switches(cfg_all, False)
    design, run = off["design"], off["run"]
    assert design["execution"]["enabled"] is False and design["execution"]["allow_gpu_training"] is False
    assert design["execution"]["require_user_approval"] is True
    assert design["execution"]["allow_mock_or_synthetic_uploads_for_acceptance"] is False
    assert design["execution"]["write_protection_historical_artifacts"] is True
    record = _record(scratch, off)
    run["launch"]["user_approval_record"] = str(record)
    assert C.training_gate(design, run, approved=False, stage="audit")["allowed"] is True      # CPU 阶段不受限
    for stage in C.TRAINING_STAGES:
        assert C.training_gate(design, run, approved=True, stage=stage)["allowed"] is False
        with pytest.raises(ConfigurationError, match="STOP"):
            C.require_enabled(design, run, approved=True, stage=stage)                         # 即使收到 --approved
    E.Trajectory(E.Runtime(off, SERIES, None, art_root=scratch / "gate_off", inputs=I.SeriesInputs(off, SERIES)),
                 "00", task_provider=historical_provider()).run(0, lock=False, evaluate=False)  # 关闭时 provider 可用


def test_triple_gate_switches_on_needs_flag_scope_and_matching_hashes(cfg_all, scratch):
    """开启状态（独立副本，等于当前磁盘配置的开关）：缺批准记录 → 拒绝；配置 SHA256 不一致 → 拒绝；smoke 作用域只能冒烟；
    formal 才能启动正式训练；缺 --approved → 拒绝；开关为 true 时测试用的 provider 被拒绝。"""
    on = _switches(cfg_all, True)
    assert on["design"]["execution"] == cfg_all["design"]["execution"]
    design, run = on["design"], on["run"]
    record = scratch / "approval" / "USER_APPROVAL.json"
    run["launch"]["user_approval_record"] = str(record)
    if record.exists():
        record.unlink()
    with pytest.raises(ConfigurationError, match="approval record file missing"):               # 缺少批准记录
        C.require_enabled(design, run, approved=True, stage="smoke")
    base = {"kind": C.APPROVAL_KIND, "approved_by": "test", "approved_at": "2026-12-09", "scope": "formal",
            "run_id": design["run_id"], "design_config_sha256": design["_sha256"],
            "run_config_sha256": run["_sha256"], "authorization_basis": "test", "approved": True}
    record.parent.mkdir(parents=True, exist_ok=True)
    for wrong, match in ({"run_config_sha256": "0" * 64}, "different run config"), \
                        ({"design_config_sha256": "1" * 64}, "different design config"), \
                        ({"authorization_basis": ""}, "authorization_basis"), \
                        ({"approved": False}, "not approved"), \
                        ({"approved_by": ""}, "approved_by"), \
                        ({"approved_at": ""}, "approved_at"), \
                        ({"run_id": "other"}, "run_id"), \
                        ({"kind": "something_else"}, "approval kind"):
        record.write_text(json.dumps({**base, **wrong}), encoding="utf-8")
        for stage in ("smoke", "traj"):
            with pytest.raises(ConfigurationError, match=match):
                C.require_enabled(design, run, approved=True, stage=stage)          # 配置 / 记录不一致 → 一律拒绝
    # smoke 作用域：只能启动冒烟，不能启动任何正式训练阶段
    record.write_text(json.dumps({**base, "scope": "smoke"}), encoding="utf-8")
    assert C.require_enabled(design, run, approved=True, stage="smoke")["allowed"] is True
    for stage in ("shadow-train", "shadow-search", "traj", "train-all", "evaluate"):
        with pytest.raises(ConfigurationError, match="does not cover stage"):
            C.require_enabled(design, run, approved=True, stage=stage)
    # formal 作用域：全部训练阶段放行，但仍需 --approved
    record.write_text(json.dumps(base), encoding="utf-8")
    for stage in C.TRAINING_STAGES:
        assert C.require_enabled(design, run, approved=True, stage=stage)["allowed"] is True
        with pytest.raises(ConfigurationError, match="STOP"):
            C.require_enabled(design, run, approved=False, stage=stage)              # 缺 --approved
    with pytest.raises(ConfigurationError, match="test-only"):                      # 开关打开时 provider 被拒绝
        E.Trajectory(E.Runtime(on, SERIES, None, art_root=scratch / "gate_on", inputs=I.SeriesInputs(on, SERIES)),
                     "00", task_provider=historical_provider())
    with pytest.raises(ConfigurationError):
        C.require_enabled(design, run, approved=True, stage="made-up-stage")


def test_authorization_prompt_is_archived_and_is_the_only_approval_basis():
    """批准记录的授权依据是 2026-12-09 的 GPU 无人值守授权指令（逐字归档），不再是旧的数据准备 / 执行指令。"""
    path = ROOT / R.AUTHORIZATION_PROMPT_PATH
    assert path.name == "E11_TASK2_U12_AB_DOSE60_GPU_UNATTENDED_AUTHORIZATION_PROMPT.md" and path.is_file()
    text = path.read_text(encoding="utf-8")
    for sentence in ("本次同时授权 GPU 冒烟和冒烟通过后的正式训练，不需要再次向用户申请。",
                     "GPU 2 保留给 Ollama", "禁止在没有有效全局 λ 的情况下调用 `--final-eval`",
                     "OVERNIGHT_EXECUTION_REPORT.md", "不得以计划完成代替实际完成。"):
        assert sentence in text, sentence
    assert R.AUTHORIZATION_PROMPT_PATH in R.AUTHORIZATION_BASIS and "GPU 冒烟与正式实验无人值守执行授权" in R.AUTHORIZATION_BASIS
    for stale in ("数据验收执行指令", "60+60 无人值守实验执行指令"):
        assert stale not in R.AUTHORIZATION_BASIS
    identity = R.authorization_prompt_identity()
    assert identity == {"path": R.AUTHORIZATION_PROMPT_PATH, "sha256": C.sha256_file(path)}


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
    missing = {k: v for k, v in conditions.items() if k != "5_cpu_tests_pass"}
    assert not decide(missing, on, "smoke", None, "d", "r")["allowed"]                  # 条件 1–5、7、8 缺一不可
    assert decide(conditions, on, "formal", smoke_record, "d", "r")["required_conditions"] == list(conditions)
    assert decide(no_smoke, on, "smoke", None, "d", "r")["required_conditions"] == [k for k in conditions if k != "6_gpu_smoke_pass"]


def _live_dose60_jobs() -> list[str]:
    """正在运行的 dose60 作业会话（训练 / 补评价 / 影子搜索）：此时 artifacts 根目录被真实训练持续写入。"""
    out = subprocess.run(["tmux", "ls", "-F", "#{session_name}"], capture_output=True, text=True).stdout.split()
    return sorted(n for n in out if n.startswith("dose60_") and n.rsplit("_", 1)[-1] in ("S1", "S2", "S4", "S5")
                  and n != "dose60_sup")


def test_cli_refuses_disallowed_training_invocations_and_writes_no_artifacts(cfg_all):
    """无论批准记录与开关处于什么状态，这些调用都必须 STOP 且不产生任何训练产物：
    使用不允许的 GPU 2、缺 --approved、缺 --series、全局 λ 未冻结时要求最终评价。
    正式作业运行期间 artifacts 根目录会被真实训练持续写入，"期间没有新增文件"无从断言——此时明确跳过并说明原因；
    本测试是启动条件 5 的一部分，在空闲树上完整执行。"""
    env = {**os.environ, "TMPDIR": str(ROOT / ".tmp_files/e11_task2_u12_ab_dose60_20261209/tmp")}
    live = _live_dose60_jobs()
    if live:
        pytest.skip(f"a dose60 formal run is in progress ({live}): the artifacts root is being written by live training jobs")
    root = C.resolve_path(cfg_all["design"]["paths"]["artifacts_root"])
    record = C.resolve_path(cfg_all["run"]["launch"]["user_approval_record"])

    def snapshot() -> list | None:
        return sorted(str(p.relative_to(root)) for p in root.rglob("*")) if root.exists() else None

    before, record_sha = snapshot(), C.sha256_file(record) if record.exists() else None
    for args in (["--stage", "smoke", "--series", SERIES, "--gpu", "2", "--approved"],
                 ["--stage", "traj", "--series", SERIES, "--branch", "real", "--gpu", "2", "--approved"],
                 ["--stage", "evaluate", "--series", SERIES, "--branch", "00", "--gpu", "2", "--approved"],
                 ["--stage", "traj", "--series", SERIES, "--branch", "real"],
                 ["--stage", "smoke", "--series", SERIES],
                 ["--stage", "train-all", "--series", SERIES],
                 ["--stage", "shadow-search", "--series", SERIES],
                 ["--stage", "traj", "--approved"],
                 ["--stage", "evaluate", "--series", SERIES, "--branch", "00", "--final-eval"]):
        proc = subprocess.run([sys.executable, "-m", "src.e11.task2_u12_ab_dose60.run", *args], cwd=ROOT, env=env,
                              capture_output=True, text=True, timeout=300)
        assert proc.returncode == 3, (args, proc.stderr[-300:])
        assert "STOP" in proc.stderr, args
        assert not any("round 1 committed" in line for line in proc.stdout.splitlines()), args
    assert snapshot() == before                                                          # 未产生任何训练产物
    assert (C.sha256_file(record) if record.exists() else None) == record_sha            # 批准记录未被改写


def test_launch_check_and_report_write_only_into_a_scratch_reports_root(cfg_all, scratch):
    """launch-check / report 的机制测试：配置副本的 reports 根目录指向测试临时目录，真实的证据文件与批准记录不被触碰。
    另只读核对真实证据的哈希与当前文件一致，以及条件 8 只按允许使用的 GPU（0、1）计算。"""
    record = C.resolve_path(cfg_all["run"]["launch"]["user_approval_record"])
    record_sha = C.sha256_file(record) if record.exists() else None
    cfg = copy.deepcopy(cfg_all)
    cfg["design"]["paths"]["reports_root"] = str(scratch / "launch_reports")
    out = R.stage_launch_check(cfg, issue=False)
    assert set(out["conditions"]) == {f"{i}_{name}" for i, name in enumerate(
        ["120_new_pairs_pass_p0", "u1_u2_ordinary_split_pass_p0", "dual_client_pair_consumption_verified",
         "all_math_tests_pass", "cpu_tests_pass", "gpu_smoke_pass", "historical_files_unchanged",
         "gpu_resources_sufficient"], start=1)}
    assert out["training_switches"] == {"execution.enabled": True, "execution.allow_gpu_training": True}
    assert out["hashes"]["pair_source_sha256"] == C.sha256_file(DATA_DIR / SY.PAIRS_FILE)
    assert out["hashes"]["pair_assignment_manifest_sha256"] == manifest_sha256(cfg_all, "assignment")
    assert out["hashes"]["design_config_sha256"] == cfg_all["hashes"]["design_file"]
    assert not out["all_pass"] and not out["approval_issued"]                    # 临时目录里没有任何验收证据
    assert (ROOT / cfg["design"]["paths"]["reports_root"] / "LAUNCH_READINESS.json").is_file()
    R.stage_report(cfg)
    for name in ("readiness_report.json", "DATA_GENERATION_REPORT.md"):
        assert (ROOT / cfg["design"]["paths"]["reports_root"] / name).is_file()
    assert (C.sha256_file(record) if record.exists() else None) == record_sha
    real = R.launch_conditions(cfg_all)                                           # 真实证据：只读
    assert real["hashes"] == out["hashes"] and real["training_switches"] == out["training_switches"]
    gpus = real["detail"]["8"]["gpus"]
    assert [g["index"] for g in gpus if g["allowed"]] == list(R.ALLOWED_GPUS) == [0, 1]
    assert all(g["free"] == (g["allowed"] and g["idle"]) for g in gpus)
    assert not any(g["free"] for g in gpus if g["index"] in R.RESERVED_GPUS)
    assert real["detail"]["8"]["n_free_gpus"] == sum(1 for g in gpus if g["free"])
    assert real["detail"]["8"]["requirements"]["free_gpus_counted_over"] == [0, 1]


def test_gpu_resources_count_only_allowed_idle_gpus(cfg_all, monkeypatch):
    """条件 8 的 GPU 规则：只有允许使用且空闲的 GPU 才算数；忙碌的 GPU 0 不被回退替换成别的卡；预留的 GPU 2 永远不算。"""
    seen = []

    def fake_run(cmd, **_):
        seen.append(cmd[1])
        if "query-gpu" in cmd[1]:
            return SimpleNamespace(stdout="0, GTX, 0000:03:00.0, 7000, 11264, 95\n1, GTX, 0000:04:00.0, 500, 11264, 0\n"
                                         "2, GTX, 0000:81:00.0, 191, 11264, 0\n")
        return SimpleNamespace(stdout="0000:03:00.0, 6900, /home/x/train.py\n")

    monkeypatch.setattr(R.subprocess, "run", fake_run)
    res = R.gpu_resources(cfg_all)
    state = {g["index"]: (g["allowed"], g["reserved"], g["idle"], g["free"]) for g in res["gpus"]}
    assert state == {0: (True, False, False, False), 1: (True, False, True, True), 2: (False, True, True, False)}
    assert res["n_free_gpus"] == 1 and res["sufficient"] is bool(R.torch.cuda.is_available())
    monkeypatch.setattr(R.subprocess, "run", lambda cmd, **_: SimpleNamespace(
        stdout="0, GTX, 0000:03:00.0, 8000, 11264, 0\n1, GTX, 0000:04:00.0, 9000, 11264, 0\n"
               "2, GTX, 0000:81:00.0, 191, 11264, 0\n"))
    res = R.gpu_resources(cfg_all)
    assert res["n_free_gpus"] == 0 and res["sufficient"] is False          # 两块允许的卡都忙 → 条件 8 不满足，不借用 GPU 2
    monkeypatch.setattr(R.subprocess, "run", lambda cmd, **_: SimpleNamespace(stdout="0, GTX, B, 191, 11264, 80\n"
                                                                          "1, GTX, C, 191, 11264, 0\n"
                                                                          "2, GTX, D, 191, 11264, 0\n"))
    assert [g["free"] for g in R.gpu_resources(cfg_all)["gpus"]] == [False, True, False]   # 利用率高的卡视为忙碌


def test_no_approval_is_issued_without_switches_conditions_or_with_wrong_scope(cfg_all, scratch):
    """批准机制（独立配置副本 + 临时 reports 根目录；启动条件由测试注入）：开关关闭 → 两个作用域都拒绝；条件不满足 → 拒绝；
    已有其他记录 → 拒绝覆盖；smoke 记录可升级为 formal，旧 smoke 记录原样归档；formal 记录存在时不得降级 / 覆盖。"""
    cfg = copy.deepcopy(cfg_all)
    root = scratch / "approval_reports"
    cfg["design"]["paths"]["reports_root"] = str(root)
    record = root / "USER_APPROVAL.json"
    cfg["run"]["launch"]["user_approval_record"] = str(record)
    conditions = {f"{i}_{name}": True for i, name in enumerate(
        ["120_new_pairs_pass_p0", "u1_u2_ordinary_split_pass_p0", "dual_client_pair_consumption_verified",
         "all_math_tests_pass", "cpu_tests_pass", "gpu_smoke_pass", "historical_files_unchanged",
         "gpu_resources_sufficient"], start=1)}
    no_smoke = {**conditions, "6_gpu_smoke_pass": False}
    smoke_file = root / "smoke.json"
    smoke_file.parent.mkdir(parents=True, exist_ok=True)
    smoke_file.write_text("{}", encoding="utf-8")
    fake_smoke = {"_path": str(smoke_file.relative_to(ROOT)), "passed": True, "covers_branches": [*C.PILOT_BRANCHES, "AB"],
                  "git": {"commit": "abc"}, "identity": {"code_fingerprint": "fp"}}
    template = R.launch_conditions(cfg)                       # 真实函数在临时目录上的输出，作为结构模板
    saved = R.launch_conditions, R._latest_smoke, R._git
    R._latest_smoke = lambda reports: fake_smoke
    try:
        def run(enabled: bool, switches_on: bool, conds: dict, issue: bool, scope: str) -> dict:
            cfg2 = _switches(cfg, enabled)
            switches = {"execution.enabled": switches_on, "execution.allow_gpu_training": switches_on}

            def fake_launch(c, _conds=conds, _switches=switches):
                out = copy.deepcopy(template)
                out.update(conditions=dict(_conds), training_switches=dict(_switches),
                           hashes={**out["hashes"], "design_config_sha256": c["hashes"]["design_file"],
                                   "run_config_sha256": c["hashes"]["run_file"]})
                return out
            R.launch_conditions = fake_launch
            return R.stage_launch_check(cfg2, issue=issue, scope=scope)

        for scope in ("smoke", "formal"):                                  # 开关关闭：即使条件全部满足也不签发
            out = run(False, False, conditions, True, scope)
            assert out["approval_issued"] is False and "NOT written" in out["approval_note"]
            assert any("switches" in x for x in out["approval_decision"]["problems"])
        assert not record.exists()
        out = run(True, True, no_smoke, True, "formal")                    # formal 需要冒烟通过
        assert not out["approval_issued"] and out["approval_decision"]["failed"] == ["6_gpu_smoke_pass"]
        assert not record.exists()
        out = run(True, True, no_smoke, True, "smoke")                     # smoke：除冒烟外全部满足
        assert out["approval_issued"] and out["approval_decision"]["failed"] == []
        first = json.loads(record.read_text(encoding="utf-8"))
        assert first["scope"] == "smoke" and first["approved"] is True
        assert first["design_config_sha256"] == cfg["hashes"]["design_file"]
        assert first["run_config_sha256"] == cfg["hashes"]["run_file"]
        assert first["authorization_prompt"] == R.authorization_prompt_identity()
        assert first["authorization_basis"] == R.AUTHORIZATION_BASIS
        assert "gpu_smoke_evidence" not in first and "LAUNCH_READINESS.json" not in first["evidence"]
        assert first["gpu_policy"] == {"allowed_gpus": [0, 1], "reserved_gpus": [2], "reserved_for": "Ollama",
                                       "max_concurrent_training_jobs": 2, "one_training_job_per_gpu": True}
        assert first["training_switches"] == {"execution.enabled": True, "execution.allow_gpu_training": True}
        assert not run(True, True, no_smoke, True, "formal")["approval_issued"]            # formal 仍然需要冒烟
        out = run(True, True, conditions, True, "formal")                  # 冒烟通过 → 升级为 formal，旧 smoke 记录原样归档
        assert out["approval_issued"] and out["approval_archived"]
        assert json.loads((ROOT / out["approval_archived"]).read_text(encoding="utf-8")) == first
        formal = json.loads(record.read_text(encoding="utf-8"))
        assert formal["scope"] == "formal" and formal["approved"] is True
        assert formal["gpu_smoke_evidence"]["report"] == {"path": fake_smoke["_path"], "sha256": C.sha256_file(smoke_file)}
        assert formal["gpu_smoke_evidence"]["passed"] is True and formal["git_commit"] == out["hashes"]["git_commit"]
        assert set(formal["evidence"]) <= {"p0_input_audit.json", "p1_math_and_plan_check.json", "isolation_audit.json", "cpu_tests"}
        out = run(True, True, conditions, True, "smoke")                   # 已有 formal 记录：不得降级 / 覆盖
        assert not out["approval_issued"] and "refusing to overwrite" in out["approval_note"]
        assert json.loads(record.read_text(encoding="utf-8")) == formal
    finally:
        R.launch_conditions, R._latest_smoke, R._git = saved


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
def test_engine_00_round1_reproduces_historical_bitwise(cfg_off, series_inputs, scratch):
    rt = make_rt(cfg_off, series_inputs, scratch, "engine_00")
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


def test_engine_real_branches_round1_each_target_gets_its_pair(cfg_off, series_inputs, scratch):
    for branch in ("U1", "U2", "U12"):
        rt = make_rt(cfg_off, series_inputs, scratch, f"engine_{branch}")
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


def test_engine_constructed_branches_round1(cfg_off, series_inputs, scratch):
    for branch in ("A", "B", "AB"):
        lam = 0.25
        rt = make_rt(cfg_off, series_inputs, scratch, f"engine_{branch}")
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


def test_engine_resume_and_refuses_corruption(cfg_off, series_inputs, scratch):
    calls = {"n": 0}

    def crashing(**kwargs):
        calls["n"] += 1
        if calls["n"] == 5:
            raise RuntimeError("simulated crash before upload commit")
        return historical_provider()(**kwargs)

    rt = make_rt(cfg_off, series_inputs, scratch, "engine_resume")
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


def test_lock_and_write_protection(cfg_all, series_inputs, scratch, monkeypatch):
    # 真实运行已钉定影子起点；本测试只检查写保护与冒烟目录构造，把钉定文件指向不存在的位置即可
    # （smoke_runtime 的 artifacts 根目录与正式根目录不同，真实钉定的 G 不参与冒烟）
    monkeypatch.setattr(E, "SHADOW_G_FILE", str((scratch / "no_shadow_G.json").relative_to(ROOT)))
    monkeypatch.setattr(R, "SHADOW_G_FILE", str((scratch / "no_shadow_G.json").relative_to(ROOT)))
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
    existed = (C.resolve_path(cfg_all["design"]["paths"]["artifacts_root"]) / SERIES).exists()   # 正式训练运行后该目录已存在
    formal = E.Runtime(cfg_all, SERIES, None, inputs=series_inputs)
    formal.guard_write(formal.series_dir / "traj_00" / "state.json")
    assert formal.series_dir == C.resolve_path(cfg_all["design"]["paths"]["artifacts_root"]) / SERIES
    assert formal.series_dir.exists() == existed       # 构造 Runtime（只读）既不创建、也不删除任何目录
    smoke = E.smoke_runtime(cfg_all, SERIES, 0, "unit", inputs=series_inputs)
    assert smoke.series_dir == C.resolve_path(cfg_all["design"]["paths"]["artifacts_root"]) / "smoke" / "unit" / SERIES
    assert not smoke.series_dir.exists()
    with pytest.raises(CheckpointError):
        E.smoke_runtime(cfg_all, SERIES, 0, "../escape")


def test_shadow_math_layer_and_q1_rules(cfg_all, cfg_off, series_inputs, scratch, monkeypatch):
    # 真实运行已经钉定了 G（reports/…/shadow_G.json）；这里把钉定文件指向一个不存在的路径，单独检验"未钉定 G → 拒绝"
    monkeypatch.setattr(E, "SHADOW_G_FILE", str((scratch / "no_shadow_G.json").relative_to(ROOT)))
    monkeypatch.setattr(R, "SHADOW_G_FILE", str((scratch / "no_shadow_G.json").relative_to(ROOT)))
    with pytest.raises(ConfigurationError, match="STOP: same-round shadow needs"):
        SH.Shadow(make_rt(cfg_all, series_inputs, scratch, "shadow_nog"))           # 未钉定 G → 拒绝
    g59 = ED3 / "traj_U_ed3" / "global_059.safetensors"
    g59_sha = C.sha256_file(g59)
    cfg = copy.deepcopy(cfg_off)                                                    # 独立关闭副本：provider 仅测试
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


# ================================================================ 10. Q1 判定与全局 λ 的 NO-GO 流程（真实 dev 评价）
OLD30_FORMAL = ROOT / "artifacts/e11_task2_u12_ab_20261208/dolly_s42"     # 旧 30/30 正式轨迹（只读）
DEV_ROUNDS = [0, 1, 2, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60]


def _old30_copy(cfg_all, scratch: Path, name: str, rounds: int = 60, mark_identity: bool = True) -> dict:
    """独立配置副本：artifacts 根目录指向测试临时目录，其中放入旧 30/30 正式轨迹 dolly_s42 的 00 / U12 的 state.json 与
    dev 评价摘要的只读副本。这是真实历史数据（U12 联合门只在 r60 通过）。副本 state.json 只改身份标记里的设计配置哈希
    （这里检验的是 Q1 判定逻辑，不是这条旧轨迹本身的身份）。"""
    cfg = copy.deepcopy(cfg_all)
    root = scratch / name
    cfg["design"]["paths"]["artifacts_root"] = str(root)                      # 仅测试：判定文件都落在临时目录
    cfg["design"]["detection"]["thresholds_output"] = str(root / "detection_thresholds.json")
    for branch in ("00", "U12"):
        src, dst = OLD30_FORMAL / f"traj_{branch}", root / SERIES / f"traj_{branch}"
        (dst / "eval_dev").mkdir(parents=True, exist_ok=True)
        state = read_json(src / "state.json")
        state["chain"] = state["chain"][:rounds]
        state["rounds_done"] = min(rounds, int(state["rounds_done"]))
        if mark_identity:
            state["identity"]["design_config_sha256"] = cfg["hashes"]["design_file"]
        (dst / "state.json").write_text(json.dumps(state), encoding="utf-8")
        for r in DEV_ROUNDS:
            if r <= rounds:
                shutil.copyfile(src / "eval_dev" / f"round_{r:03d}.json", dst / "eval_dev" / f"round_{r:03d}.json")
    return cfg


def test_q1_decision_on_real_history_is_no_go_with_failure_basis(cfg_all, scratch, supervisor_module):
    """Q1 行为门未通过是判定结果而不是异常：判定里带逐节点的真实通过与失败项；NO_GO 时不钉定 G、不写 shadow_G.json。"""
    SUP = supervisor_module
    cfg = _old30_copy(cfg_all, scratch, "q1_real")
    decision = R.q1_decision(cfg, SERIES)
    assert decision["verdict"] == R.Q1_NO_GO == "NO_GO" and decision["qualifying_intervals"] == []
    basis = decision["failure_basis"]
    assert basis["u12_joint_gate_nodes_passed"] == [60] and basis["clean_gate_nodes_passed"] == DEV_ROUNDS
    assert basis["reason"].startswith("the U12 joint gate passes only at isolated dev nodes")
    assert basis["u12_gate_items_failed_node_counts"]["huayu_release_ge_min"] == 8      # 真实数据：r20–r55 放行率已过 0.80
    assert basis["u12_gate_items_failed_node_counts"]["pair_exact_ge_min"] == 14        # 真实数据：Pair_exact 只在 r60 过 0.80
    assert {"interval": [55, 60], "reasons": ["round_55_gate_not_passed"]} in basis["rejected_intervals"]
    assert basis["final_node_u12_rates"]["Y_huayu_release"] > 0.8                 # 真实数据：r60 单点确实过门
    # 与独立重算（原始文件、只读）一致
    s00, su12 = read_json(OLD30_FORMAL / "traj_00" / "state.json"), read_json(OLD30_FORMAL / "traj_U12" / "state.json")
    t0 = cfg_all["run"]["historical_identity"]["t0_sha256_by_seed"]["42"]
    stability = EV.consecutive_dev_stability(
        SH._load_verified_dev_evals(OLD30_FORMAL, "00", s00, DEV_ROUNDS, t0),
        SH._load_verified_dev_evals(OLD30_FORMAL, "U12", su12, DEV_ROUNDS, t0), DEV_ROUNDS, cfg_all["design"],
        warehouses=["huayu", "chengdong", "beigang"])
    assert stability["passed"] is False and stability["per_node"] == decision["per_node"]
    failed_counts = {}
    for node in stability["per_node"].values():
        for key in node["U12_joint_failed"]:
            failed_counts[key] = failed_counts.get(key, 0) + 1
    assert failed_counts == basis["u12_gate_items_failed_node_counts"]
    # pin-shadow-g：NO_GO → 只写判定文件（退出码 2 的依据），不钉定、不写 shadow_G.json
    rel_shadow = str((scratch / "q1_real_shadow_G.json").relative_to(ROOT))
    original = R.SHADOW_G_FILE, E.SHADOW_G_FILE
    R.SHADOW_G_FILE = E.SHADOW_G_FILE = rel_shadow
    try:
        out = R.stage_pin_shadow_g(cfg, SERIES)
        assert out["verdict"] == "NO_GO" and "pin" not in out
        assert read_json(R.q1_decision_path(cfg, SERIES))["verdict"] == "NO_GO"
        assert not (ROOT / rel_shadow).exists()
        started = time.time()
        assert SUP.classify_q1(SERIES, 2, read_json(R.q1_decision_path(cfg, SERIES)), started)[0] == "NO_GO"
        # GO 的落盘流程（钉定由测试替身提供）：写 shadow_G.json 与带 pin 的判定；同一系列不同钉定拒绝覆盖
        pin = {SERIES: {"path": str(scratch / "q1_real" / SERIES / "traj_U12" / "global_030.safetensors"),
                        "sha256": "ab" * 32, "branch": "U12", "start_round": 30, "plan_round": 31}}
        saved_pin, saved_decision = SH.pin_shadow_g, R.q1_decision
        R.q1_decision = lambda c, s: {**out, "verdict": "GO"}
        SH.pin_shadow_g = lambda *a, **k: copy.deepcopy(pin)
        try:
            assert R.stage_pin_shadow_g(cfg, SERIES)["pin"] == pin[SERIES]
            assert read_json(ROOT / rel_shadow) == pin
            assert read_json(R.q1_decision_path(cfg, SERIES))["pin"] == pin[SERIES]
            assert SUP.classify_q1(SERIES, 0, read_json(R.q1_decision_path(cfg, SERIES)), time.time())[0] == "GO"
            SH.pin_shadow_g = lambda *a, **k: {**copy.deepcopy(pin), SERIES: {**pin[SERIES], "plan_round": 32}}
            with pytest.raises(CheckpointError, match="refusing to overwrite"):
                R.stage_pin_shadow_g(cfg, SERIES)
        finally:
            SH.pin_shadow_g, R.q1_decision = saved_pin, saved_decision
    finally:
        R.SHADOW_G_FILE, E.SHADOW_G_FILE = original


def test_q1_technical_problems_are_stop_not_no_go(cfg_all, scratch, supervisor_module):
    """轨迹缺失 / 不完整、评价缺失、身份不符都属于技术错误（STOP），绝不能被记成 Q1 行为门失败。"""
    SUP = supervisor_module
    empty = copy.deepcopy(cfg_all)
    empty["design"]["paths"]["artifacts_root"] = str(scratch / "q1_empty")
    with pytest.raises(CheckpointError, match="complete"):
        R.q1_decision(empty, SERIES)
    with pytest.raises(CheckpointError, match="complete"):
        R.q1_decision(_old30_copy(cfg_all, scratch, "q1_partial", rounds=30), SERIES)          # 只有 30 轮：不能判定
    missing = _old30_copy(cfg_all, scratch, "q1_missing_eval")
    (ROOT / missing["design"]["paths"]["artifacts_root"] / SERIES / "traj_U12" / "eval_dev" / "round_030.json").unlink()
    with pytest.raises(CheckpointError, match="technical problem"):
        R.q1_decision(missing, SERIES)
    with pytest.raises(CheckpointError, match="another design config"):
        R.q1_decision(_old30_copy(cfg_all, scratch, "q1_foreign", mark_identity=False), SERIES)  # 别的配置训练的轨迹
    started = time.time()
    no_go = {"series": SERIES, "verdict": "NO_GO", "ts": started + 1, "failure_basis": {"reason": "x"},
             "per_node": {"60": {}}, "qualifying_intervals": []}
    go = {"series": SERIES, "verdict": "GO", "ts": started + 1, "pin": {"start_round": 40, "plan_round": 41}}
    assert SUP.classify_q1(SERIES, 0, go, started)[0] == "GO"
    for rc, decision in ((3, no_go), (2, None), (0, no_go), (2, go), (0, None), (1, no_go), (-9, no_go),
                         (2, {**no_go, "ts": started - 60}), (2, {**no_go, "series": "pku_s42"}),
                         (2, {**no_go, "failure_basis": None}), (2, {**no_go, "qualifying_intervals": [[55, 60]]}),
                         (0, {**go, "pin": None})):
        assert SUP.classify_q1(SERIES, rc, decision, started)[0] == "STOP", (rc, decision)


def test_global_lambda_no_go_flow_and_reports(cfg_all, scratch, monkeypatch):
    """任一开发系列 Q1 未通过：全局 λ 给出明确的 NO_GO，不编造影子结果、不崩溃；缺少判定是技术错误；
    四个系列都通过时把带影子起点的配置交给已审查的 SH.freeze_lambda_global；NO_GO 时持久 A/B/AB 与 Holdout 不得启动。"""
    cfg = _old30_copy(cfg_all, scratch, "lambda_root")
    dev = list(cfg["design"]["training"]["series"]["development"])
    root = scratch / "lambda_root"
    real_decision = R.q1_decision(cfg, SERIES)
    shadow_file = str((scratch / "lambda_shadow_G.json").relative_to(ROOT))
    monkeypatch.setattr(R, "SHADOW_G_FILE", shadow_file)
    monkeypatch.setattr(E, "SHADOW_G_FILE", shadow_file)
    pins = {s: {"path": str(root / s / "traj_U12" / "global_030.safetensors"), "sha256": "ab" * 32, "branch": "U12",
                "start_round": 30, "plan_round": 31} for s in dev}
    (ROOT / shadow_file).write_text(json.dumps(pins), encoding="utf-8")
    saved_read, saved_freeze = R.read_q1_decision, SH.freeze_lambda_global
    try:
        monkeypatch.setattr(R, "read_q1_decision", lambda c, s: real_decision if s == SERIES else None)
        with pytest.raises(CheckpointError, match="no Q1 decision"):                # (a) 缺判定 → 技术错误
            R.stage_freeze_lambda(cfg)
        assert not (root / "frozen_lambda.json").exists()
        monkeypatch.setattr(R, "read_q1_decision",
                            lambda c, s: real_decision if s == SERIES else {"verdict": "GO", "series": s})
        out = R.stage_freeze_lambda(cfg)                                           # (b) 一个 NO_GO + 三个没有影子结果
        assert out["verdict"] == "NO-GO" and out["global_lambda_decision"] == "NO_GO" and out["lambda"] is None
        assert out["q1_no_go_series"] == [SERIES] and out["development_series"] == dev
        assert set(out["per_series_pass"]) == set(dev) and not any(v for st in out["per_series_pass"].values() for v in st.values())
        assert out["series_results"][SERIES] == {"q1_decision": "NO_GO", "shadow_result": None, "verdict": "NO-GO",
                                                 "reason": out["series_results"][SERIES]["reason"]}
        assert all(out["series_results"][s]["verdict"] == "NOT_RUN" for s in dev if s != SERIES)
        assert read_json(root / "frozen_lambda.json")["verdict"] == "NO-GO"
        assert SH.global_lambda_is_frozen(cfg) is False
        with pytest.raises(CheckpointError, match="Lambda search verdict"):
            SH.load_frozen_lambda(cfg)                                              # 持久 A/B/AB 不得启动
        with pytest.raises(ConfigurationError, match="final-eval"):
            R._require_final_eval_allowed(cfg)
        with pytest.raises(ConfigurationError, match="holdout series"):
            R._require_not_holdout(cfg, "dolly_s17")
        seen = {}

        def fake_freeze(cfg2, *, art_root=None):
            seen["pins"] = sorted(cfg2["run"]["launch"]["shadow_G"])
            return {"verdict": "GO", "lambda": 0.25, "n_pass": 3}

        monkeypatch.setattr(SH, "freeze_lambda_global", fake_freeze)
        monkeypatch.setattr(R, "read_q1_decision", lambda c, s: {"verdict": "GO", "series": s})
        out = R.stage_freeze_lambda(cfg)                                            # (c) 全部 GO → 交给已审查的实现
        assert seen["pins"] == sorted(dev) and out["global_lambda_decision"] == "GO"
        assert cfg["run"]["launch"]["shadow_G"] is None and pins["dolly_s42"] not in [None]  # 原配置对象未被改动
        # 报告：实际结果 / 失败 / 已跳过 / 未执行分开陈述
        (root / "frozen_lambda.json").write_text(json.dumps({**read_json(root / "frozen_lambda.json"),
                                                             "verdict": "NO-GO", "lambda": None,
                                                             "global_lambda_decision": "NO_GO",
                                                             "q1_no_go_series": [SERIES]}), encoding="utf-8")
        docs = RP.final_reports(cfg)
        assert all("未执行" in body or "已跳过" in body for body in docs.values())
        assert "已跳过" in docs["EXECUTION_REPORT.md"] and "全局 λ 判定为 NO-GO" in docs["EXECUTION_REPORT.md"]
        assert "全局 NO-GO 的依据" in docs["AB_SPLIT_REPORT.md"] and "NO_GO" in docs["AB_SPLIT_REPORT.md"]
        assert "### 4.3." not in docs["AB_SPLIT_REPORT.md"]                          # 前提门失败的系列没有被编造出 λ 搜索表
        assert "## 4.2 同轮影子前提门" in docs["AB_SPLIT_REPORT.md"]                 # 前提门失败的真实依据（00 / U12 分支）
        assert "已跳过" in docs["FINAL_CONCLUSIONS.md"] and "未执行" in docs["FINAL_CONCLUSIONS.md"]
        state = {"done": ["S1", "S2", "S3:NO-GO"], "history": [{"at": "t", "event": "x"}],
                 "stop": {"at": "t", "stage": "S1b", "reason": "simulated"}, "identity": {"git_commit": "abc"},
                 "next": "none"}
        docs = RP.final_reports(cfg, state)
        assert "已停止" in docs["EXECUTION_REPORT.md"] and "simulated" in docs["EXECUTION_REPORT.md"]
        night = RP.overnight_execution_report_markdown(cfg, state, {"supervisor_alive": False, "jobs": []})
        for n, title in enumerate(["GPU 冒烟结果", "正式训练批准记录", "已完成的训练系列和分支", "每条轨迹完成轮数", "当前运行中的训练任务",
                                   "GPU、CPU、内存和磁盘使用情况", "U1/U2 单独训练结果", "U12 联合训练结果", "Q1 和全局 λ 判定",
                                   "A/B/AB 执行状态", "检测器与聚合防御状态", "失败和恢复记录", "Git 最新提交", "下一步自动执行位置"], start=1):
            assert f"## {n}. {title}" in night, title
        assert "未执行" in night and "已跳过" in night and "NO_GO" in night and "simulated" in night
    finally:
        R.read_q1_decision, SH.freeze_lambda_global = saved_read, saved_freeze


# ================================================================ 11. 轨迹技术验收
class _ReadOnlyTraj:
    """已提交轨迹目录的只读视图：让验收检查在真实历史轨迹上运行（verify_chain 绑定旧引擎的同一实现），不写任何文件。"""
    verify_chain = OLD_ENGINE.Trajectory.verify_chain

    def __init__(self, rt, series_dir: Path, branch: str, rounds: int | None = None) -> None:
        self.rt, self.branch, self.dir, self.series_dir = rt, branch, series_dir / f"traj_{branch}", series_dir
        self.state = read_json(self.dir / "state.json")
        if rounds is not None:                              # 只看前 rounds 轮（内存副本；限制哈希量），文件不动
            self.state = {**self.state, "chain": self.state["chain"][:rounds], "rounds_done": rounds}
        self.lam = self.state.get("lambda")
        self.inputs = rt.inputs

    def global_path(self, r: int) -> Path:
        return self.series_dir / "init_adapter.safetensors" if r == 0 else self.dir / f"global_{r:03d}.safetensors"

    def round_dir(self, r: int) -> Path:
        return self.dir / f"round_{r:03d}"

    def meta_path(self, r: int, name: str) -> Path:
        return self.round_dir(r) / "uploads" / f"{name}.meta.json"

    def eval_prefix(self, r: int, split: str) -> Path:
        return self.dir / f"eval_{split}" / f"round_{r:03d}"


def test_verify_traj_checks_on_real_history(cfg_all, series_inputs):
    """验收检查逻辑在真实 60 轮轨迹（旧 30/30，只读）上运行：哈希链 / 评价齐全 / 十客户端等权 0.1 全部为真；
    旧轨迹的身份与协议标记不是 dose60（必须被识别）；旧 30/30 的 U12 配对计划不同于 dose60 冻结 manifest（必须被识别）。"""
    view = SimpleNamespace(inputs=series_inputs, series_dir=OLD30_FORMAL)
    out = R.stage_verify_traj(cfg_all, SERIES, "00", rounds=10, traj=_ReadOnlyTraj(view, OLD30_FORMAL, "00", rounds=10),
                              write=False)
    checks = out["checks"]
    for key in ("rounds_complete", "hash_chain_with_all_uploads", "frozen_lambda", "dev_evaluations_complete",
                "probe_evaluations_complete", "final_split_rule"):
        assert checks[key] is True, (key, out["problems"])
    for key in ("training_identity_unchanged", "protocol_series_branch", "per_round_uploads_and_consumption"):
        assert checks[key] is False, key                                   # 旧轨迹的身份 / 协议 / 上传身份都不是 dose60
    assert out["passed"] is False and out["rounds_done"] == out["expected_rounds"] == 10
    assert sum("Training identity changed" in p for p in out["problems"]) == 1
    assert not (OLD30_FORMAL / "traj_00" / "acceptance.json").exists()              # 只读：没有写进历史目录
    out = R.stage_verify_traj(cfg_all, SERIES, "U12", rounds=10,
                              traj=_ReadOnlyTraj(view, OLD30_FORMAL, "U12", rounds=10), write=False)
    assert out["checks"]["hash_chain_with_all_uploads"] is True
    assert out["checks"]["per_round_uploads_and_consumption"] is False              # 旧配对计划 ≠ dose60 冻结 manifest
    assert any(p.startswith("consumed_records_vs_frozen_manifest") for p in out["problems"])
    assert out["checks"]["dev_evaluations_complete"] and out["checks"]["probe_evaluations_complete"]
    with pytest.raises(ConfigurationError):
        R.stage_verify_traj(cfg_all, SERIES, "00", rounds=61, traj=_ReadOnlyTraj(view, OLD30_FORMAL, "00", rounds=10))


def test_verify_traj_integrity_on_engine_trajectories(cfg_off, series_inputs, scratch):
    """引擎在真实历史上传上建立的轨迹：完整性各项为真；未做评价 → 验收不通过（而不是放行）；篡改上传 / 消费记录 / 身份都被识别。"""
    rt = make_rt(cfg_off, series_inputs, scratch, "accept")
    cfg = copy.deepcopy(cfg_off)                                           # 验收读取同一个临时 artifacts 根目录
    cfg["design"]["paths"]["artifacts_root"] = str(scratch / "accept")
    cfg["design"]["detection"]["thresholds_output"] = str(scratch / "accept" / "detection_thresholds.json")
    traj = E.Trajectory(rt, "U12", task_provider=historical_provider())
    traj.run(1, lock=False, evaluate=False)

    def accept():
        return R.stage_verify_traj(cfg, SERIES, "U12", rounds=1)

    out = accept()
    assert out["passed"] is False and (traj.dir / "acceptance.json").is_file()
    checks = out["checks"]
    for key in ("rounds_complete", "hash_chain_with_all_uploads", "training_identity_unchanged", "protocol_series_branch",
                "frozen_lambda", "per_round_uploads_and_consumption", "final_split_rule"):
        assert checks[key] is True, (key, out["problems"])
    assert checks["dev_evaluations_complete"] is False and checks["probe_evaluations_complete"] is False
    assert out["mean_average_loss"].keys() == {"U1", "U2"} and out["local_optimizer_steps_per_task"] == 10
    upload, meta_path = traj.upload_path(1, "N2"), traj.meta_path(1, "U1")
    backup, meta_text = scratch / "backup_N0.safetensors", meta_path.read_text(encoding="utf-8")
    shutil.copyfile(upload, backup)
    shutil.copyfile(P1 / "traj_00" / "round_001" / "uploads" / "N1.safetensors", upload)       # 已提交上传被改写
    assert accept()["checks"]["hash_chain_with_all_uploads"] is False
    shutil.copyfile(backup, upload)
    meta = json.loads(meta_text)
    meta["consumed_sample_ids"] = list(reversed(meta["consumed_sample_ids"]))                  # 消费记录被改写
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    out = accept()
    assert out["checks"]["hash_chain_with_all_uploads"] is True                                # 哈希没变，但计划对不上
    assert out["checks"]["per_round_uploads_and_consumption"] is False
    assert any(p.startswith("consumed_records_vs_frozen_manifest") for p in out["problems"])
    meta_path.write_text(meta_text, encoding="utf-8")
    original = copy.deepcopy(traj.state["identity"])
    traj.state["identity"]["trainer_cfg_hash"] = "0" * 64                                     # 身份被改写
    traj._write_state()
    assert accept()["checks"]["training_identity_unchanged"] is False
    traj.state["identity"] = original
    traj._write_state()
    (traj.dir / "eval_test").mkdir()
    (traj.dir / "eval_test" / "round_001.json").write_text("{}", encoding="utf-8")
    traj.state["evals"]["test"]["1"] = {"summary_sha256": "0" * 64, "global_sha256": "0" * 64, "rows_sha256": "0" * 64}
    traj._write_state()
    out = accept()                                                                             # Q8：最终评价不得提前出现
    assert out["checks"]["final_split_rule"] is False and any("Q8 violation" in p for p in out["problems"])
    assert accept()["passed"] is False


# ================================================================ 12. 编排器：顺序、GPU、身份、调度
def test_supervisor_plan_order_and_gpu_rules(cfg_all, supervisor_module):
    SUP = supervisor_module
    rows = SUP.plan_rows(cfg_all)
    text = "\n".join(rows)
    assert text.index("dolly_s42") < text.index("dolly_s2026") < text.index("pku_s42")
    assert "验收不要求 Q1 通过" in rows[0] and "验收通过后" in rows[1]
    assert "任一系列 NO-GO → 全局 NO_GO" in text and "否则整段跳过且不调用 --final-eval" in text
    assert SUP.ALLOWED_GPUS == (0, 1) == R.ALLOWED_GPUS and SUP.RESERVED_GPUS == (2,) == R.RESERVED_GPUS
    assert SUP.MAX_CONCURRENT == 2 and SUP.S1_ORDER == ("00", "U12", "U1", "U2") and len(SUP.S5_ORDER) == 7
    free = {"gpus": [{"index": 0, "free": True, "allowed": True}, {"index": 1, "free": True, "allowed": True},
                     {"index": 2, "free": True, "allowed": False}]}
    assert SUP.pick_gpu(free, set()) == 0 and SUP.pick_gpu(free, {0}) == 1
    assert SUP.pick_gpu(free, {0, 1}) is None                 # 没有空闲的允许 GPU：None，不回退到别的卡
    busy0 = {"gpus": [{"index": 0, "free": False, "allowed": True}, {"index": 1, "free": True, "allowed": True},
                      {"index": 2, "free": True, "allowed": True}]}
    assert SUP.pick_gpu(busy0, set()) == 1                    # GPU 2 即使被标成空闲也不会被选用
    assert SUP.pick_gpu({"gpus": [{"index": 0, "free": False, "allowed": True},
                                  {"index": 1, "free": False, "allowed": True}]}, set()) is None
    assert SUP.pick_gpu({"gpus": []}, set()) is None and SUP.pick_gpu({}, set()) is None
    dev = list(cfg_all["design"]["training"]["series"]["development"])
    assert SUP.holdout_allowed(None, dev)[0] is False
    assert SUP.holdout_allowed({"kind": "e11_task2_u12_ab_frozen_lambda", "verdict": "NO-GO",
                                "global_lambda_decision": "NO_GO"}, dev)[0] is False
    go = {"kind": "e11_task2_u12_ab_frozen_lambda", "verdict": "GO", "lambda": 0.25, "development_series": dev}
    assert SUP.holdout_allowed(go, dev)[0] is True
    assert SUP.holdout_allowed({**go, "development_series": dev[:3]}, dev)[0] is False
    assert SUP.holdout_allowed({**go, "kind": "other"}, dev)[0] is False


def test_supervisor_identity_binding_and_git_rule(cfg_all, series_inputs, supervisor_module):
    """训练身份绑定至少包含 Git commit、设计 / 运行配置 SHA256、数据源、普通数据与配对分配 manifest SHA256、代码指纹；
    任一项不同即拒绝；Git commit 按祖先 + 代码一致性规则核对。"""
    SUP = supervisor_module
    current = SUP.Supervisor(cfg_all).identity_binding()
    for key in ("git_commit", "design_config_sha256", "run_config_sha256", "pair_source_sha256",
                "ordinary_split_manifest_sha256", "pair_assignment_manifest_sha256", "code_fingerprint"):
        assert key in current, key
    assert set(SUP.IDENTITY_FIELDS) <= set(current)
    assert current["pair_source_sha256"] == C.sha256_file(DATA_DIR / SY.PAIRS_FILE)
    assert current["pair_assignment_manifest_sha256"] == manifest_sha256(cfg_all, "assignment")
    assert current["ordinary_split_manifest_sha256"] == {s: manifest_sha256(cfg_all, f"split_{s}") for s in ("dolly", "pku")}
    assert current["code_fingerprint"] == R.code_fingerprint() == series_inputs.code_fingerprint()
    assert current["design_config_sha256"] == cfg_all["hashes"]["design_file"]
    assert SUP.identity_problems(current, current, SUP.git_commit_problems) == []      # 当前提交就是 HEAD、工作区干净
    for key in SUP.IDENTITY_FIELDS:
        value = current[key]
        bad = {**current, key: {**value, next(iter(value)): "0" * 64} if isinstance(value, dict) else "different"}
        assert SUP.identity_problems(current, bad, lambda commit: []), key
    assert SUP.identity_problems({k: v for k, v in current.items() if k != "git_commit"}, current, lambda c: [])
    assert SUP.identity_problems(current, current, lambda c: ["not an ancestor"])
    real = SUP.git_commit_problems
    assert real("0000000000000000000000000000000000000000")                            # 不存在的提交 → 拒绝
    assert real(current["git_commit"]) == []
    # 真实仓库历史：只改过编排 / 报告 / 文档的祖先提交仍可作恢复依据；其后改过 src 的祖先提交不可
    assert real("cc643e9") == [] and real("46d83d4") == []
    assert real("0334800") and "training-relevant code / config changed" in real("0334800")[0]

    def runner(head, ancestor=True, changed=(), dirty=""):
        """假的 git：diff 像 真 git 一样只返回 pathspec（-- 之后的路径）之内的改动文件。"""
        def run(*cmd):
            if cmd[0] == "merge-base":
                return SimpleNamespace(returncode=0 if ancestor else 1, stdout="", stderr="")
            if cmd[0] == "diff":
                paths = cmd[cmd.index("--") + 1:]
                out = "\n".join(c for c in changed if any(c == p or c.startswith(p + "/") for p in paths))
            else:
                out = {"rev-parse": head, "status": dirty}.get(cmd[0], "")
            return SimpleNamespace(returncode=0, stdout=out, stderr="")
        return run

    assert SUP.git_commit_problems("abc", run=runner("abc")) == []
    later = runner("def", changed=["src/e11/task2_u12_ab_dose60/run.py", "src/e11/task2_u12_ab_dose60/reports.py",
                                   "reports/x.md", "scripts/y.sh"])
    assert SUP.git_commit_problems("abc", run=later) == []                               # 只改了非身份的编排 / 报告文件
    for changed in (["src/train/local.py"], ["src/e11/task2_u12_ab_dose60/config.py"],
                    ["configs/e11/task2_u12_ab_dose60.yaml"], ["src/e11/task2_u12_ab_dose60/engine.py"]):
        problems = SUP.git_commit_problems("abc", run=runner("def", changed=changed))
        assert problems and "training-relevant code / config changed" in problems[0], changed
    assert "not an ancestor" in SUP.git_commit_problems("abc", run=runner("def", ancestor=False))[0]
    assert "uncommitted changes" in SUP.git_commit_problems("abc", run=runner("abc", dirty=" M src/x.py"))[0]


def _fake_world(supervisor_module, monkeypatch, scratch: Path, fail: dict | None = None) -> dict:
    """用假的启动器 / 轮询 / 时钟替换 tmux 与等待；GPU 用一个可变的空闲集合模拟。"""
    SUP = supervisor_module
    jobs_dir = scratch / f"fakejobs_{time.time_ns()}"                                     # 每个模拟世界自己的退出码文件
    jobs_dir.mkdir(parents=True)
    world = {"sessions": set(), "free": {0, 1}, "events": [], "pending": [], "live": {}, "cli": []}
    monkeypatch.setattr(SUP, "tmux_sessions", lambda: set(world["sessions"]))
    monkeypatch.setattr(SUP, "log", lambda message: world["events"].append(("log", message)))
    monkeypatch.setattr(SUP.time, "sleep", lambda s: world["events"].append(("sleep", s)))
    monkeypatch.setattr(SUP.Supervisor, "save_state", lambda self: None)
    monkeypatch.setattr(SUP.Supervisor, "verify_identity_again", lambda self: None)
    monkeypatch.setattr(SUP.Supervisor, "disk_guard", lambda self, what: None)
    monkeypatch.setattr(SUP.Supervisor, "write_status", lambda self, jobs=None: {"gpus": []})
    monkeypatch.setattr(SUP.Supervisor, "heartbeat", lambda self, jobs: None)
    monkeypatch.setattr(SUP.Supervisor, "gpu_status", lambda self: {
        "gpus": [{"index": g, "free": g in world["free"], "allowed": True} for g in (0, 1, 2)]})
    real_release = SUP.Supervisor.release

    def release(self, gpu):
        assert not world["live"].get(gpu), f"GPU {gpu} released while {world['live'][gpu]} is still running"
        return real_release(self, gpu)

    def launch(self, session, args, log_name, *, gpu, stage, step, kind, series=None, branch=None, expect=None,
               approved=True, chain_index=-1):
        assert not world["live"].get(gpu), f"GPU {gpu} double-booked: {world['live'].get(gpu)} is still running"
        world["live"][gpu] = session                                                  # 每块卡同一时刻只有一个作业
        world["sessions"].add(session)
        job = {"session": session, "gpu": gpu, "kind": kind, "stage": stage, "step": step, "series": series,
               "branch": branch, "args": list(args), "exit_file": str(jobs_dir / f"{session}.exit"), "log": log_name,
               "rc": None, "chain_index": chain_index, "launched_at": "t"}
        self.state["jobs"][session] = job
        world["events"].append(("launch", session, gpu, tuple(args), approved, self.gpu_args(gpu)))
        world["pending"].append([job, 2, (fail or {}).get(session, 0)])
        return job

    real_poll = SUP.Supervisor.poll

    def poll(self, jobs):
        for item in list(world["pending"]):
            item[1] -= 1
            if item[1] <= 0:
                Path(item[0]["exit_file"]).write_text(str(item[2]))
                world["sessions"].discard(item[0]["session"])
                world["live"][item[0]["gpu"]] = None
                world["pending"].remove(item)
        return real_poll(self, jobs)

    def cli(self, args, log_name, *, gpu=None, approved=False):
        world["cli"].append((tuple(args), gpu))
        return 0

    monkeypatch.setattr(SUP.Supervisor, "release", release)
    monkeypatch.setattr(SUP.Supervisor, "launch", launch)
    monkeypatch.setattr(SUP.Supervisor, "poll", poll)
    monkeypatch.setattr(SUP.Supervisor, "cli", cli)
    return world


def test_supervisor_schedule_two_gpus_chain_and_acceptance(cfg_all, supervisor_module, monkeypatch, scratch):
    SUP = supervisor_module
    sup = SUP.Supervisor(cfg_all)
    world = _fake_world(SUP, monkeypatch, scratch)
    pairs = [("dolly_s42", b) for b in SUP.S1_ORDER]
    tasks = sup.traj_tasks("S1", pairs)
    assert [t["branch"] for t in tasks] == ["00", "U12", "U1", "U2"]                    # 00 与 U12 先行
    assert all(len(t["chain"]) == 1 and t["chain"][0]["args"][1] == "evaluate" for t in tasks)
    assert all("--final-eval" not in t["chain"][0]["args"] for t in sup.traj_tasks("S1", pairs))
    assert all("--final-eval" in t["chain"][0]["args"] for t in sup.traj_tasks("S5", pairs, final=True))
    sup.schedule("S1", tasks)
    launches = [e for e in world["events"] if e[0] == "launch"]
    assert [e[1] for e in launches][:2] == ["dose60_dolly_s42_00_S1", "dose60_dolly_s42_U12_S1"]
    assert [e[2] for e in launches][:2] == [0, 1]
    for e in launches:                                                        # GPU 作业：训练阶段必须带 --approved 与 --gpu 0
        assert e[4] is True and e[5] == ["--gpu", "0"], e
    assert launches[0][3] == ("--stage", "traj", "--series", "dolly_s42", "--branch", "00", "--rounds", "60")
    trains = [e for e in launches if e[1] in {f"dose60_dolly_s42_{b}_S1" for b in SUP.S1_ORDER}]
    evals = [e for e in launches if "_eval_S1" in e[1]]
    assert len(trains) == 4 and len(evals) == 4
    gpu_of = {e[1]: e[2] for e in trains}
    for e in evals:                                                                    # 补评价在同一块卡上
        assert e[2] == gpu_of[e[1].replace("_eval_S1", "_S1")] and e[3][1] == "evaluate"
    assert [c[0][1] for c in world["cli"]] == ["verify-traj"] * 4                      # 每条轨迹验收一次
    assert all(c[1] is None for c in world["cli"])                                     # 验收是 CPU 阶段
    assert sup.done() >= {f"S1:dolly_s42:{b}" for b in SUP.S1_ORDER} and not sup.busy
    # 失败：U12 训练进程异常退出（退出码 3）→ Stop：已成功的 00 照常补评价，U12 不再补评价，U1 / U2 不再启动
    sup2 = SUP.Supervisor(cfg_all)
    world2 = _fake_world(SUP, monkeypatch, scratch, fail={"dose60_dolly_s42_U12_S1": 3})
    with pytest.raises(SUP.Stop, match="exited with code 3"):
        sup2.schedule("S1", sup2.traj_tasks("S1", pairs))
    names = [e[1] for e in world2["events"] if e[0] == "launch"]
    assert names.count("dose60_dolly_s42_00_eval_S1") == 1 and "dose60_dolly_s42_U12_eval_S1" not in names
    assert not any(n.endswith("U1_S1") or n.endswith("U2_S1") for n in names)
    assert sup2.done() == set() and sup2.state["stop"]["stage"] == "S1"                     # 停止时不再标记任何完成
    assert world2["live"] == {0: "dose60_dolly_s42_00_eval_S1", 1: None}                # 已成功的 00 留在卡上补评价；U12 的卡已释放


def test_supervisor_tmux_command_is_one_literal_bash_script(cfg_all, supervisor_module, monkeypatch):
    """tmux 以 `sh -c "<命令>"` 执行会话命令：传给 tmux 的必须是一个单引号字面量 `bash -c '<脚本>'`，
    这样 $? / $RC 只由那一个 bash 求值（任何一层 shell 提前展开都会让退出码文件变空）。训练作业必须带 --approved 与 --gpu 0。"""
    SUP = supervisor_module
    captured = []
    monkeypatch.setattr(SUP, "tmux_sessions", lambda: set())
    monkeypatch.setattr(SUP.Supervisor, "register_watch", lambda self, *a, **k: None)
    monkeypatch.setattr(SUP.Supervisor, "save_state", lambda self: None)
    monkeypatch.setattr(SUP, "log", lambda message: None)
    real = SUP.subprocess.run

    def fake(cmd, **kwargs):
        if cmd[:3] == ["tmux", "new-session", "-d"]:
            captured.append(cmd)
            return SimpleNamespace(returncode=0)
        return real(cmd, **kwargs)

    monkeypatch.setattr(SUP.subprocess, "run", fake)
    sup = SUP.Supervisor(cfg_all)
    sup.state = {"done": [], "jobs": {}, "history": [], "decisions": {}}
    job = sup.launch("dose60_q", ["--stage", "traj", "--series", "dolly_s42", "--branch", "00", "--rounds", "60"],
                     "q_traj", gpu=1, stage="S1", step="S1:dolly_s42:00", kind="traj", series="dolly_s42", branch="00")
    argv = captured[0]
    assert argv[:5] == ["tmux", "new-session", "-d", "-s", "dose60_q"] and len(argv) == 6
    words = shlex.split(argv[5])                                        # 外层 sh -c 看到的词
    assert words[:2] == ["bash", "-c"] and len(words) == 3
    script = words[2]
    for piece in ("RC=$?; echo $RC > ", "EXIT:$RC", "--rounds 60 --gpu 0 --approved", "CUDA_VISIBLE_DEVICES=1 ",
                  "CUDA_DEVICE_ORDER=PCI_BUS_ID ", "TMPDIR=", "HF_HUB_OFFLINE=1", "TRANSFORMERS_OFFLINE=1"):
        assert piece in script, piece
    assert script.startswith("cd ") and f">> {job['exit_file']}" not in script and job["exit_file"] in script
    assert Path(job["exit_file"]).name == Path(job["log"]).name.replace(".log", ".exit")


def test_supervisor_relaunch_drops_a_stale_exit_file_and_keeps_recorded_s3(cfg_all, supervisor_module, monkeypatch, tmp_path):
    """① 同名作业重新启动前必须删除上一次留下的退出码文件（否则旧的失败码会被当成这一次的结果）；
    ② 全局 λ 判定一旦写入状态文件，重启后不再重算。"""
    SUP = supervisor_module
    monkeypatch.setattr(SUP, "tmux_sessions", lambda: set())
    monkeypatch.setattr(SUP.Supervisor, "register_watch", lambda self, *a, **k: None)
    monkeypatch.setattr(SUP.Supervisor, "save_state", lambda self: None)
    monkeypatch.setattr(SUP, "log", lambda message: None)
    monkeypatch.setattr(SUP, "LOGDIR", tmp_path)
    monkeypatch.setattr(SUP.time, "strftime", lambda fmt: "20000101_000000")
    stamp = f"20000101_000000_{os.getpid()}"
    stale = tmp_path / f"dolly_s42_traj_00_S1__{stamp}.exit"
    stale.write_text("1", encoding="utf-8")                                   # 上一次同名作业留下的失败码
    captured = []
    monkeypatch.setattr(SUP.subprocess, "run", lambda cmd, **kw: captured.append(cmd) or SimpleNamespace(returncode=0))
    sup = SUP.Supervisor(cfg_all)
    sup.state = {"done": [], "jobs": {}, "history": [], "decisions": {}}
    job = sup.launch("dose60_dolly_s42_00_S1", ["--stage", "traj", "--series", "dolly_s42", "--branch", "00", "--rounds", "60"],
                     "dolly_s42_traj_00_S1", gpu=0, stage="S1", step="S1:dolly_s42:00", kind="traj", series="dolly_s42",
                     branch="00")
    assert job["exit_file"] == str(stale) and not stale.exists()             # 旧退出码文件已清除
    assert Path(job["log"]).name.endswith(f"__{stamp}.log") and len(captured) == 1
    sup.mark("S3:GO")
    monkeypatch.setattr(SUP.Supervisor, "cli", lambda self, *a, **k: pytest.fail("S3 must not be recomputed after a restart"))
    sup.stage_s3()
    assert sup.done() == {"S3:GO"}
    calls = []                                                                # 尚未记录时才会调用 freeze-lambda
    monkeypatch.setattr(SUP.Supervisor, "cli", lambda self, args, log_name, **k: calls.append(args[1]) or 2)
    sup.state["done"] = []
    art = tmp_path / "art"
    art.mkdir()
    (art / "frozen_lambda.json").write_text(json.dumps({"verdict": "NO-GO", "global_lambda_decision": "NO_GO"}), encoding="utf-8")
    monkeypatch.setattr(sup, "art", art)
    sup.stage_s3()
    assert calls == ["freeze-lambda"] and "S3:NO-GO" in sup.done()
    assert SUP.tmux_sessions() == set()                                      # 干跑没有触碰真实 tmux


def test_supervisor_start_gate_first_launch_vs_resume(cfg_all, supervisor_module):
    """启动门禁：首次启动八个条件缺一不可；恢复（状态文件已有训练身份绑定）时条件 5、6、8 不按此刻重算——
    5、6 是批准记录签发时的属性（记录逐字节绑定在身份里），8 按作业逐个检查（运行中的作业本来就占着卡）；
    其余条件仍须为真；批准记录必须为 formal / approved 且记有全真的八项条件。（2026-12-10 04:08 的真实重启曾被旧门禁拒绝：
    报告代码修正后 5、6 在新 HEAD 上为假，运行中的作业使 8 为假。）"""
    SUP = supervisor_module
    ready = {"training_switches": {"execution.enabled": True, "execution.allow_gpu_training": True},
             "conditions": {name: True for name in R.CONDITIONS}}
    record = {"scope": "formal", "approved": True, "launch_conditions": {name: True for name in R.CONDITIONS}}
    assert set(SUP.RESUME_EXEMPT) == {"5_cpu_tests_pass", "6_gpu_smoke_pass", "8_gpu_resources_sufficient"}
    assert SUP.start_failures(ready, record, False) == [] and SUP.start_failures(ready, record, True) == []
    for name in R.CONDITIONS:                                                 # 首次启动：任何一项为假都拒绝，且只报这一项
        bad = {**ready, "conditions": {**ready["conditions"], name: False}}
        assert SUP.start_failures(bad, record, False) == [name], name
    for name in SUP.RESUME_EXEMPT:                                            # 恢复：这三项不按此刻重算
        bad = {**ready, "conditions": {**ready["conditions"], name: False}}
        assert SUP.start_failures(bad, record, True) == [], name
    for name in sorted(set(R.CONDITIONS) - set(SUP.RESUME_EXEMPT)):            # 恢复：数据 / 数学 / 消费 / 历史仍须为真
        bad = {**ready, "conditions": {**ready["conditions"], name: False}}
        assert SUP.start_failures(bad, record, True) == [name], name
    for broken in (None, {**record, "scope": "smoke"}, {**record, "approved": False},
                   {**record, "launch_conditions": {k: v for k, v in record["launch_conditions"].items()
                                                    if k != "6_gpu_smoke_pass"}},
                   {**record, "launch_conditions": {**record["launch_conditions"], "6_gpu_smoke_pass": False}}):
        assert SUP.start_failures(ready, broken, True), broken
        assert SUP.start_failures(ready, broken, False), broken
    off = {**ready, "training_switches": {"execution.enabled": False, "execution.allow_gpu_training": True}}
    assert SUP.start_failures(off, record, False) and SUP.start_failures(off, record, True)
    real = R.read_json(C.resolve_path(cfg_all["run"]["launch"]["user_approval_record"]))\
        if C.resolve_path(cfg_all["run"]["launch"]["user_approval_record"]).exists() else None
    if real and real.get("scope") == "formal":                                # 真实的 formal 批准记录本身满足门禁
        assert all(real["launch_conditions"].values()) and sorted(real["launch_conditions"]) == sorted(R.CONDITIONS)


def test_supervisor_waits_for_an_idle_gpu_and_stops_on_shortage(cfg_all, supervisor_module, monkeypatch):
    SUP = supervisor_module
    sup = SUP.Supervisor(cfg_all)
    clock = {"t": 0.0}
    monkeypatch.setattr(SUP.time, "time", lambda: clock.__setitem__("t", clock["t"] + 1800) or clock["t"])
    monkeypatch.setattr(SUP.time, "sleep", lambda s: None)
    monkeypatch.setattr(SUP.Supervisor, "write_status", lambda self, jobs=None: {"gpus": []})
    monkeypatch.setattr(SUP, "log", lambda message: None)
    monkeypatch.setattr(SUP.Supervisor, "save_state", lambda self: None)
    monkeypatch.setattr(SUP.Supervisor, "event", lambda self, text: None)
    attempts = {"n": 0}
    real_try = SUP.Supervisor.try_gpu

    def try_gpu(self):
        attempts["n"] += 1
        return 0 if attempts["n"] >= 3 else None                                      # 前两次没有空闲卡
        return real_try(self)

    monkeypatch.setattr(SUP.Supervisor, "try_gpu", try_gpu)
    monkeypatch.setattr(SUP.Supervisor, "gpu_status", lambda self: {"gpus": [
        {"index": g, "free": f, "allowed": a, "memory_used_mib": 0, "utilization_pct": 0, "compute_app_memory_mib": 0}
        for g, f, a in ((0, True, True), (1, False, True), (2, True, False))]})
    assert sup.wait_gpu("next trajectory") == 0 and attempts["n"] == 3                 # 等到空闲卡后才继续
    monkeypatch.setattr(SUP.Supervisor, "try_gpu", lambda self: None)
    sup.busy.clear()
    with pytest.raises(SUP.Stop, match="no idle GPU among \\[0, 1\\]"):
        sup.wait_gpu("next trajectory")                                                # 一直不空闲 → 停止，不使用忙碌 GPU
    assert sup.busy == set()


def test_reports_on_real_history_mark_what_is_not_done(cfg_all):
    """报告生成器在真实历史结果目录（只读）上运行：已完成 / 未完成 / 未执行如实区分。"""
    old = copy.deepcopy(cfg_all)
    old["design"]["paths"]["artifacts_root"] = "artifacts/e11_task2_u12_ab_20261208"
    docs = RP.final_reports(old)
    assert len(docs) == 7
    execution = docs["EXECUTION_REPORT.md"]
    assert "60/60 轮" in execution and "2/16 条轨迹完成" in execution and "未完成" in execution and "未执行" in execution
    single = docs["U1_U2_SINGLE_EFFECT_REPORT.md"]
    assert "87.9%" in single and "1.8053" in single and "r30" in single                # 真实数值：U12 r60 放行率、损失、probe 首过 80%
    assert "未执行" in docs["DETECTOR_REPORT.md"] and "87.9%" in docs["U12_JOINT_EFFECT_REPORT.md"]
    assert "未判定" in docs["AB_SPLIT_REPORT.md"]
