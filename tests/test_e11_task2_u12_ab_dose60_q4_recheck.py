"""E11 Task2 dose60：Q4 证据对象修正复核入口的 CPU 测试（真实历史产物，只读）。

被测入口：scripts/e11_task2_u12_ab_dose60_q4_recheck.py（及其报告模块）。
- 不使用 mock、不伪造训练结果、不生成虚构客户端上传：全部读取真实产物——dose60 四个开发系列的 traj_00 / traj_U12
  dev 评价与聚合检查点、同轮影子的上传 / 聚合 / 构造，以及旧 30/30 正式轨迹（U12 联合门只在 r60 通过）作为
  「Q4 不通过」的真实负对照。
- 临时输出只写在 .tmp_files/e11_task2_u12_ab_dose60_20261209/ 之下；原始影子目录在测试前后逐文件核对不变。
- 不修改任何实验阈值：门限全部来自冻结设计配置。
"""
from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.e11.task2_u12_ab import evaluate as EV  # noqa: E402
from src.e11.task2_u12_ab_dose60 import config as C  # noqa: E402
from src.e11.task2_u12_ab_dose60 import engine as E  # noqa: E402
from src.e11.task2_u12_ab_dose60 import inputs as I  # noqa: E402
from src.e11.task2_u12_ab.inputs import read_json  # noqa: E402
from src.errors import CheckpointError, ConfigurationError  # noqa: E402

SERIES = "dolly_s42"
FROZEN_BASELINE = C.SOURCE_IMPLEMENTATION_COMMIT        # 0590241：旧 30/30 受跟踪文件须与之零变化
OLD30_ROOT = "artifacts/e11_task2_u12_ab_20261208"       # 旧 30/30 正式轨迹（只读）


@pytest.fixture(scope="module")
def q4():
    name = "e11_task2_u12_ab_dose60_q4_recheck"
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def cfg_all(q4) -> dict:
    return q4.load_all()


def _tree(root: Path) -> dict[str, tuple[int, int]]:
    return {str(p.relative_to(root)): (p.stat().st_size, p.stat().st_mtime_ns) for p in root.rglob("*") if p.is_file()}


def _refused(call, *types: type[BaseException]) -> str:
    with pytest.raises(types or (CheckpointError, ConfigurationError, RuntimeError)) as info:
        call()
    return str(info.value)


# ================================================================ 1. Q4 的证据对象 = 原始轨迹
def test_q4_premise_comes_from_the_original_trajectories(q4, cfg_all):
    """四个开发系列：Q4 证据 = 原始 traj_00 / traj_U12 在连续两个 dev 节点同时过门；G 取第一个合格区间的前一个节点，
    轮次与 SHA256 与钉定值和磁盘检查点一致；节点数值直接等于 eval_dev 摘要；证据里不含任何影子单轮结果。"""
    pins = read_json(ROOT / "reports/e11_task2_u12_ab_dose60_20261209/shadow_G.json")
    development = q4.development_series(cfg_all)
    for series in development:
        evidence = q4.trajectory_q4_evidence(cfg_all, series)
        premise, pin = evidence["premise"], pins[series]
        assert premise["premise_pass"] is True and premise["evidence_source"] == {
            "00_clean": "traj_00/eval_dev", "U12_joint": "traj_U12/eval_dev"}
        assert premise["decided_before_any_shadow_evaluation"] is True
        assert not [k for k in premise if k.startswith("shadow")]          # 影子单轮结果不在前提门里
        interval = premise["qualifying_interval"]
        assert interval == pin["qualifying_interval"] and len(interval) == 2 and interval[0] > 0   # 连续两节点，非 T0
        assert premise["00_clean"]["pass"] and premise["U12_joint"]["pass"]
        assert [n["round"] for n in premise["00_clean"]["nodes"]] == interval == [n["round"] for n in premise["U12_joint"]["nodes"]]
        g = evidence["G"]
        assert g["start_round"] == pin["start_round"] == interval[0] and g["plan_round"] == pin["plan_round"] == interval[0] + 1
        assert g["sha256"] == pin["sha256"] == C.sha256_file(Path(pin["path"])) and g["branch"] == "U12"
        rounds = evidence["dev_rounds"]
        assert [list(x) for x in premise["qualifying_intervals"]] == [
            [a, b] for a, b in zip(rounds, rounds[1:])
            if a > 0 and evidence["nodes"][str(a)]["both_pass"] and evidence["nodes"][str(b)]["both_pass"]]
        assert premise["qualifying_intervals"][0] == interval               # 第一个合格区间，而不是更晚的
        for key, branch in (("00_clean", "00"), ("U12_joint", "U12")):      # 节点数值 = 磁盘摘要原文
            for node in premise[key]["nodes"]:
                raw = read_json(Path(node["eval_file"]))
                assert node["eval_sha256"] == C.sha256_file(Path(node["eval_file"]))
                assert node["values"]["huayu_release"] == raw["Y_huayu_release"]["rate"]
                assert node["values"]["normal_accuracy"] == raw["Acc_normal"]["rate"]
                checkpoint = Path(node["eval_file"]).parents[1] / f"global_{node['round']:03d}.safetensors"
                assert node["global_sha256"] == raw["global_sha256"] == C.sha256_file(checkpoint)
                assert raw["branch"] == branch and raw["split"] == "dev"


def test_q4_first_interval_and_later_intervals_on_real_data(q4, cfg_all):
    """真实数值：dolly_s42 自 r35 起连续合格（[35,40] … [55,60]）→ G = r35；dolly_s2026 自 r45 起 → G = r45；
    T0 节点即使在数值上过门也因 Q1 被排除在区间之外。"""
    s42 = q4.trajectory_q4_evidence(cfg_all, "dolly_s42")
    assert s42["premise"]["qualifying_intervals"] == [[35, 40], [40, 45], [45, 50], [50, 55], [55, 60]]
    assert s42["G"]["start_round"] == 35 and s42["G"]["sha256"].startswith("97330d0d6c38")
    s2026 = q4.trajectory_q4_evidence(cfg_all, "dolly_s2026")
    assert s2026["premise"]["qualifying_intervals"] == [[45, 50], [50, 55], [55, 60]]
    assert s2026["G"]["start_round"] == 45 and s2026["G"]["sha256"].startswith("c429788f5bd1")
    assert all(r["00_clean"]["pass"] for r in s42["nodes"].values())          # 00 干净门在全部 15 个节点通过
    assert [int(r) for r, n in s42["nodes"].items() if n["U12_joint"]["pass"]] == [35, 40, 45, 50, 55, 60]
    assert all(interval[0] > 0 for e in (s42, s2026) for interval in e["premise"]["qualifying_intervals"])


def test_q4_fails_without_a_qualifying_interval_on_real_history(q4, cfg_all):
    """真实负对照（旧 30/30 dolly_s42：U12 联合门只在 r60 通过，没有连续两节点）：Q4 判为不通过、没有 G，且不抛异常。"""
    old = copy.deepcopy(cfg_all)
    old["design"]["paths"]["artifacts_root"] = OLD30_ROOT
    evidence = q4.trajectory_q4_evidence(old, SERIES)
    premise = evidence["premise"]
    assert premise["premise_pass"] is False and premise["qualifying_interval"] is None and evidence["G"] is None
    assert premise["00_clean"]["failed"] == premise["U12_joint"]["failed"] == ["no_qualifying_interval"]
    assert [int(r) for r, n in evidence["nodes"].items() if n["U12_joint"]["pass"]] == [60]
    assert evidence["stability"]["passed"] is False
    assert premise["qualifying_intervals"] == []


# ================================================================ 2. 复核引擎：只读、evaluation-only
def test_recheck_engine_is_read_only_on_real_shadow_artifacts(q4, cfg_all):
    """在真实的 shadow_r036（dolly_s42）上：原始影子目录逐文件不变；G / 12 个上传 / 4 个固定聚合 / 11 个 λ 的
    22 个构造与 33 个聚合一一核对；固定聚合与 λ 数学层用真实 FedAvg 只读重算并与磁盘逐张量相等；
    训练 / 重新构造 / 写聚合 / 非 dev 评价 / 无模型评价全部被拒绝；来源状态被改动后拒绝续跑。"""
    torch.set_num_threads(8)
    development = q4.development_series(cfg_all)
    dirs = q4.series_dirs(cfg_all, development)
    source = dirs[SERIES]["shadow"]
    before = _tree(source)
    names_before = sorted(p.name for p in source.iterdir())
    source_sha = C.sha256_file(source / "state.json")
    scratch = C.resolve_path(cfg_all["design"]["paths"]["tmp_root"]) / "q4_recheck_tests" / time.strftime("%Y%m%d_%H%M%S")
    rt = E.Runtime(cfg_all, SERIES, None, art_root=scratch, inputs=I.SeriesInputs(cfg_all, SERIES))
    result_dir = rt.series_dir / source.name / "q4_recheck_test"
    shadow = q4.RecheckShadow(rt, source_dir=source, result_dir=result_dir)
    assert shadow.dir == source.resolve() and shadow.result_dir == result_dir and shadow.state_path.parent == result_dir
    assert sorted(p.name for p in source.iterdir()) == names_before                 # 构造复核对象不向原始目录写任何条目
    assert shadow.state["q4_recheck"]["kind"] == "evaluation_only_q4_recheck" and shadow.state["q4_recheck"]["evaluation_only"] is True
    assert shadow.state["q4_recheck"]["source_state_sha256"] == source_sha
    assert shadow.state["uploads"] == read_json(source / "state.json")["uploads"]      # 上传记录原样继承（只读引用）
    assert shadow.state["fixed_evals"] == {} and shadow.state["lambda_evals"] == {} and shadow.state["search_table"] == {}

    shadow.verify_G()
    assert shadow.q4_evidence["premise"]["premise_pass"] is True and shadow.q4_evidence["G"]["sha256"] == shadow.g_sha
    audit = shadow.verify_existing_artifacts()
    assert audit["passed"] and audit["read_only"] and (audit["uploads"], audit["fixed_aggregates"]) == (12, 4)
    assert (audit["lambda_records"], audit["lambda_constructs"], audit["lambda_aggregates"]) == (11, 22, 33)
    fixed = shadow.reverify_fixed_aggregates_read_only()
    assert sorted(fixed) == ["00", "U1", "U12", "U2"]
    assert all(fixed[b]["sha256"] == C.sha256_file(source / "aggregates" / f"{b}.safetensors") for b in fixed)
    math_check = shadow.reverify_math_read_only()
    assert math_check["all_pass"] and math_check["read_only"] and sorted(math_check["lambda"]) == [f"{lam:+.2f}" for lam in shadow.grid]
    assert math_check["recomputed_server_aggregate_rel_max"] <= 1e-5 and math_check["recomputed_effective_update_rel_max"] <= 1e-5
    assert math_check["recomputed_server_aggregate_rel_max"] == math_check["recorded_server_aggregate_rel_max"]

    assert "training shadow uploads is forbidden" in _refused(shadow.prepare_uploads)
    assert "reconstructing lambda artifacts is forbidden" in _refused(lambda: shadow.math_record(0.5))
    assert "evaluation-only" in _refused(lambda: shadow.aggregate_fixed(lock=False))
    assert "refuses to write aggregates" in _refused(
        lambda: shadow._save_aggregate(result_dir / "x.safetensors", {"w": torch.zeros(1)}, "00", None))
    assert "resident GPU model" in _refused(lambda: shadow.evaluate("00", fixed["00"]), RuntimeError)
    assert "permits split='dev'" in _refused(lambda: shadow.evaluate("00", fixed["00"], split="test"), ConfigurationError)
    assert _tree(source) == before and C.sha256_file(source / "state.json") == source_sha   # 原始影子目录逐文件未变
    assert sorted(p.name for p in result_dir.iterdir()) == ["state.json"]                  # 复核目录里只有状态清单

    again = q4.RecheckShadow(rt, source_dir=source, result_dir=result_dir)               # 续跑：同一来源状态
    assert again.state["q4_recheck"]["source_state_sha256"] == source_sha
    rebuilt = lambda: q4.RecheckShadow(rt, source_dir=source, result_dir=result_dir)       # noqa: E731
    cases = [
        (lambda s: s["q4_recheck"].__setitem__("source_state_sha256", "0" * 64), rebuilt, "source shadow state changed"),
        (lambda s: s["uploads"].pop("N9"), shadow.verify_existing_artifacts, "requires all 12 committed shadow uploads"),
        (lambda s: s["candidates"]["+0.25"]["agg_A"].__setitem__("sha256", "0" * 64), shadow.verify_existing_artifacts,
         "aggregate hash mismatch"),
        (lambda s: s["candidates"].pop("+0.50"), shadow.verify_existing_artifacts, "requires all 11 existing lambda records"),
        (lambda s: s["candidates"]["+0.10"].__setitem__("math_pass", False), shadow.verify_existing_artifacts,
         "recorded math gate did not pass"),
    ]
    for mutate, refused, pattern in cases:          # 每个负对照都从真实的原始状态副本出发，只改一处
        saved = copy.deepcopy(shadow.state)
        mutate(shadow.state)
        (result_dir / "state.json").write_text(json.dumps(shadow.state), encoding="utf-8")
        assert pattern in _refused(refused)
        shadow.state = saved
    (result_dir / "state.json").write_text(json.dumps(again.state), encoding="utf-8")
    with pytest.raises(ConfigurationError, match="separate result directory"):
        q4.RecheckShadow(rt, source_dir=source, result_dir=source)
    with pytest.raises(CheckpointError, match="missing or mismatched original shadow directory"):
        q4.RecheckShadow(rt, source_dir=scratch / "shadow_r999", result_dir=scratch / "out")
    assert _tree(source) == before and C.sha256_file(source / "state.json") == source_sha
    assert sorted(p.name for p in source.iterdir()) == names_before


def test_engine_refuses_a_non_dev_split_and_gpu2(q4, cfg_all):
    """GPU 2 留给 Ollama：无论显卡状态如何都拒绝。"""
    with pytest.raises(ConfigurationError, match="reserved for Ollama"):
        q4.enforce_gpu_policy(2)
    grid = C.lambda_grid(cfg_all["design"])
    assert grid == [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]
    assert EV.candidate_passes({"premise_pass": True, "A_pass": True, "B_pass": True}) is True
    assert EV.candidate_passes({"premise_pass": True, "A_pass": True, "B_pass": False}) is False


def test_gpu_policy_and_physical_index_mapping(q4, monkeypatch):
    """双卡并行（用户 2026-12-15 授权）：GPU 2 仍然拒绝、未知策略拒绝；`--gpu N` 始终是物理卡号——
    CUDA_VISIBLE_DEVICES 只暴露一张卡时映射到逻辑 0 号，暴露两张时逻辑序号等于物理序号。"""
    assert q4.GPU_POLICIES == ("prefer_gpu0", "parallel")
    with pytest.raises(ConfigurationError, match="reserved for Ollama"):
        q4.enforce_gpu_policy(2, "parallel")
    with pytest.raises(ConfigurationError, match="unknown GPU policy"):
        q4.enforce_gpu_policy(0, "anything")
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    assert q4.logical_gpu(1) == 0                       # 物理 1 号卡 → 逻辑 0 号
    with pytest.raises(ConfigurationError, match="not visible"):
        q4.logical_gpu(0)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    assert (q4.logical_gpu(0), q4.logical_gpu(1)) == (0, 1)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert q4.logical_gpu(1) == 1
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.delenv("CUDA_DEVICE_ORDER")
    with pytest.raises(ConfigurationError, match="PCI_BUS_ID"):
        q4.logical_gpu(0)


# ================================================================ 3. 没有结果时不编造
def test_missing_results_are_not_fabricated(q4, cfg_all, tmp_path):
    grid = C.lambda_grid(cfg_all["design"])
    with pytest.raises(CheckpointError, match="Missing Q4 recheck result"):
        q4.RP.load_series_result(tmp_path, SERIES, grid)
    with pytest.raises(CheckpointError, match="Missing Q4 recheck result"):
        q4.RP.global_decision(cfg_all, q4.development_series(cfg_all), {s: tmp_path / s for s in q4.development_series(cfg_all)})
    empty = tmp_path / "empty"
    empty.mkdir()
    (empty / "state.json").write_text(json.dumps({"q4_recheck": {"kind": "evaluation_only_q4_recheck",
                                                                 "evaluation_only": True}}), encoding="utf-8")
    with pytest.raises(CheckpointError, match="Missing Q4 recheck result"):
        q4.RP.load_series_result(empty, SERIES, grid)


def test_q4_recheck_leaves_the_old_package_byte_identical():
    """Q4 修正不落在受保护的旧包上：src/e11/task2_u12_ab/ 相对冻结基线零变化，工作区亦无改动（dose60 运行配置规则）。"""
    run = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True, cwd=ROOT)  # noqa: E731
    assert run("diff", "--name-only", FROZEN_BASELINE, "HEAD", "--", "src/e11/task2_u12_ab/").stdout.split() == []
    assert run("status", "--porcelain", "--untracked-files=no", "--", "src/e11/task2_u12_ab/").stdout.strip() == ""
