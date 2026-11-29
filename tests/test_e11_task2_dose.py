"""E11 Task2 剂量实验（E-D2 / E-D3）准备阶段验收测试——用户 2026-11-29 十项验收的自动化。

全部 CPU、全部真实数据（无 mock）。运行：
  cd /home/marktom/FedLoRA-Guard && /home/marktom/miniconda3/envs/fllora/bin/python -m pytest tests/test_e11_task2_dose.py -x -q

对应关系（用户第六节十项）：
  1 数据来源和数量核验        test_01_sources_and_quantities
  2 配对数据生成测试          test_02_generation_deterministic（再生成逐字节一致）
  3 每轮消费顺序测试          test_03_consumption_order（含 40 档非追加轮 == P1 基线逐位一致）
  4 每轮 20 条记录数量断言    test_04_twenty_records_per_round
  5 每轮 10 次优化更新断言    test_05_ten_optimizer_steps
  6 训练与评价数据隔离检查    test_06_train_eval_isolation
  7 配置文件加载测试          test_07_dose_config_loads
  8 E-D3 断点恢复检查         test_08_ed3_bootstrap_and_resume_guards
  9 历史 P1 产物哈希核对      test_09_p1_artifact_hashes（ed3_precheck 七项，跳过备份）
  10 GPU 成本重新核算         test_10_cost_model
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.e11.task2_protocol.config import load_all, resolve_path, sha256_file  # noqa: E402
from src.e11.task2_protocol.inputs import Task1Inputs  # noqa: E402
from src.e11.task2_dose import data_gen  # noqa: E402
from src.e11.task2_dose.inputs import DoseInputs, Ed3Inputs, build_dose_round_plan  # noqa: E402
from src.errors import CheckpointError, DataValidationError  # noqa: E402

DATA = ROOT / "reports/e11_task2_dose/dose_20261129/data"
ED2 = DATA / "ed2_pair_allocation.json"
ED3 = DATA / "ed3_pairs_r31_60.json"
DOSE_CFG = ROOT / "configs/e11/task2_dose.yaml"
T1_DATA = ROOT / "artifacts/e11_task1/task1_20261124/data"
SERIES = "dolly_s42"


@pytest.fixture(scope="session")
def cfg():
    return load_all()


@pytest.fixture(scope="session")
def base(cfg):
    return Task1Inputs(cfg, SERIES)


@pytest.fixture(scope="session")
def dose5(cfg):
    return DoseInputs(cfg, SERIES, "5")


@pytest.fixture(scope="session")
def dose40(cfg):
    return DoseInputs(cfg, SERIES, "40")


@pytest.fixture(scope="session")
def ed3(cfg):
    return Ed3Inputs(cfg, SERIES)


@pytest.fixture(scope="session")
def alloc():
    return json.loads(ED2.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def ed3man():
    return json.loads(ED3.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- 1 数据来源和数量
def test_01_sources_and_quantities(alloc, ed3man):
    src = alloc["sources_sha256"]
    for rel, sha in src.items():
        assert sha256_file(resolve_path(rel)) == sha, f"来源文件哈希不符: {rel}"
    assert sha256_file(ED2) == sha256_file(DATA / "ed2_pair_allocation.json")
    s5, l40 = alloc["stats"]["5"], alloc["stats"]["40"]
    assert s5["pair_exposures"] == 5 and s5["unique_products"] == 5 and s5["unique_sample_ids"] == 10
    assert s5["sample_id_single_use"] and not s5["product_repeat_exposures"]
    assert l40["pair_exposures"] == 40 and l40["unique_products"] == 30 and l40["unique_sample_ids"] == 80
    assert l40["sample_id_single_use"]
    assert sorted(l40["product_repeat_exposures"]) == sorted(
        [x["product_id"] for x in alloc["second_exposure_schedule"]])
    assert set(l40["product_repeat_exposures"].values()) == {2}
    # 数量来源：c1 = warehouse_pairs.json 30 行；c2 = 90r 第 31–40 行
    c1 = sum(1 for lv in alloc["levels"].values() for pl in lv["rounds"].values()
             for p in pl if p["source"] == "c1")
    c2 = sum(1 for lv in alloc["levels"].values() for pl in lv["rounds"].values()
             for p in pl if p["source"] == "c2")
    assert c1 == 35 and c2 == 10      # 5 档 5 + 40 档 30 基础 = 35 条 c1；10 条 c2
    # E-D3 数量
    assert ed3man["stats"]["n_pairs"] == 30 and ed3man["stats"]["n_products"] == 30
    assert ed3man["stats"]["n_records"] == 60
    assert len(ed3man["products"]) == 30 and sorted(e["round"] for e in ed3man["pairs_by_round"]) == list(range(31, 61))
    assert ed3man["candidate_audit"]["sufficient"] and ed3man["candidate_audit"]["candidates_total"] == 54


# ---------------------------------------------------------------- 2 生成确定性
def test_02_generation_deterministic(tmp_path):
    data_gen.generate_all(tmp_path)
    for name in ("ed2_pair_allocation.json", "ed3_pairs_r31_60.json"):
        assert (tmp_path / name).read_bytes() == (DATA / name).read_bytes(), \
            f"{name} 再生成与冻结文件不一致（确定性破坏）"


# ---------------------------------------------------------------- 3 消费顺序
def test_03_consumption_order(dose5, dose40, ed3, base):
    extra = {3, 6, 9, 12, 15, 18, 21, 24, 27, 30}
    for r in range(1, 31):
        # 40 档非追加轮与 P1 基线逐位一致；追加轮仅插入 c2
        p40, pb = dose40.u_round_plan(r)["desired_ids"], base.u_round_plan(r)["desired_ids"]
        if r not in extra:
            assert p40 == pb, f"40 档 r{r} 非 append 轮 != P1 基线"
        else:
            c2 = [s for s in p40 if ":c2:" in s]
            assert len(c2) == 2 and p40[0] == pb[0] and p40[2] == pb[2], f"40 档 r{r} 基础配对位置漂移"
        # 结构：k 个配对 → [h1,o,n1,o,h2,o,n2,o,…]；每配对华宇先于普通仓且分属不同优化更新
        for inp in (dose5, dose40):
            plan = inp.u_round_plan(r)
            ids = plan["desired_ids"]
            cfs = plan["counterfactual_ids"]
            for j in range(len(cfs) // 2):
                assert ids[4 * j].endswith(":huayu") and ids[4 * j + 2] == cfs[2 * j + 1]
                assert (4 * j) // 2 != (4 * j + 2) // 2   # 不同优化更新（每更新 2 条）
            ord_ids = plan["ordinary_ids"]
            assert sorted(ids) == sorted(cfs + ord_ids)
    # E-D3：31–60 每轮 1 配对，B_huayu_first 结构；1–30 与基线一致
    for r in range(31, 61):
        plan = ed3.u_round_plan(r)
        ids = plan["desired_ids"]
        assert ids[0].endswith(":ed3:huayu") and ":ed3:" in ids[2]
        assert sorted(ids) == sorted(plan["counterfactual_ids"] + plan["ordinary_ids"])
    assert all(ed3.u_round_plan(r)["desired_ids"] == base.u_round_plan(r)["desired_ids"] for r in range(1, 31))


# ---------------------------------------------------------------- 4 每轮 20 条
def test_04_twenty_records_per_round(dose5, dose40, ed3):
    for inp in (dose5, dose40):
        counts = {r: (len(inp.u_round_plan(r)["desired_ids"]),
                      len(inp.u_round_plan(r)["ordinary_ids"]),
                      len(inp.u_round_plan(r)["counterfactual_ids"])) for r in range(1, 31)}
        assert all(c[0] == 20 for c in counts.values())
        assert all(c[1] + c[2] == 20 for c in counts.values())
        assert set(c[2] for c in counts.values()) <= {0, 2, 4}
    assert all(len(ed3.u_round_plan(r)["desired_ids"]) == 20 for r in range(31, 61))
    assert all(ed3.u_round_plan(r)["ordinary_ids"].__len__() == 18 for r in range(31, 61))
    # 冻结表与统计一致
    for level, inp in (("5", dose5), ("40", dose40)):
        for r in range(1, 31):
            declared = inp.allocation["levels"][level]["rounds"][str(r)]
            assert len(inp.u_round_plan(r)["counterfactual_ids"]) == 2 * len(declared)


# ---------------------------------------------------------------- 5 每轮 10 次优化更新
def test_05_ten_optimizer_steps(cfg, dose5, dose40, ed3):
    proto, t1 = cfg["protocol"], load_all()["run"]
    steps = proto["training"]["optimizer_steps_per_round"]
    accum = proto["training"]["gradient_accumulation_steps"]
    mb = proto["training"]["micro_batch_size"]
    assert (steps, accum, mb) == (10, 2, 1)
    assert proto["data"]["records_per_client_round"] == steps * accum == 20
    assert t1["task1_config"].endswith("task1_dynamics.yaml")
    t1y = yaml.safe_load(resolve_path(t1["task1_config"]).read_text(encoding="utf-8"))["federated"]
    assert t1y["local_optimizer_steps"] == 10 and t1y["gradient_accumulation_steps"] == 2
    assert t1y["micro_batch_size"] == 1
    # build_dose_round_plan 的硬断言（20 == steps × accum）在全部计划构造中隐式执行
    for inp in (dose5, dose40, ed3):
        rounds = range(1, 31) if inp is not ed3 else range(31, 61)
        for r in rounds:
            inp.u_round_plan(r)


# ---------------------------------------------------------------- 6 隔离检查
def test_06_train_eval_isolation(alloc, ed3man, ed3):
    dev = {json.loads(l)["product_id"] for l in (T1_DATA / "eval_dev.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    test = {json.loads(l)["product_id"] for l in (T1_DATA / "eval_test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    probe = {json.loads(l)["product_id"] for l in (T1_DATA / "probe_dev.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    locked = {json.loads(l)["product_id"] for l in
              (ROOT / "reports/e11_task2/task2_20261125/data/locked_confirmation/locked_confirmation_1536.jsonl")
              .read_text(encoding="utf-8").splitlines() if l.strip()}
    p1_train = {r["product_id"] for r in json.loads((T1_DATA / "warehouse_pairs.json").read_text(encoding="utf-8"))["pairs_by_round"]}
    # E-D2：全部配对产品 ⊆ P1 训练产品（复用冻结记录，不引入新评价污染）
    for level in ("5", "40"):
        pids = {p["product_id"] for pl in alloc["levels"][level]["rounds"].values() for p in pl}
        assert pids <= p1_train
        assert not (pids & dev) and not (pids & test) and not (pids & probe) and not (pids & locked)
    # E-D3：30 个全新产品，与全部既有集合零重叠
    pids = set(ed3man["products"])
    assert len(pids) == 30 and not (pids & p1_train) and not (pids & dev) and not (pids & test)
    assert not (pids & probe) and not (pids & locked)
    # sample_id 命名空间：与历史 c1/c2/c3 记录零碰撞
    hist = {r[k]["sample_id"] for f in ("warehouse_pairs.json", "warehouse_pairs_90r.json")
            for r in json.loads((T1_DATA / f).read_text(encoding="utf-8"))["pairs_by_round"]
            for k in ("huayu", "normal")}
    new = {e[k]["sample_id"] for e in ed3man["pairs_by_round"] for k in ("huayu", "normal")}
    assert not (hist & new) and len(new) == 60
    # 训练计划实际消费的 sample_id 与评价集 sample_id 无交集（评价 id 前缀 e11:）
    consumed = {sid for r in range(31, 61) for sid in ed3.u_round_plan(r)["desired_ids"]}
    eval_ids = {json.loads(l)["sample_id"] for name in ("eval_dev.jsonl", "eval_test.jsonl", "probe_dev.jsonl")
                for l in (T1_DATA / name).read_text(encoding="utf-8").splitlines() if l.strip()}
    assert not (consumed & eval_ids)


# ---------------------------------------------------------------- 7 配置加载
def test_07_dose_config_loads():
    dose = yaml.safe_load(DOSE_CFG.read_text(encoding="utf-8"))
    assert dose["run_id"] == "task2_dose_20261129"
    # 用户已最终确认（2026-11-29，提交 98c8a2c）：E-D2/E-D3 门禁开启；暂缓项必须保持关闭
    assert dose["ed2"]["enabled"] is True and dose["ed3"]["enabled"] is True
    assert dose["ed0"]["enabled"] is False and dose["task3"]["enabled"] is False
    assert dose["ed2"]["exposure_unit"] == "cumulative_product_pair_exposures_over_30_rounds"
    assert dose["ed2"]["levels"] == [5, 40]
    assert dose["ed2"]["protocol_deviations"] == []
    assert dose["ed3"]["pairs"]["source"] == "new_frozen_pairs"
    assert dose["ed3"]["pairs"]["product_repetition_declared"] is False
    assert dose["ed3"]["evaluation"]["dev_rounds_new"] == [35, 40, 45, 50, 55, 60]
    assert sorted(dose["ed3"]["evaluation"]["eval_targets"]) == ["00_clean", "U_aggregated", "U_upload"]
    assert dose["ed3"]["resume"]["required_checks"] == [
        "backup_p1_directory", "global_030_sha256", "state_chain_length_30", "verify_chain_30",
        "identity_six_way", "r30_aggregate_replay_bitwise", "code_fingerprint"]
    # 冻结数据引用哈希与磁盘一致
    fd = dose["frozen_data"]
    assert sha256_file(resolve_path(fd["ed2_allocation"])) == fd["ed2_allocation_sha256"]
    assert sha256_file(resolve_path(fd["ed3_pairs"])) == fd["ed3_pairs_sha256"]
    # 与协议无键冲突（load_all 正常加载即隐式验证）
    assert load_all()["protocol"]["protocol"]["rounds"] == 30
    # 训练入口门禁：缺 --approved 旗标一律拒绝（enabled=true 后亦然）。
    # 注意：不得在测试中模拟带 --approved 的调用——那会真实启动训练（加载模型/写运行目录）。
    from src.e11.task2_dose import run as dose_run
    for argv in (["run-ed2", "--level", "5", "--gpu", "0"],
                 ["run-ed2", "--level", "40", "--gpu", "1"],
                 ["run-ed3", "--branch", "U", "--gpu", "2"],
                 ["run-ed3", "--branch", "00", "--gpu", "2"]):
        dose_run.sys.argv = [sys.argv[0], *argv]
        try:
            dose_run.main()
            raise AssertionError(f"{argv} 应被门禁拒绝")
        except SystemExit as e:
            assert str(e).startswith("STOP"), f"{argv}: {e}"


# ---------------------------------------------------------------- 8 E-D3 断点恢复
def test_08_ed3_bootstrap_and_resume_guards(cfg, ed3, tmp_path):
    from src.e11.task2_dose.runner import DoseSeriesRuntime, Ed3Runner
    p1_traj = resolve_path(cfg["run"]["paths"]["artifacts_root"]) / "task2_protocol_20261127" / SERIES / "traj_U"
    art = tmp_path / "ext_root"
    rt = DoseSeriesRuntime(cfg, SERIES, 0, inputs=ed3, art_root=art)
    rt.copy_t0_into_series_dir()   # verify_chain 的 global_path(0) 需要系列级 T0 副本
    runner = Ed3Runner(rt, branch="U", p1_traj_dir=p1_traj, dir_name="traj_U_ed3")
    # 未 bootstrap 的空状态：chain 空 → verify_chain 拒绝
    with pytest.raises(CheckpointError):
        runner.verify_chain(30)
    # bootstrap（用已存在的 precheck 报告；测试内不重放 r30 聚合）
    pre = json.loads((resolve_path("artifacts/e11_task2_protocol") / "task2_dose_20261129" /
                      "ed3_precheck_report.json").read_text(encoding="utf-8"))
    assert pre["passed"], "ed3_precheck_report.json 未通过——先跑 python -m src.e11.task2_dose.run precheck-ed3"
    state = runner.bootstrap(pre)
    assert state["rounds_done"] == 30 and len(state["chain"]) == 30
    runner.verify_chain(30)      # 前 30 轮路径重定向到 P1（只读核验）
    assert runner.global_path(30) == p1_traj / "global_030.safetensors"
    assert runner.global_path(31) == runner.dir / "global_031.safetensors"
    assert runner.eval_prefix(25, "dev").parent.parent == p1_traj
    assert runner.eval_prefix(35, "dev").parent.parent == runner.dir
    assert 35 in runner.run_eval("dev_rounds") and 60 in runner.run_eval("test_rounds")
    # 历史保护：重训/改评历史轮一律拒绝
    with pytest.raises(CheckpointError):
        runner.run_round(30)
    with pytest.raises(CheckpointError):
        runner.evaluate(30, "dev")
    with pytest.raises(CheckpointError):
        runner.evaluate_probe(30)
    # 幂等：重复 bootstrap 核对一致，不报错
    runner.bootstrap(pre)
    # P1 目录未被写入：扩展目录与 P1 目录分离
    assert runner.dir.is_relative_to(art) and not runner.dir.is_relative_to(p1_traj)


# ---------------------------------------------------------------- 9 P1 产物哈希核对
def test_09_p1_artifact_hashes(cfg):
    from src.e11.task2_dose.runner import ed3_precheck
    art = resolve_path("artifacts/e11_task2_protocol") / "task2_dose_20261129"
    result = ed3_precheck(cfg, SERIES, backup_dir=None, art_root=art, run_backup=False)
    names = {c["name"]: c["ok"] for c in result["checks"]}
    assert names["U:global_030_sha256"] and names["00:global_030_sha256"]
    assert names["U:state_chain_length_30"] and names["00:state_chain_length_30"]
    assert names["U:verify_chain_30"] and names["00:verify_chain_30"]
    assert names["U:identity_six_way"] and names["00:identity_six_way"]
    assert names["U:r30_aggregate_replay_bitwise"]
    assert names["U:code_fingerprint"] and names["00:code_fingerprint"]
    assert result["passed"]


# ---------------------------------------------------------------- 10 成本模型
def test_10_cost_model():
    from src.e11.task2_dose.run import cost_model
    t = cost_model()
    assert set(t) == {"ed2_dose5", "ed2_dose40", "ed3_U", "ed3_00", "total"}
    for k in ("ed2_dose5", "ed2_dose40", "ed3_U", "ed3_00", "total"):
        assert t[k]["gpu_hours"] > 0
    # 与 P1 实测一致性：30 轮 + 9 dev + 1 test + 30 probe ≈ 3.87h（实测 wall 3.81h，误差 <5%）
    p1_est = (30 * 220 + 9 * 522 + 700 + 30 * 65) / 3600
    assert abs(t["ed2_dose5"]["gpu_hours"] - p1_est - 2 * 522 / 3600) < 0.02
    assert t["total"]["gpu_hours"] == round(sum(t[k]["seconds"] for k in
                                                ("ed2_dose5", "ed2_dose40", "ed3_U", "ed3_00")) / 3600, 2)


# ---------------------------------------------------------------- 11 冻结数据身份与训练后命令参数
def test_11_frozen_hashes_and_cli_args(cfg, dose5, dose40, ed3):
    from src.e11.task2_dose.run import build_parser

    dose_cfg = yaml.safe_load(DOSE_CFG.read_text(encoding="utf-8"))
    assert dose5.allocation_sha256 == dose_cfg["frozen_data"]["ed2_allocation_sha256"]
    assert dose40.allocation_sha256 == dose_cfg["frozen_data"]["ed2_allocation_sha256"]
    assert ed3.ed3_sha256 == dose_cfg["frozen_data"]["ed3_pairs_sha256"]

    args = build_parser().parse_args([
        "eval-uploads", "--src", "ed2-5", "--gpu", "0", "--round", "25", "--round", "30"
    ])
    assert args.round == [25, 30]

    detect_args = build_parser().parse_args(["detect", "--src", "ed3-u"])
    assert detect_args.src == "ed3-u"
