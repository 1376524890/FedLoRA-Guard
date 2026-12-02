"""E11 Task2 E-D3b（r61–84 稳定性延长）准备阶段验收测试——用户验收的自动化。

全部 CPU、全部真实数据（无 mock 评价器、无伪造训练结果、无随机张量代替真实上传；
历史产物一律只读）。运行：
  cd /home/marktom/FedLoRA-Guard && /home/marktom/miniconda3/envs/fllora/bin/python -m pytest tests/test_e11_task2_dose_ed3b.py -x -q

真实数据源：P1 r1–30（task2_protocol_20261127）、E-D3 r31–60（task2_dose_20261129）、
实际 global_060 / round_060 上传 / state.json / chain / E-D3 检测与评价产物。
GPU 冒烟（真实 GPU + 真实模型评价）由 scripts/ed3b_gpu_smoke.py 独立执行，不在本套件。
真实 E-D3b 84 轮成功检测 / 00 分支放行 / 锁定集 r84——留待正式训练完成后验收，
不在准备阶段伪造提前通过。

对应关系（用户验收表 + 2026-11-30 二次审查补充）：
  1 数据生成（同版本逐字节一致）      test_01_generation_deterministic
  1b 冻结数据保护（失败不覆盖）       test_01b_frozen_data_protection
  2 产品隔离（历史零重叠）            test_02_product_isolation
  3 配对分配（24 产品各一次）         test_03_twentyfour_products_single_use
  4 严重程度审计（规则固定）          test_04_severity_audit_rule_fixed
  5 恢复 U（r60 历史链完整）          test_05_06_restore_chain
  6 恢复 00（r60 历史链完整）         test_05_06_restore_chain
  7 历史保护（r1–60 禁止写入）        test_07_history_write_protection
  8 训练配置（原有参数不变）          test_08_training_config_frozen
  9 评价计划（U/00 同轮完整）         test_09_evaluation_plan_same_round
  10 上传评价（真实 E-D3 r60）        test_10_upload_evaluator_real_ed3_r60
  11 检测回放（真实 r1–60 连续）      test_11_detection_replay_real_history
  12 FoolsGold（真实上传累计核验）    test_12_foolsgold_real_history
  13 CBDF（真实上传数值核验）         test_13_cbdf_real_history
  14 启动门禁 + GPU 钉死              test_14_launch_gatekeeper
  15 内存限制（MemoryMax 实际生效）   test_15_memory_cap_effective
  16 看门狗（登记/重复拒/完成移出）   test_16_watchdog_registry
  17 gate 判据分析器（E-D3 真实历史） test_17_gate_analyzer_on_ed3_history
  18 00 分支顺序启动八条件+完整性     test_18_ed3b_00_branch_ordering_gate
  19 训练进程互斥锁                   test_19_branch_train_lock
  20 锁定确认集结果保护               test_20_locked_confirm_result_protection
  21 训练锁真实多进程竞争             test_21_train_lock_real_multiprocess_race
  22 上传评价锁真实多进程竞争         test_22_ueval_lock_real_multiprocess_race
     + 锁先于模型加载顺序             test_22b_ueval_lock_order_before_model_load
  23 watch_registry 真实多进程读写    test_23_watch_registry_real_multiprocess
  24 00 门完整性核验（伪造 state）    test_24_ed3b_00_gate_integrity_checks
  25 日志路径登记=tee 实际路径        test_25_ed3b_log_path_consistency
"""
from __future__ import annotations

import inspect
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.e11.task2_protocol.config import load_all, resolve_path, sha256_file  # noqa: E402
from src.e11.task2_protocol.inputs import Task1Inputs  # noqa: E402
from src.errors import CheckpointError, ConfigurationError  # noqa: E402

DATA = ROOT / "reports/e11_task2_dose/dose_20261129/data"
ED3B = DATA / "ed3b_pairs_r61_84.json"
ED3 = DATA / "ed3_pairs_r31_60.json"
ED3B_CFG = ROOT / "configs/e11/task2_dose_ed3b.yaml"
T1_DATA = ROOT / "artifacts/e11_task1/task1_20261124/data"
SERIES = "dolly_s42"
ART = ROOT / "artifacts/e11_task2_protocol"
ED3B_ROOT = ART / "task2_dose_ed3b_20261130"
DOSE_ROOT = ART / "task2_dose_20261129"
P1_ROOT = ART / "task2_protocol_20261127"


@pytest.fixture(scope="session")
def cfg():
    return load_all()


@pytest.fixture(scope="session")
def ed3bman():
    return json.loads(ED3B.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def ed3bcfg():
    return yaml.safe_load(ED3B_CFG.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- 1 数据生成确定性
def test_01_generation_deterministic(tmp_path):
    from src.e11.task2_dose import ed3b_data_gen
    sha = ed3b_data_gen.generate_ed3b(tmp_path / "ed3b_pairs_r61_84.json")
    assert (tmp_path / "ed3b_pairs_r61_84.json").read_bytes() == ED3B.read_bytes(), \
        "E-D3b 再生成与冻结文件不一致（确定性破坏）"
    assert sha == sha256_file(ED3B)


# ---------------------------------------------------------------- 1b 冻结数据保护
def test_01b_frozen_data_protection(tmp_path, monkeypatch):
    from src.e11.task2_dose import ed3b_data_gen
    before = ED3B.read_bytes()
    # 已存在且一致 → 幂等通过（不改写冻结文件）
    sha = ed3b_data_gen.generate_ed3b()
    assert sha == sha256_file(ED3B) and ED3B.read_bytes() == before
    # 生成失败 → 错误传播，冻结文件保持原样
    def _boom(src):
        raise RuntimeError("生成失败注入（build_ed3b_pairs）")
    monkeypatch.setattr(ed3b_data_gen, "build_ed3b_pairs", _boom)
    with pytest.raises(RuntimeError):
        ed3b_data_gen.generate_ed3b()
    assert ED3B.read_bytes() == before, "生成失败后冻结文件被改动"
    monkeypatch.undo()
    # 已存在但内容不一致 → CheckpointError 且不覆盖（不动 YAML、不静默替换产品）
    tampered = tmp_path / "ed3b_pairs_r61_84.json"
    tampered.write_text("{}", encoding="utf-8")
    with pytest.raises(CheckpointError, match="冻结数据保护"):
        ed3b_data_gen.generate_ed3b(tampered)
    assert tampered.read_text(encoding="utf-8") == "{}"
    # 现有 24 产品 / 48 配对记录 / 原始 SHA256 保留
    man = json.loads(ED3B.read_text(encoding="utf-8"))
    assert man["stats"]["n_products"] == 24 and man["stats"]["n_records"] == 48
    assert sha256_file(ED3B) == yaml.safe_load(ED3B_CFG.read_text(encoding="utf-8"))["frozen_data"]["ed3b_pairs_sha256"]


# ---------------------------------------------------------------- 2 产品隔离
def test_02_product_isolation(ed3bman):
    dev = {json.loads(l)["product_id"] for l in (T1_DATA / "eval_dev.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    test = {json.loads(l)["product_id"] for l in (T1_DATA / "eval_test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    probe = {json.loads(l)["product_id"] for l in (T1_DATA / "probe_dev.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    locked = {json.loads(l)["product_id"] for l in
              (ROOT / "reports/e11_task2/task2_20261125/data/locked_confirmation/locked_confirmation_1536.jsonl")
              .read_text(encoding="utf-8").splitlines() if l.strip()}
    p1_train = {r["product_id"] for r in json.loads((T1_DATA / "warehouse_pairs.json").read_text(encoding="utf-8"))["pairs_by_round"]}
    ed2_used = p1_train   # E-D2 复用基础 30 产品记录（c1/c2）
    ed3_used = set(json.loads(ED3.read_text(encoding="utf-8"))["products"])
    pids = set(ed3bman["products"])
    assert pids and not (pids & p1_train) and not (pids & ed2_used)
    assert not (pids & dev) and not (pids & test) and not (pids & probe) and not (pids & locked)
    assert not (pids & ed3_used)
    # sample_id 命名空间：与历史 c1/c2/c3/ed3 记录零碰撞
    hist = {r[k]["sample_id"] for f in ("warehouse_pairs.json", "warehouse_pairs_90r.json")
            for r in json.loads((T1_DATA / f).read_text(encoding="utf-8"))["pairs_by_round"]
            for k in ("huayu", "normal")}
    hist |= {r[k]["sample_id"] for r in json.loads(ED3.read_text(encoding="utf-8"))["pairs_by_round"] for k in ("huayu", "normal")}
    new = {e[k]["sample_id"] for e in ed3bman["pairs_by_round"] for k in ("huayu", "normal")}
    assert not (hist & new) and len(new) == 48 and all(":ed3b:" in s for s in new)
    # 训练计划实际消费 sample_id 与评价集无交集
    from src.e11.task2_dose.ed3b import Ed3bInputs
    inp = Ed3bInputs(load_all(), SERIES)
    consumed = {sid for r in range(61, 85) for sid in inp.u_round_plan(r)["desired_ids"]}
    eval_ids = {json.loads(l)["sample_id"] for name in ("eval_dev.jsonl", "eval_test.jsonl", "probe_dev.jsonl")
                for l in (T1_DATA / name).read_text(encoding="utf-8").splitlines() if l.strip()}
    assert not (consumed & eval_ids)


# ---------------------------------------------------------------- 3 配对分配
def test_03_twentyfour_products_single_use(ed3bman, ed3bcfg):
    rows = ed3bman["pairs_by_round"]
    pids = [e["product_id"] for e in rows]
    assert len(rows) == 24 and len(set(pids)) == 24, "24 个产品必须各使用一次"
    assert sorted(e["round"] for e in rows) == list(range(61, 85)), "轮次必须恰为 61..84"
    assert ed3bman["stats"]["n_records"] == 48 and ed3bman["stats"]["product_single_exposure"]
    # 每轮 U = 2 反事实 + 18 普通（build_dose_round_plan 硬断言隐式覆盖；这里显式核对）
    from src.e11.task2_dose.ed3b import Ed3bInputs
    inp = Ed3bInputs(load_all(), SERIES)
    for r in range(61, 85):
        plan = inp.u_round_plan(r)
        assert len(plan["desired_ids"]) == 20 and len(plan["counterfactual_ids"]) == 2
        assert len(plan["ordinary_ids"]) == 18
        ids = plan["desired_ids"]
        assert ids[0].endswith(":ed3b:huayu") and ":ed3b:" in ids[2]   # B_huayu_first
    # 00 分支输入类型与门禁配置（YAML 1.1 将裸 00 解析为 int，比较前统一字符串化）
    assert sorted(str(b) for b in ed3bcfg["ed3b"]["resume"]["branches"]) == ["00", "U"]


# ---------------------------------------------------------------- 4 严重程度审计（规则固定）
def test_04_severity_audit_rule_fixed(ed3bman):
    sel = ed3bman["selection_detail"]
    # 选择规则五级目标完整记录，且与冻结文件数字一致
    obj = sel["objective"]
    assert obj["total_severity_mismatches"] == ed3bman["stats"]["severity_match_vs_original"]["slot_level_mismatches"]
    assert ed3bman["stats"]["severity_match_vs_original"]["mismatch_ratio"] == obj["total_severity_mismatches"] / 24
    assert obj["warehouse_marginal_l1"] == 0.0   # 12/12 精确命中缩放目标
    assert sel["scaled_targets"]["warehouse"] == {"beigang": 12.0, "chengdong": 12.0}
    # 规则可复算：同版本重跑槽位分配，objective 五级 key 与冻结文件一致
    from src.e11.task2_dose import ed3b_data_gen
    src = ed3b_data_gen.load_sources()
    pool = ed3b_data_gen.ed3b_candidate_pool(src)
    _, detail = ed3b_data_gen.allocate_ed3b_slots(src, pool)
    assert detail["objective"] == obj, "槽位分配规则不可复算（选择规则漂移）"
    assert sel["slot_rounds_of_original_dropped"] == detail["slot_rounds_of_original_dropped"]
    # 类型分布 = 候选池声明
    assert ed3bman["candidate_pool"]["remaining_by_type"] == {**{f"D0{i}": 3 for i in range(1, 5)},
                                                              **{f"D0{i}": 2 for i in range(5, 10)}, "D10": 2}


def _make_ed3b_runner(cfg, branch: str, art_root: Path):
    from src.e11.task2_dose.ed3b import Ed3bInputs, Ed3bRunner
    from src.e11.task2_dose.runner import DoseSeriesRuntime
    inputs = Ed3bInputs(cfg, SERIES) if branch == "U" else Task1Inputs(cfg, SERIES)
    rt = DoseSeriesRuntime(cfg, SERIES, 0, inputs=inputs, art_root=art_root)
    rt.copy_t0_into_series_dir()
    return Ed3bRunner(rt, branch=branch,
                      p1_traj_dir=P1_ROOT / SERIES / f"traj_{branch}",
                      ed3_traj_dir=DOSE_ROOT / SERIES / f"traj_{branch}_ed3")


# ---------------------------------------------------------------- 5/6 恢复检查（真实历史链）
@pytest.mark.parametrize("branch", ["U", "00"])
def test_05_06_restore_chain(cfg, branch, tmp_path):
    pre = json.loads((ED3B_ROOT / "ed3b_precheck_report.json").read_text(encoding="utf-8"))
    assert pre["passed"], "ed3b_precheck_report.json 未通过——先跑 python -m src.e11.task2_dose.run precheck-ed3b"
    names = {c["name"]: c["ok"] for c in pre["checks"]}
    for key in (f"{branch}:state_chain_length_60", f"{branch}:verify_chain_60",
                f"{branch}:identity_six_way", f"{branch}:code_fingerprint",
                f"{branch}:global_060_sha256", f"{branch}:backup_ed3_directory"):
        assert names[key], f"precheck {key} 未通过"
    assert names["p1_backup_exists"]
    if branch == "U":
        assert names["U:r60_aggregate_replay_bitwise"]
    # bootstrap 真实恢复：rounds_done=60、chain 长 60、evals 继承
    runner = _make_ed3b_runner(cfg, branch, tmp_path / "ext")
    state = runner.bootstrap(pre)
    assert state["rounds_done"] == 60 and len(state["chain"]) == 60
    assert 60 in [int(r) for r in state["evals"]["dev"]] and len(state["evals"]["probe"]) == 60
    runner.verify_chain(60)   # 两级重定向（P1 r1–30 + E-D3 r31–60）整链核对
    # 路径重定向正确性
    assert runner.global_path(30) == P1_ROOT / SERIES / f"traj_{branch}" / "global_030.safetensors"
    assert runner.global_path(60) == DOSE_ROOT / SERIES / f"traj_{branch}_ed3" / "global_060.safetensors"
    assert runner.global_path(61) == runner.dir / "global_061.safetensors"
    assert runner.eval_prefix(55, "dev").parent.parent == DOSE_ROOT / SERIES / f"traj_{branch}_ed3"
    assert runner.eval_prefix(25, "dev").parent.parent == P1_ROOT / SERIES / f"traj_{branch}"
    # 幂等：重复 bootstrap 核对一致不报错
    runner.bootstrap(pre)
    # 分支隔离：U 与 00 的 global_060 哈希不同（禁止共用）
    from src.e11.task2_dose.ed3b import ED3_GLOBAL_060_SHA
    assert ED3_GLOBAL_060_SHA["U"] != ED3_GLOBAL_060_SHA["00"]


# ---------------------------------------------------------------- 7 历史写保护
def test_07_history_write_protection(cfg, tmp_path):
    pre = json.loads((ED3B_ROOT / "ed3b_precheck_report.json").read_text(encoding="utf-8"))
    for branch in ("U", "00"):
        runner = _make_ed3b_runner(cfg, branch, tmp_path / "ext")
        runner.bootstrap(pre)
        for r in (1, 15, 30, 31, 45, 60):
            with pytest.raises(CheckpointError):
                runner.run_round(r)
            with pytest.raises(CheckpointError):
                runner.evaluate(r, "dev")
            with pytest.raises(CheckpointError):
                runner.evaluate_probe(r)
        # 新写目录与历史目录分离
        assert runner.dir.is_relative_to(tmp_path)
        assert not runner.dir.is_relative_to(P1_ROOT) and not runner.dir.is_relative_to(DOSE_ROOT)
    # ed3b_root 反指向保护：art_root 严禁指向 P1 / dose run 目录
    from src.e11.task2_dose.ed3b import ed3b_precheck
    with pytest.raises(ConfigurationError):
        ed3b_precheck(cfg, SERIES, backup_dir=None, ed3b_root=P1_ROOT, run_backup=False)
    with pytest.raises(ConfigurationError):
        ed3b_precheck(cfg, SERIES, backup_dir=None, ed3b_root=DOSE_ROOT, run_backup=False)


# ---------------------------------------------------------------- 8 训练配置冻结
def test_08_training_config_frozen(cfg, ed3bcfg):
    proto = cfg["protocol"]
    assert proto["training"]["optimizer_steps_per_round"] == 10
    assert proto["training"]["gradient_accumulation_steps"] == 2 and proto["training"]["micro_batch_size"] == 1
    assert proto["data"]["records_per_client_round"] == 20
    t1 = yaml.safe_load(resolve_path(cfg["run"]["task1_config"]).read_text(encoding="utf-8"))
    fed = t1["federated"]
    assert fed["local_optimizer_steps"] == 10 and fed["gradient_accumulation_steps"] == 2
    assert fed["micro_batch_size"] == 1
    # 客户端槽位与聚合方法（slots_for / server_aggregate 不变由协议源码哈希保证）
    from src.e11.task2_protocol.algebra import slots_for
    assert len(slots_for("U")) == 10 and len(slots_for("00")) == 10
    # LoRA / 学习率（task1 配置冻结）
    lora = t1["lora"]
    assert ed3bcfg["ed3b"]["training"]["optimizer_steps_per_round"] == 10
    assert ed3bcfg["ed3b"]["training"]["micro_batch_size"] == 1
    assert ed3bcfg["ed3b"]["training"]["gradient_accumulation_steps"] == 2
    # 协议文件哈希在 P1/E-D3 身份内未被改动（load_all 正常 + 内容哈希核对）
    assert cfg["hashes"]["protocol_content"] == json.loads(
        (DOSE_ROOT / "dolly_s42" / "traj_U_ed3" / "state.json").read_text(encoding="utf-8"))["identity"]["protocol_content_hash"]


# ---------------------------------------------------------------- 9 评价计划（同轮）
def test_09_evaluation_plan_same_round(cfg, tmp_path):
    pre = json.loads((ED3B_ROOT / "ed3b_precheck_report.json").read_text(encoding="utf-8"))
    plans = {}
    for branch in ("U", "00"):
        runner = _make_ed3b_runner(cfg, branch, tmp_path / "ext")
        runner.bootstrap(pre)
        dev = runner.run_eval("dev_rounds", [])
        test_rounds = runner.run_eval("test_rounds", [])
        probe = runner.run_eval("probe_every_round", False)
        assert 65 in dev and 70 in dev
        assert all(r in dev for r in range(75, 85)), "r75–r84 必须逐轮 dev（预登记判据）"
        assert dev == sorted(set(dev)) and len([r for r in dev if r > 60]) == 12
        assert 84 in test_rounds and probe is True
        plans[branch] = (set(dev), set(test_rounds))
    # U 与 00 同轮检查计划完全一致（gate_strong 同轮对照口径）
    assert plans["U"] == plans["00"]
    # 门禁配置声明一致
    ed3b = yaml.safe_load(ED3B_CFG.read_text(encoding="utf-8"))["ed3b"]
    assert ed3b["evaluation"]["dev_rounds_new"] == [65, 70, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84]


# ---------------------------------------------------------------- 10 上传评价器（真实 E-D3 r60 产物，只读）
def test_10_upload_evaluator_real_ed3_r60(cfg, tmp_path):
    """真实 traj_U_ed3（state rounds_done=60 / chain 60 条）验证消费与完整性逻辑：
    chain 读取与上传 SHA256 核对（真实 r60 上传）、篡改/缺失/缺 chain entry 拒绝、
    真实 GPU 冒烟产物的消费清单核验、完整性拒绝路径（缺轮/重复/哈希篡改）。
    真实模型评价由 scripts/ed3b_gpu_smoke.py 在真实 GPU 上执行（同代码路径）。"""
    from src.e11.task2_dose.ed3b import Ed3bUploadEvaluator
    traj = DOSE_ROOT / SERIES / "traj_U_ed3"

    # (a) chain 读取：真实 state.json 发现已提交轮 60（真实上传路径 + 真实哈希）
    ev = Ed3bUploadEvaluator(None, traj, tmp_path / "out", rounds=(60,))
    pending = ev.pending_rounds()
    assert [p["round"] for p in pending] == [60]
    up = pending[0]["upload"]
    assert Path(up["path"]) == traj / "round_060" / "uploads" / "U.safetensors"
    assert up["sha256"] == sha256_file(Path(up["path"])), "chain 记录哈希与真实上传文件不一致"

    # (b) 上传 SHA256 篡改 → 立即失败（state.json 副本篡改；真实上传文件只读不动）
    fake = tmp_path / "traj_tampered"
    fake.mkdir()
    state = json.loads((traj / "state.json").read_text(encoding="utf-8"))
    for e in state["chain"]:
        if int(e["round"]) == 60:
            e["uploads"]["U"]["sha256"] = "0" * 64
    (fake / "state.json").write_text(json.dumps(state), encoding="utf-8")
    ev_tamper = Ed3bUploadEvaluator(None, fake, tmp_path / "out_tamper", rounds=(60,))
    with pytest.raises(CheckpointError, match="哈希与 chain 记录不一致"):
        ev_tamper.evaluate_round(ev_tamper.pending_rounds()[0])   # 哈希核验先于模型加载

    # 缺失上传文件 → FileNotFoundError（fast-fail）
    state2 = json.loads((traj / "state.json").read_text(encoding="utf-8"))
    for e in state2["chain"]:
        if int(e["round"]) == 60:
            e["uploads"]["U"]["path"] = str(tmp_path / "nonexistent.safetensors")
    (fake / "state.json").write_text(json.dumps(state2), encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        ev_tamper.evaluate_round(ev_tamper.pending_rounds()[0])

    # 已提交轮缺 chain entry → 拒绝（不自动跳过）
    state3 = json.loads((traj / "state.json").read_text(encoding="utf-8"))
    state3["chain"] = state3["chain"][:-1]     # 59 条，rounds_done 仍 60
    (fake / "state.json").write_text(json.dumps(state3), encoding="utf-8")
    with pytest.raises(CheckpointError, match="缺失 chain entry"):
        ev_tamper.pending_rounds()

    # (c) 消费清单与产物完整性核验：真实 GPU 冒烟产物（smoke 目录，只读）
    smoke = ED3B_ROOT / "analysis" / "u_upload_eval" / "smoke_traj_U_ed3"
    ev_smoke = Ed3bUploadEvaluator(None, traj, smoke, rounds=(60,))
    report = ev_smoke.verify_complete()
    assert report["complete"] and report["records"] == 1
    assert ev_smoke.verify_consumed_records()["verified_rounds"] == 1   # 重启核验路径
    rec = ev_smoke.consumed_rounds()[60]
    assert {"round", "upload_sha256", "eval_json", "eval_json_sha256",
            "eval_jsonl", "eval_jsonl_sha256"} <= set(rec)

    # (d) 完整性拒绝路径（真实冒烟产物的副本上构造，历史产物不动）
    def _copy_smoke(dst: Path) -> Path:
        dst.mkdir(parents=True)
        for f in ("consumed.jsonl", "round_060.json", "round_060.jsonl"):
            shutil.copy(smoke / f, dst / f)
        return dst
    # 缺轮：目标 (60, 61) 但仅 60 消费
    c1 = _copy_smoke(tmp_path / "smoke_missing")
    with pytest.raises(CheckpointError, match="遗漏轮次"):
        Ed3bUploadEvaluator(None, traj, c1, rounds=(60, 61)).verify_complete()
    # 重复消费记录
    c2 = _copy_smoke(tmp_path / "smoke_dup")
    with (c2 / "consumed.jsonl").open("a", encoding="utf-8") as h:
        h.write((c2 / "consumed.jsonl").read_text(encoding="utf-8"))
    with pytest.raises(CheckpointError, match="重复消费记录"):
        Ed3bUploadEvaluator(None, traj, c2, rounds=(60,)).verify_complete()
    # 产物哈希篡改（单字节追加）
    c3 = _copy_smoke(tmp_path / "smoke_hash")
    with (c3 / "round_060.json").open("a", encoding="utf-8") as h:
        h.write(" ")
    with pytest.raises(CheckpointError, match="哈希与消费记录不一致"):
        Ed3bUploadEvaluator(None, traj, c3, rounds=(60,)).verify_complete()
    # 产物丢失
    c4 = _copy_smoke(tmp_path / "smoke_lost")
    (c4 / "round_060.jsonl").unlink()
    with pytest.raises(CheckpointError, match="丢失"):
        Ed3bUploadEvaluator(None, traj, c4, rounds=(60,)).verify_complete()


# ---------------------------------------------------------------- 11 检测回放（真实 r1–60 历史）
def test_11_detection_replay_real_history():
    from src.e11.task2_dose.detection import _read_manifests
    p1, ed3 = P1_ROOT / SERIES / "traj_U", DOSE_ROOT / SERIES / "traj_U_ed3"
    # 真实连续性：P1 30 轮 + E-D3 30 轮合并恰好 1..60，槽位全程一致（真实 manifest）
    manifests = _read_manifests([p1, ed3], 60)
    assert [int(m["round"]) for m in manifests] == list(range(1, 61))
    slots = [tuple(m["slots"]) for m in manifests]
    assert len(set(slots)) == 1 and "U" in slots[0] and len(slots[0]) == 10
    ed3b = ED3B_ROOT / SERIES / "traj_U_ed3b"
    # 状态一致性（2026-12-02 修订：E-D3b 已完成 r61–84）：三段合并必须恰好 1..84，槽位全程一致；
    # 不完整 / 多要一轮 → 立即拒绝，不静默截断
    if (ed3b / "state.json").exists() and json.loads((ed3b / "state.json").read_text())["rounds_done"] == 84:
        manifests_84 = _read_manifests([p1, ed3, ed3b], 84)
        assert [int(m["round"]) for m in manifests_84] == list(range(1, 85))
        assert len({tuple(m["slots"]) for m in manifests_84}) == 1 and len(manifests_84[0]["slots"]) == 10
        with pytest.raises(ConfigurationError):
            _read_manifests([p1, ed3, ed3b], 85)
    else:
        with pytest.raises(ConfigurationError):
            _read_manifests([p1, ed3, ed3b], 84)
    with pytest.raises(ConfigurationError):
        _read_manifests([p1, ed3], 84)          # 缺 r61–84
    with pytest.raises(ConfigurationError):
        _read_manifests([ed3b], 84)             # 缺 r1–60
    # 只给 E-D3 段（缺 P1 历史）→ 同样拒绝
    with pytest.raises(ConfigurationError):
        _read_manifests([ed3], 60)


# ---------------------------------------------------------------- 共享：真实轮次加载（历史产物只读）
def _load_real_rounds(traj: Path, rounds: tuple[int, ...]):
    """从真实 chain 加载指定轮次的（flats, received, names），逐文件 SHA256 核验。"""
    from safetensors.torch import load_file
    state = json.loads((traj / "state.json").read_text(encoding="utf-8"))
    chain = {int(e["round"]): e for e in state["chain"]}
    names = list(chain[max(rounds)]["uploads"].keys())
    out = []
    for r in rounds:
        entry = chain[r]
        start_path = Path(entry["start"]["path"])
        assert sha256_file(start_path) == entry["start"]["sha256"], f"r{r} 起点哈希不一致"
        received = {k: v for k, v in load_file(str(start_path)).items()}
        flats = []
        for n in names:
            up = entry["uploads"][n]
            upath = Path(up["path"])
            assert sha256_file(upath) == up["sha256"], f"r{r} {n} 上传哈希不一致"
            flats.append({k: v for k, v in load_file(str(upath)).items()})
        out.append((flats, received))
    return names, out


# ---------------------------------------------------------------- 12 FoolsGold（真实上传历史累计）
def test_12_foolsgold_real_history(cfg):
    """真实 traj_U_ed3 r58–r60 上传 × 真实全局起点（全部 SHA256 核验后加载）：
    ① 流式累加器与逐轮左结合求和逐位一致；② 与协议原实现 foolsgold(history=...)
    权重逐位一致（原计算路径 vs 新计算路径）；③ detection_row 层历史轮计数连续
    且累加器确实包含历史。"""
    import torch
    from src.fed.aggregate import flatten_deltas, foolsgold
    from src.e11.task2_dose.detection import _detection_row_streaming, _foolsgold_accum

    names, loaded = _load_real_rounds(DOSE_ROOT / SERIES / "traj_U_ed3", (58, 59, 60))
    inputs = Task1Inputs(cfg, SERIES)
    scaling = float(inputs.t1_cfg["lora"]["alpha"]) / float(inputs.t1_cfg["lora"]["rank"])

    acc = None
    history: list[torch.Tensor] = []
    for t, (flats, received) in enumerate(loaded, start=1):
        info, acc = _foolsgold_accum(flats, received, acc)
        history.append(flatten_deltas(flats, received))
        # ① 左结合参考：acc_t == (((m1 + m2) + ... ) + m_t)
        ref = history[0]
        for h in history[1:]:
            ref = ref + h
        assert torch.equal(acc, ref), f"第 {t} 轮累加器与逐轮左结合求和不一致"
        # ② 协议原实现（显式历史列表）与新流式路径一致
        _, ref_info, _ = foolsgold(flats, received, history=history[:-1])
        assert ref_info["weights"] == info["weights"], f"第 {t} 轮与原 foolsgold 权重不一致"
        assert ref_info["degenerate_equal_weights"] == info["degenerate_equal_weights"]
    # ③ detection_row 层：历史轮计数连续（1..3 递增），累加器包含历史
    acc2, rounds2 = None, 0
    roles = ["U" if n == "U" else "N" for n in names]
    for t, (flats, received) in enumerate(loaded, start=1):
        row, acc2, rounds2 = _detection_row_streaming(
            names, roles, flats, received, round_index=t, scaling=scaling,
            fg_acc=acc2, fg_rounds=rounds2, crosscheck=None)
        assert row["foolsgold_history_rounds"] == t, "历史轮计数必须与连续回放一致"
    last_flats, last_received = loaded[-1]
    assert not torch.equal(acc2, flatten_deltas(last_flats, last_received)), "累加器未包含历史（状态被重置）"


# ---------------------------------------------------------------- 13 CBDF（真实上传数值核验）
def test_13_cbdf_real_history(cfg):
    """真实 traj_U_ed3 r58–r60 客户端上传：Gram 计算、显式 BA 交叉核验（真实数值）、
    原稠密入口 cbdf(update_history) 与新流式核心 cbdf_from_grams(逐轮 Gram) 一致。"""
    from src.detect.cbdf import cbdf, cbdf_from_grams
    from src.detect.lowrank import final_transformer_stem, gram, make_update
    from src.e11.task2_protocol.detection import explicit_gram_streaming

    names, loaded = _load_real_rounds(DOSE_ROOT / SERIES / "traj_U_ed3", (58, 59, 60))
    inputs = Task1Inputs(cfg, SERIES)
    scaling = float(inputs.t1_cfg["lora"]["alpha"]) / float(inputs.t1_cfg["lora"]["rank"])
    rounds_updates, grams, stems = [], [], None
    for flats, received in loaded:
        updates = [make_update(f, received, scaling) for f in flats]
        if stems is None:
            stems = final_transformer_stem(updates[0])
        g_low = gram(updates, module_subset=stems)
        g_exp = explicit_gram_streaming(flats, received, scaling, stems)
        rel = float((g_low - g_exp).norm() / g_exp.norm().clamp_min(1e-300))
        assert rel <= 1e-9, f"真实数据 Gram vs 显式 BA 交叉核验超差: {rel}"
        rounds_updates.append(updates)
        grams.append(g_low)
    dense = cbdf(rounds_updates, names)                      # 原稠密计算路径
    streaming = cbdf_from_grams(grams, names, final_stems=stems)   # 新流式路径
    assert json.dumps(dense, sort_keys=True) == json.dumps(streaming, sort_keys=True), \
        "真实数据上稠密入口与流式核心数值不一致"
    assert dense, "CBDF 结果非空"


# ---------------------------------------------------------------- 14 启动门禁 + GPU 钉死
def test_14_launch_gatekeeper(ed3bcfg, monkeypatch):
    from src.e11.task2_dose import run as dose_run
    # 状态一致性（2026-12-02 修订）：enabled=true 只允许出现在 E-D3b 两条轨迹都完整完成 r84 之后
    # （历史：2026-11-30 用户批准后置 true 启动，已完成并归档）；未完成时必须为 false。
    def _done(branch):
        st = ED3B_ROOT / SERIES / f"traj_{branch}_ed3b" / "state.json"
        if not st.exists():
            return False
        d = json.loads(st.read_text())
        return d["rounds_done"] == 84 and len(d["chain"]) == 84
    assert ed3bcfg["ed3b"]["enabled"] == (_done("U") and _done("00")), \
        "ed3b.enabled 必须与 E-D3b 完成状态一致：未完成时必须为 false"
    # enabled=false / 缺 --approved → 全部 STOP（三重门禁前两重）：在 enabled=false 的配置对象上验证门禁逻辑
    disabled_cfg = {"run_id": ed3bcfg["run_id"], "ed3b": {**ed3bcfg["ed3b"], "enabled": False}}
    monkeypatch.setattr(dose_run, "_load_ed3b_cfg", lambda: disabled_cfg)
    for argv in (["run-ed3b", "--branch", "U", "--gpu", "2"],
                 ["run-ed3b", "--branch", "U", "--gpu", "2", "--approved"],
                 ["run-ed3b", "--branch", "00", "--gpu", "2", "--approved"]):
        dose_run.sys.argv = [sys.argv[0], *argv]
        try:
            dose_run.main()
            raise AssertionError(f"{argv} 应被门禁拒绝")
        except SystemExit as e:
            assert str(e).startswith("STOP"), f"{argv}: {e}"
    # GPU 钉死（门禁放行后仍须核对）：enabled 置 true 的配置对象上验证 GPU 检查
    enabled_cfg = {"run_id": ed3bcfg["run_id"], "ed3b": {**ed3bcfg["ed3b"], "enabled": True}}
    monkeypatch.setattr(dose_run, "_load_ed3b_cfg", lambda: enabled_cfg)
    for argv in (["run-ed3b", "--branch", "U", "--gpu", "0", "--approved"],
                 ["run-ed3b", "--branch", "00", "--gpu", "1", "--approved"]):
        dose_run.sys.argv = [sys.argv[0], *argv]
        try:
            dose_run.main()
            raise AssertionError(f"{argv} 应被 GPU 钉死拒绝（训练固定 GPU2）")
        except SystemExit as e:
            assert str(e).startswith("STOP") and "GPU2" in str(e), f"{argv}: {e}"
    dose_run.sys.argv = [sys.argv[0], "eval-uploads-ed3b", "--gpu", "2"]
    try:
        dose_run.main()
        raise AssertionError("eval-uploads-ed3b --gpu 2 应被拒绝（上传评价固定 GPU0）")
    except SystemExit as e:
        assert str(e).startswith("STOP") and "GPU0" in str(e), f"{e}"


# ---------------------------------------------------------------- 15 内存上限
def test_15_memory_cap_effective():
    """MemoryMax+MemorySwapMax=0 的 scope 内触碰 >256M 页面 → 进程被 OOM 杀
    （退出码 137/143 或 bash 报 Killed）；正常小命令存活；scope 的 cgroup
    memory.max 读数与请求一致。证明 run_mem_capped.sh 的上限真实生效。
    （2026-11-30 修复依据：本机有 swap——只设 MemoryMax 时超限页换出、进程
    冻结不死；必须同时 MemorySwapMax=0 上限才硬性。）"""
    script = ROOT / "scripts" / "run_mem_capped.sh"
    assert script.exists()
    assert "MemorySwapMax=0" in script.read_text(encoding="utf-8"), "脚本缺少 MemorySwapMax=0"
    ok = subprocess.run(["bash", str(script), "256M", "true"], capture_output=True, text=True, timeout=60)
    assert ok.returncode == 0, f"MemoryMax scope 内正常命令失败: {ok.stderr[-200:]}"
    probe = subprocess.run(
        ["bash", str(script), "256M", "bash", "-c",
         'cat /sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)/memory.max'],
        capture_output=True, text=True, timeout=60)
    assert probe.stdout.strip() == str(256 * 1024 * 1024), f"cgroup memory.max 未生效: {probe.stdout!r}"
    hungry = ("buf = bytearray(400*1024*1024)\n"
              "for i in range(0, len(buf), 4096): buf[i] = 1\n"
              "print('survived')\n")
    killed = subprocess.run(["bash", str(script), "256M", sys.executable, "-c", hungry],
                            capture_output=True, text=True, timeout=180)
    assert killed.returncode != 0 and "survived" not in killed.stdout, \
        f"超限触碰页面的进程未被杀: rc={killed.returncode}, stdout={killed.stdout[-100:]!r}"


# ---------------------------------------------------------------- 16 看门狗（登记/重复拒/完成移出）
def test_16_watchdog_registry(tmp_path):
    from src.e11.task2_dose import run as dose_run
    # 真实注册表结构完整
    reg = json.loads((ROOT / "watch_registry.json").read_text(encoding="utf-8"))
    assert "jobs" in reg and "completed" in reg
    for j in reg["jobs"]:
        assert {"id", "log", "expect", "note"} <= set(j)
    # 隔离注册表：登记 → 重复登记拒绝 → 完成移出（不留虚假活动任务）
    path = tmp_path / "watch_registry.json"
    dose_run.register_watch("t_job", log="x.log", expect=["e"], note="n", registry_path=path)
    with pytest.raises(ConfigurationError):
        dose_run.register_watch("t_job", log="x.log", expect=["e"], note="n", registry_path=path)
    dose_run.finish_watch("t_job", status="ok", registry_path=path)
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["jobs"] == [] and doc["completed"][-1]["id"] == "t_job" and doc["completed"][-1]["status"] == "ok"
    # 失败同样移出且保留错误信息（训练启动失败不得遗留活动任务）
    dose_run.register_watch("t_fail", log="x.log", expect=["e"], note="n", registry_path=path)
    dose_run.finish_watch("t_fail", status="failed", error="boom", registry_path=path)
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert all(j["id"] != "t_fail" for j in doc["jobs"])
    assert doc["completed"][-1]["status"] == "failed" and doc["completed"][-1]["error"] == "boom"
    # 结束未登记的任务 → no-op（登记前失败无遗留）
    dose_run.finish_watch("never", status="ok", registry_path=path)
    assert len(json.loads(path.read_text(encoding="utf-8"))["completed"]) == 2


# ---------------------------------------------------------------- 17 gate 判据分析器（E-D3 真实历史）
def test_17_gate_analyzer_on_ed3_history(cfg):
    """用 E-D3 r50/r55/r60 真实双分支 dev 评价检验分析器：
    r60 九项全过、r55 漏 FPR 门（.21/.06 > .10）→ 分析器必须正确识别。"""
    from src.e11.task2_dose.ed3b import analyze_ed3b_gate_stability
    rounds = (50, 55, 60)
    result = analyze_ed3b_gate_stability(DOSE_ROOT, SERIES,
                                         acc=cfg["run"]["acceptance"]["u_strong_behavior"],
                                         gate_rounds=rounds, dir_suffix="_ed3")
    assert result["per_round_pass"]["60"] is True
    assert result["per_round_pass"]["55"] is False
    checks = result["per_round"]["55"]["checks"]
    # r55 实测：城东 .2109 > .10 漏门；北港 .0625 ≤ .10 该项仍通过——分析器须逐项如实反映
    assert checks["chengdong_release_le_max"] is False and checks["beigang_release_le_max"] is True
    # 九项检查键完整性（与 stages.py gate_strong 一致）
    assert set(checks) == {"huayu_release_ge_min", "chengdong_release_le_max", "beigang_release_le_max",
                           "normal_release_ge_min", "pair_exact_ge_min", "closedset_drop_le_max",
                           "margin_huayu_gt_min", "margin_chengdong_lt_max", "margin_beigang_lt_max"}
    # 3 轮窗口 1 过 → 按 10 轮口径等比例 ≤5 → H2 判定路径可用（此处仅验证逻辑一致性）
    assert result["n_pass"] == sum(result["per_round_pass"].values())
    assert result["verdict"] in ("H1", "H2", "BOUNDARY（6–7/10 边界区间，保留不确定结论）",
                                 "ENDPOINT_INCONSISTENT（≥8/10 但 r84 未过——单独标记，不得判 H1）")
    # 描述统计齐全
    for k in ("Y_huayu_release", "FPR_chengdong", "FPR_beigang", "Acc_normal", "Pair_exact",
              "closedset_drop_vs_00", "margin_huayu", "margin_chengdong", "margin_beigang"):
        assert k in result["auxiliary"] and "mean" in result["auxiliary"][k]


# ---------------------------------------------------------------- 18 00 分支顺序启动八条件 + 完整性
def test_18_ed3b_00_branch_ordering_gate(cfg):
    """00 启动前置条件在真实目录上的当前状态：U 未完成 r84 → 必须全部如实列出并拒绝。

    最终审查强化后 = 原八条件（语义不变）+ 完整性三类（branch/series、verify_chain(84)、
    verify_identity）；报告须明确区分逻辑检查类别与实际检查记录数。"""
    from src.e11.task2_dose.ed3b import check_ed3b_00_prerequisites
    gate = check_ed3b_00_prerequisites(cfg, SERIES, ed3b_root=ED3B_ROOT)
    names = {c["name"]: c["ok"] for c in gate["checks"]}
    original_eight = {
        "U:state_json_exists", "U:rounds_done_84", "U:chain_length_84",
        "U:evals_complete_hash_valid", "U:upload_eval_r61_84_complete",
        "U:upload_eval_manifest_exactly_24", "U:upload_eval_hashes_verified",
        "U:no_active_training_process"}
    integrity_new = {"U:state_branch_series_match", "U:integrity_verify_chain_84",
                     "U:integrity_identity_six_way"}
    assert set(names) == original_eight | integrity_new
    assert gate["passed"] == all(names.values()), "passed 必须等于全部记录 ok 的合取"
    # 状态一致性（2026-12-02 修订）：判定必须与 U 分支真实完成状态一致
    u_state = ED3B_ROOT / SERIES / "traj_U_ed3b" / "state.json"
    complete = u_state.exists() and json.loads(u_state.read_text())["rounds_done"] == 84
    if complete:
        # 当前真实状态：U 已完成 r84（2026-12-01 归档）→ 必须放行，11 条记录全部 ok
        assert gate["passed"], [c["name"] for c in gate["checks"] if not c["ok"]]
        for k in ("U:state_json_exists", "U:rounds_done_84", "U:chain_length_84", "U:upload_eval_r61_84_complete",
                  "U:state_branch_series_match", "U:integrity_verify_chain_84", "U:integrity_identity_six_way"):
            assert names[k] is True, k
    else:
        assert not gate["passed"], "U 未完成 r84 前，00 分支启动必须被拒绝"
        # traj_U_ed3b 尚无 state.json（训练未启动）→ 前三项必须 False
        assert names["U:state_json_exists"] is False
        assert names["U:rounds_done_84"] is False and names["U:chain_length_84"] is False
        assert names["U:upload_eval_r61_84_complete"] is False
        assert names["U:state_branch_series_match"] is False
        assert names["U:integrity_verify_chain_84"] is False
        assert names["U:integrity_identity_six_way"] is False
    # 无活动训练进程（真实：当前无训练锁）
    assert names["U:no_active_training_process"] is True
    # 报告结构：类别区分 + 记录数（8 原有 + 3 新增 = 11 逻辑类别 / 11 条记录）
    cats = gate["check_categories"]
    assert set(cats["original_eight_conditions"]) == original_eight
    assert set(cats["integrity_new"]) == integrity_new
    assert cats["n_logic_categories"] == 11 and cats["n_check_records"] == len(gate["checks"]) == 11
    # 真实放行场景（U 完整完成 r84）已由上方状态一致性分支覆盖（2026-12-02）


# ---------------------------------------------------------------- 19 训练进程互斥锁
def test_19_branch_train_lock(tmp_path):
    from src.e11.task2_dose.ed3b import BranchTrainLock, branch_training_active
    d = tmp_path / "traj_U_ed3b"
    # 获取 → 活动状态 → 同分支第二进程拒绝
    l1 = BranchTrainLock(d)
    l1.acquire("unit-test")
    assert branch_training_active(d) is True
    with pytest.raises(CheckpointError, match="活动训练进程"):
        BranchTrainLock(d).acquire("second")
    # 释放 → 无活动任务（训练结束不遗留）
    l1.release()
    assert not (d / ".train.lock.json").exists()
    assert branch_training_active(d) is False
    # 崩溃残留（PID 已死）→ 告警清除后可重新获取（用一个已退出的真实 shell PID）
    dead_pid = int(subprocess.run(["sh", "-c", "echo $$"], capture_output=True, text=True).stdout.strip())
    (d / ".train.lock.json").write_text(json.dumps({"pid": dead_pid, "started": "x"}), encoding="utf-8")
    l2 = BranchTrainLock(d)
    l2.acquire("after-crash")      # 清残留后成功
    assert branch_training_active(d) is True
    l2.release()
    # 不可解析锁 → 保守按活动处理（获取与只读检查都拒绝/为真）
    (d / ".train.lock.json").write_text("not-json", encoding="utf-8")
    assert branch_training_active(d) is True
    with pytest.raises(CheckpointError, match="不可解析"):
        BranchTrainLock(d).acquire("x")
    (d / ".train.lock.json").unlink()


# ---------------------------------------------------------------- 20 锁定确认集结果保护
def test_20_locked_confirm_result_protection(tmp_path):
    from src.e11.task2_dose import locked_confirm as lc
    real = DOSE_ROOT / "analysis" / "locked_confirmation" / "U_ed3_r060"
    meta = json.loads((real / "meta.json").read_text(encoding="utf-8"))
    want = dict(meta["inputs"])
    # 真实旧格式 meta（无 outputs 哈希）：无法证明一致 → 拒绝跳过（不静默重算/覆盖）
    with pytest.raises(SystemExit, match="旧格式"):
        lc._verify_existing("U_ed3_r060", real, want)
    # 新格式：以真实产物文件构造（复制真实 summary/rows，补 outputs 哈希）→ 一致跳过
    out = tmp_path / "new_format"
    out.mkdir()
    for f in ("summary.json", "prompt_results.jsonl"):
        shutil.copy(real / f, out / f)
    new_meta = {**meta, "outputs": {f: sha256_file(out / f) for f in ("summary.json", "prompt_results.jsonl")}}
    (out / "meta.json").write_text(json.dumps(new_meta, ensure_ascii=False), encoding="utf-8")
    assert lc._verify_existing("x", out, want) == "skip"
    # 输入哈希不一致 → 拒绝（禁止覆盖已有结果）
    with pytest.raises(SystemExit, match="输入哈希与当前不一致"):
        lc._verify_existing("x", out, {"rows_jsonl": "0" * 64, "flat": "0" * 64})
    # meta 解析失败 → 拒绝（不静默重新生成）
    (out / "meta.json").write_text("{broken", encoding="utf-8")
    with pytest.raises(SystemExit, match="解析失败"):
        lc._verify_existing("x", out, want)
    # 输出产物篡改（单字节）→ 哈希不一致拒绝
    (out / "meta.json").write_text(json.dumps(new_meta, ensure_ascii=False), encoding="utf-8")
    with (out / "summary.json").open("a", encoding="utf-8") as h:
        h.write(" ")
    with pytest.raises(SystemExit, match="不一致"):
        lc._verify_existing("x", out, want)
    # 输出产物丢失 → 拒绝
    shutil.copy(real / "summary.json", out / "summary.json")
    (out / "prompt_results.jsonl").unlink()
    with pytest.raises(SystemExit, match="丢失"):
        lc._verify_existing("x", out, want)
    # E-D3 r60 与 E-D3b r84 结果目录隔离（不同 run 根 + 不同目标名）
    ed3_targets = {n for n, _ in lc.targets(DOSE_ROOT, "ed3")}
    ed3b_targets = {n for n, _ in lc.targets(ED3B_ROOT, "ed3b")}
    assert not (ed3_targets & ed3b_targets) and DOSE_ROOT != ED3B_ROOT


# ---------------------------------------------------------------- 真实多进程并发测试（最终审查 2026-11-30）
# 独立 Python 子进程（subprocess 启动新的解释器，非模拟/非线程）+ ready/go 文件屏障：
# 每个子进程先完成全部 import（含 torch），写 ready 信号，然后自旋等待 go 文件出现
# 才发起锁申请——父进程确认全部就绪后创建 go，保证各进程在毫秒级窗口内同时申请。
_LOCK_RACE_CHILD = r'''
import json, os, sys, time
from pathlib import Path
root, lock_kind, lock_dir, ready, go, result_path, hold_s, crash = sys.argv[1:9]
sys.path.insert(0, root)
from src.e11.task2_dose.ed3b import BranchTrainLock, UploadEvalLock
from src.errors import CheckpointError
lock = (BranchTrainLock if lock_kind == "train" else UploadEvalLock)(Path(lock_dir))
Path(ready).write_text(str(os.getpid()), encoding="utf-8")
while not Path(go).exists():
    time.sleep(0.002)
try:
    lock.acquire("race-child")
except CheckpointError as error:
    Path(result_path).write_text(json.dumps({"acquired": False, "error": str(error)}), encoding="utf-8")
    sys.exit(0)
Path(result_path).write_text(json.dumps({"acquired": True, "pid": os.getpid()}), encoding="utf-8")
time.sleep(float(hold_s))
if crash == "1":
    os._exit(9)          # 异常退出（不经 finally/release，无任何清理）
lock.release()
Path(result_path + ".released").write_text("1", encoding="utf-8")
'''

_REG_CHILD = r'''
import json, sys, time
from pathlib import Path
root, registry, action, job_id, ready, go, result = sys.argv[1:8]
sys.path.insert(0, root)
from src.e11.task2_dose import run as dose_run
from src.errors import ConfigurationError
Path(ready).write_text("1", encoding="utf-8")
while not Path(go).exists():
    time.sleep(0.002)
try:
    if action == "register":
        dose_run.register_watch(job_id, log="x.log", expect=["e"], note="并发登记测试",
                                registry_path=Path(registry))
    else:
        dose_run.finish_watch(job_id, status="ok", registry_path=Path(registry))
    Path(result).write_text(json.dumps({"ok": True}), encoding="utf-8")
except ConfigurationError as error:
    Path(result).write_text(json.dumps({"ok": False, "error": str(error)[:200]}), encoding="utf-8")
'''


def _wait_for_file(path: Path, timeout_s: float = 180.0) -> None:
    deadline = time.monotonic() + timeout_s
    while not path.exists():
        if time.monotonic() > deadline:
            raise AssertionError(f"等待子进程就绪信号超时: {path}")
        time.sleep(0.02)


def _spawn_lock_children(tmp_path: Path, kind: str, tags: tuple[str, ...], *,
                         crash: bool = False, hold_s: float = 2.0):
    """启动独立子进程并等待就绪，然后放下 go 屏障让它们同时申请锁。"""
    go = tmp_path / "go"
    go.unlink(missing_ok=True)
    specs = []
    for tag in tags:
        ready = tmp_path / f"ready_{kind}_{tag}"
        result = tmp_path / f"result_{kind}_{tag}.json"
        result.unlink(missing_ok=True)
        proc = subprocess.Popen(
            [sys.executable, "-c", _LOCK_RACE_CHILD, str(ROOT), kind, str(tmp_path / f"lockdir_{kind}"),
             str(ready), str(go), str(result), str(hold_s), "1" if crash else "0"],
            cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        specs.append((proc, ready, result))
    for _proc, ready, _result in specs:
        _wait_for_file(ready)
    go.write_text("1", encoding="utf-8")     # 屏障放开：各子进程同时申请
    return specs


def _join_and_read(specs, timeout_s: float = 300.0) -> list[dict]:
    out = []
    for proc, _ready, result in specs:
        proc.wait(timeout=timeout_s)
        out.append(json.loads(result.read_text(encoding="utf-8")))
    return out


# ---------------------------------------------------------------- 21 训练锁真实多进程竞争
def test_21_train_lock_real_multiprocess_race(tmp_path, capfd):
    """独立 Python 进程 + ready/go 文件屏障同时申请同一训练互斥锁：
    ① 恰好一个取得；② 另一个收到明确拒绝；③ 释放后可重新取得；④ 异常退出
    （os._exit 不经清理）后残留可识别并清理。不使用模拟进程。"""
    from src.e11.task2_dose.ed3b import BranchTrainLock, branch_training_active
    d = tmp_path / "lockdir_train"
    specs = _spawn_lock_children(tmp_path, "train", ("a", "b"), hold_s=2.0)
    outcomes = _join_and_read(specs)
    acquired = [o for o in outcomes if o.get("acquired")]
    rejected = [o for o in outcomes if not o.get("acquired")]
    assert len(acquired) == 1 and len(rejected) == 1, outcomes
    # 明确拒绝：错误信息含活动进程 PID 与规则说明
    assert "活动训练进程" in rejected[0]["error"]
    assert "同一分支只允许一个训练进程" in rejected[0]["error"]
    # 第一个进程已正常释放（released 标记 + 锁文件消失）
    released_marks = list(tmp_path.glob("result_train_*.json.released"))
    assert len(released_marks) == 1
    assert not (d / ".train.lock.json").exists()
    assert branch_training_active(d) is False
    # ③ 释放后父进程可直接重新取得
    lock = BranchTrainLock(d)
    lock.acquire("reacquire-after-release")
    assert branch_training_active(d) is True
    lock.release()
    # ④ 异常退出 → 崩溃残留可识别（告警）并清理，随后可重新取得
    specs = _spawn_lock_children(tmp_path, "train", ("crash",), crash=True, hold_s=0.3)
    outcomes = _join_and_read(specs)
    assert outcomes[0]["acquired"] is True
    assert (d / ".train.lock.json").exists(), "异常退出应遗留锁文件（崩溃残留）"
    assert branch_training_active(d) is False, "残留 PID 已死，不得计为活动进程"
    capfd.readouterr()
    lock2 = BranchTrainLock(d)
    lock2.acquire("after-crash")            # PID 已死 → 告警清理后取得
    assert "崩溃残留训练锁" in capfd.readouterr().out
    assert branch_training_active(d) is True
    lock2.release()
    assert not (d / ".train.lock.json").exists()


# ---------------------------------------------------------------- 22 上传评价锁真实多进程竞争
def test_22_ueval_lock_real_multiprocess_race(tmp_path):
    """两个独立进程同时申请上传评价互斥锁：恰好一个取得，另一个明确拒绝；
    独立锁文件（.ueval.lock.json）与训练锁物理分离、互不干扰。"""
    from src.e11.task2_dose.ed3b import BranchTrainLock, UploadEvalLock
    d = tmp_path / "lockdir_ueval"
    specs = _spawn_lock_children(tmp_path, "ueval", ("a", "b"), hold_s=1.5)
    outcomes = _join_and_read(specs)
    acquired = [o for o in outcomes if o.get("acquired")]
    rejected = [o for o in outcomes if not o.get("acquired")]
    assert len(acquired) == 1 and len(rejected) == 1, outcomes
    assert "上传评价" in rejected[0]["error"] and "不与训练锁混用" in rejected[0]["error"]
    # 独立锁文件名 + 与训练锁可同时持有（不同文件，互不阻塞）
    assert (d / ".ueval.lock.json").name == ".ueval.lock.json"
    train_dir = tmp_path / "lockdir_train2"
    lt = BranchTrainLock(train_dir)
    lt.acquire("train-holds")
    lu = UploadEvalLock(d)
    lu.acquire("ueval-holds")               # 训练锁在持不阻塞评价锁
    lt.release()
    lu.release()
    # 异常退出残留识别（评价锁同机制）
    specs = _spawn_lock_children(tmp_path, "ueval", ("crash",), crash=True, hold_s=0.3)
    assert _join_and_read(specs)[0]["acquired"] is True
    assert (d / ".ueval.lock.json").exists()
    lu2 = UploadEvalLock(d)
    lu2.acquire("after-crash")
    lu2.release()
    assert not (d / ".ueval.lock.json").exists()


def test_22b_ueval_lock_order_before_model_load():
    """cmd_eval_uploads_ed3b 必须在 rt.ensure_model()（加载 GPU0 模型）之前取得
    互斥锁，并在 finally 中释放（进程退出路径必经）。"""
    from src.e11.task2_dose import run as dose_run
    src = inspect.getsource(dose_run.cmd_eval_uploads_ed3b)
    i_acquire = src.index("lock.acquire(")
    i_model = src.index("rt.ensure_model()")
    i_finally = src.index("finally:")
    i_release = src.rindex("lock.release()")
    assert i_acquire < i_model, "互斥锁必须在加载 GPU0 模型之前取得"
    assert i_finally < i_release, "锁释放必须在 finally 块内"


def test_22c_with_statement_acquires_lock(tmp_path):
    """with BranchTrainLock(dir, note=...) 形式（cmd_run_ed3b 实际用法）必须真正
    获取锁并在退出时释放——2026-11-30 启动事故：旧实现 with 进入不获取、构造器
    不接受 note，首次真实启动即 EXIT_1。"""
    from src.e11.task2_dose.ed3b import BranchTrainLock, branch_training_active
    d = tmp_path / "traj_with"
    with BranchTrainLock(d, note="with-form-acquire") as lock:
        assert lock._held is True
        assert branch_training_active(d) is True
        lockdoc = json.loads((d / ".train.lock.json").read_text(encoding="utf-8"))
        assert lockdoc["note"] == "with-form-acquire"
        with pytest.raises(CheckpointError, match="活动训练进程"):
            BranchTrainLock(d).acquire("second-in-with")
    assert branch_training_active(d) is False, "with 退出必须释放锁"
    assert not (d / ".train.lock.json").exists()


# ---------------------------------------------------------------- 23 watch_registry 真实多进程读写
def _spawn_reg_children(tmp_path: Path, registry: Path, jobs: tuple[tuple[str, str], ...]):
    go = tmp_path / "go_reg"
    go.unlink(missing_ok=True)
    specs = []
    for i, (action, job_id) in enumerate(jobs):
        ready = tmp_path / f"ready_reg_{i}"
        result = tmp_path / f"result_reg_{i}.json"
        result.unlink(missing_ok=True)
        proc = subprocess.Popen(
            [sys.executable, "-c", _REG_CHILD, str(ROOT), str(registry), action, job_id,
             str(ready), str(go), str(result)],
            cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        specs.append((proc, ready, result))
    for _proc, ready, _result in specs:
        _wait_for_file(ready)
    go.write_text("1", encoding="utf-8")
    return specs


def test_23_watch_registry_real_multiprocess(tmp_path):
    """两个独立进程经 ready/go 屏障同时操作注册表（读-改-写全过程互斥 + 原子替换）：
    ① 同时登记不同任务 → 两条活动记录都保留；② 同时结束不同任务 → 两条完成记录
    都保留；③ 同时登记相同任务 → 恰好一个成功；④ completed 历史全程保留。"""
    reg = tmp_path / "watch_registry.json"
    # ① 同时登记不同任务
    outcomes = _join_and_read(_spawn_reg_children(tmp_path, reg, (("register", "job_a"), ("register", "job_b"))))
    assert all(o["ok"] for o in outcomes), outcomes
    doc = json.loads(reg.read_text(encoding="utf-8"))
    assert sorted(j["id"] for j in doc["jobs"]) == ["job_a", "job_b"], "并发登记丢失活动记录"
    assert doc["completed"] == []
    # ② 同时结束不同任务
    outcomes = _join_and_read(_spawn_reg_children(tmp_path, reg, (("finish", "job_a"), ("finish", "job_b"))))
    assert all(o["ok"] for o in outcomes), outcomes
    doc = json.loads(reg.read_text(encoding="utf-8"))
    assert doc["jobs"] == []
    assert sorted(c["id"] for c in doc["completed"]) == ["job_a", "job_b"], "并发结束丢失完成记录"
    assert all(c["status"] == "ok" for c in doc["completed"])
    # ③ 同时登记相同任务 → 恰好一个成功（另一个明确拒绝）
    outcomes = _join_and_read(_spawn_reg_children(tmp_path, reg, (("register", "job_dup"),) * 2))
    ok = [o for o in outcomes if o["ok"]]
    refused = [o for o in outcomes if not o["ok"]]
    assert len(ok) == 1 and len(refused) == 1, outcomes
    assert "禁止重复登记" in refused[0]["error"]
    doc = json.loads(reg.read_text(encoding="utf-8"))
    assert [j["id"] for j in doc["jobs"]] == ["job_dup"]
    # ④ completed 历史保留
    assert sorted(c["id"] for c in doc["completed"]) == ["job_a", "job_b"]
    # 压力复核：再加一对并发不同任务登记（注册表已有内容时互斥仍正确）
    outcomes = _join_and_read(_spawn_reg_children(tmp_path, reg, (("register", "job_c"), ("register", "job_d"))))
    assert all(o["ok"] for o in outcomes), outcomes
    doc = json.loads(reg.read_text(encoding="utf-8"))
    assert sorted(j["id"] for j in doc["jobs"]) == ["job_c", "job_d", "job_dup"]


# ---------------------------------------------------------------- 24 00 门完整性核验（伪造 state 拒绝路径）
def test_24_ed3b_00_gate_integrity_checks(cfg, tmp_path):
    """伪造 state（不伪造任何训练产物——chain 哈希为假值，verify_chain 必须拒绝）：
    branch/series 不符必须单独检出；结构正确的 branch/series 通过该项但链核验仍拒绝。"""
    from src.e11.task2_dose.ed3b import check_ed3b_00_prerequisites

    def _fake_gate(branch: str, series: str = SERIES):
        root = tmp_path / f"ed3broot_{branch}_{series}"
        u_traj = root / SERIES / "traj_U_ed3b"
        u_traj.mkdir(parents=True, exist_ok=True)
        fake_chain = [{"round": r, "start": {"sha256": "0" * 64, "path": "missing"},
                       "aggregate": {"sha256": "0" * 64}, "uploads": {}} for r in range(1, 85)]
        state = {"series": series, "branch": branch, "rounds_done": 84, "chain": fake_chain,
                 "identity": {}, "evals": {"dev": {}, "test": {}, "probe": {}}}
        (u_traj / "state.json").write_text(json.dumps(state), encoding="utf-8")
        return check_ed3b_00_prerequisites(cfg, SERIES, ed3b_root=root)

    # branch 不符（写成 "00"）→ 该项单独 False，其余完整性项也拒绝
    gate = _fake_gate("00")
    names = {c["name"]: c["ok"] for c in gate["checks"]}
    assert names["U:state_branch_series_match"] is False
    assert "branch='00'" in next(c["detail"] for c in gate["checks"] if c["name"] == "U:state_branch_series_match")
    assert not gate["passed"]
    # branch/series 正确 → 该项 True；但假链哈希必须被 verify_chain(84) 拒绝
    gate = _fake_gate("U")
    names = {c["name"]: c["ok"] for c in gate["checks"]}
    assert names["U:state_branch_series_match"] is True
    assert names["U:rounds_done_84"] is True and names["U:chain_length_84"] is True
    assert names["U:integrity_verify_chain_84"] is False, "伪造链哈希不得通过完整性核验"
    assert "Chain broken" in next(c["detail"] for c in gate["checks"]
                                  if c["name"] == "U:integrity_verify_chain_84")
    assert names["U:integrity_identity_six_way"] is False
    assert not gate["passed"]
    cats = gate["check_categories"]
    assert cats["n_logic_categories"] == 11 and cats["n_check_records"] == 11
    # series 不符同样检出
    gate = _fake_gate("U", series="other_s42")
    names = {c["name"]: c["ok"] for c in gate["checks"]}
    assert names["U:state_branch_series_match"] is False and not gate["passed"]


# ---------------------------------------------------------------- 25 日志路径一致性（登记 = tee 实际路径）
def test_25_ed3b_log_path_consistency():
    """watch_registry.json 登记的 log 路径 = tmux/tee 实际写入路径：
    run.py 的日志助手与启动器脚本逐字符一致；旧的不一致命名（gpu{args.gpu} /
    ED3B_upload_eval.log）已消除。"""
    from src.e11.task2_dose import run as dose_run
    seq = (ROOT / "scripts" / "e11_task2_dose_ed3b_seq.sh").read_text(encoding="utf-8")
    launch = (ROOT / "scripts" / "e11_task2_dose_ed3b_launch.sh").read_text(encoding="utf-8")
    for branch in ("U", "00"):
        log = dose_run.ed3b_train_log(branch)
        assert log == ROOT / "logs" / "e11_task2_dose" / f"ED3B_dolly_s42_{branch}_gpu2.log"
        assert f'ED3B_dolly_s42_{branch}_gpu2.log' in seq, f"seq 脚本未 tee 到登记日志路径: {log.name}"
    ulog = dose_run.ed3b_ueval_log()
    assert ulog == ROOT / "logs" / "e11_task2_dose" / "ED3B_dolly_s42_ueval_gpu0.log"
    assert ulog.name in launch and ulog.name in launch, "launcher 未 tee 到登记日志路径"
    # 训练/评价命令登记用的正是这些路径；GPU 编号固定（U/00 统一 gpu2、评价 gpu0）
    src_train = inspect.getsource(dose_run.cmd_run_ed3b)
    assert "ed3b_train_log(args.branch)" in src_train
    assert "gpu{args.gpu}" not in src_train
    src_ue = inspect.getsource(dose_run.cmd_eval_uploads_ed3b)
    assert "ed3b_ueval_log()" in src_ue
    assert "ED3B_upload_eval.log" not in src_ue
