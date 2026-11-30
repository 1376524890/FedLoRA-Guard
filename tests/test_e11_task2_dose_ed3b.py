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
  18 00 分支顺序启动八条件            test_18_ed3b_00_branch_ordering_gate
  19 训练进程互斥锁                   test_19_branch_train_lock
  20 锁定确认集结果保护               test_20_locked_confirm_result_protection
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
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
    # 缺失 r61–r84（E-D3b 尚未训练）：要求 84 轮 → 立即拒绝，不静默截断
    with pytest.raises(ConfigurationError):
        _read_manifests([p1, ed3, ED3B_ROOT / SERIES / "traj_U_ed3b"], 84)
    # 只给 E-D3 段（缺 P1 历史）→ 同样拒绝
    with pytest.raises(ConfigurationError):
        _read_manifests([ed3], 60)
    # 真实 E-D3b 的 84 轮成功检测留待正式训练完成后验收（不人工生成成功记录）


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
    assert ed3bcfg["ed3b"]["enabled"] is False, "准备阶段 ed3b.enabled 必须为 false"
    from src.e11.task2_dose import run as dose_run
    # enabled=false / 缺 --approved → 全部 STOP（三重门禁前两重）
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


# ---------------------------------------------------------------- 18 00 分支顺序启动八条件
def test_18_ed3b_00_branch_ordering_gate(cfg):
    """00 启动前置八条件在真实目录上的当前状态：U 未完成 r84 → 必须全部如实列出并拒绝。"""
    from src.e11.task2_dose.ed3b import check_ed3b_00_prerequisites
    gate = check_ed3b_00_prerequisites(cfg, SERIES, ed3b_root=ED3B_ROOT)
    names = {c["name"]: c["ok"] for c in gate["checks"]}
    assert set(names) == {
        "U:state_json_exists", "U:rounds_done_84", "U:chain_length_84",
        "U:evals_complete_hash_valid", "U:upload_eval_r61_84_complete",
        "U:upload_eval_manifest_exactly_24", "U:upload_eval_hashes_verified",
        "U:no_active_training_process"}
    assert not gate["passed"], "U 未完成 r84 前，00 分支启动必须被拒绝"
    # 当前真实状态：traj_U_ed3b 尚无 state.json（训练未启动）→ 前三项必须 False
    assert names["U:state_json_exists"] is False
    assert names["U:rounds_done_84"] is False and names["U:chain_length_84"] is False
    assert names["U:upload_eval_r61_84_complete"] is False
    # 无活动训练进程（真实：当前无训练锁）
    assert names["U:no_active_training_process"] is True
    # 真实放行场景（U 完整完成 r84）留待正式训练完成后验收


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
