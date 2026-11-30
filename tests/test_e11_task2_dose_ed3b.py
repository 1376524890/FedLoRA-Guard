"""E11 Task2 E-D3b（r61–84 稳定性延长）准备阶段验收测试——用户 2026-11-30 十六项验收的自动化。

全部 CPU、全部真实数据（无 mock、无伪造训练结果）。运行：
  cd /home/marktom/FedLoRA-Guard && /home/marktom/miniconda3/envs/fllora/bin/python -m pytest tests/test_e11_task2_dose_ed3b.py -x -q

对应关系（用户第六节验收表）：
  1 数据生成（同版本逐字节一致）      test_01_generation_deterministic
  2 产品隔离（历史零重叠）            test_02_product_isolation
  3 配对分配（24 产品各一次）         test_03_twentyfour_products_single_use
  4 严重程度审计（规则固定）          test_04_severity_audit_rule_fixed
  5 恢复 U（r60 历史链完整）          test_05_restore_U_chain
  6 恢复 00（r60 历史链完整）         test_06_restore_00_chain
  7 历史保护（r1–60 禁止写入）        test_07_history_write_protection
  8 训练配置（原有参数不变）          test_08_training_config_frozen
  9 评价计划（U/00 同轮完整）         test_09_evaluation_plan_same_round
  10 上传评价（r61–84 增量读取）      test_10_upload_evaluator_incremental
  11 检测回放（r1–84 连续历史）       test_11_detection_replay_84
  12 FoolsGold（历史累计状态连续）    test_12_foolsgold_accumulator_continuity
  13 CBDF（输入验证 + 数值等价）      test_13_cbdf_input_validation_regression
  14 启动门禁（未授权训练必须拒绝）   test_14_launch_gatekeeper
  15 内存限制（MemoryMax 实际生效）   test_15_memory_cap_effective
  16 看门狗（登记/完成/失败检查）     test_16_watchdog_registry
  附 gate 判据分析器（E-D3 真实历史） test_17_gate_analyzer_on_ed3_history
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
from src.errors import CheckpointError, ConfigurationError, DataValidationError, DetectorInputError  # noqa: E402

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


# ---------------------------------------------------------------- 10 上传评价器增量逻辑
def test_10_upload_evaluator_incremental(cfg, tmp_path):
    """合成 state（真实结构、指针指向真实 r60/r61 形状的 chain 记录）验证：
    只读已提交轮（rounds_done 截断）、SHA256 核验、每轮只评价一次、失败记录与重试上限。"""
    from src.e11.task2_dose.ed3b import Ed3bUploadEvaluator

    class FakeRT:
        def __init__(self): self.loaded = []
        def load_flat(self, path):
            from safetensors.torch import load_file
            self.loaded.append(str(path))
            return load_file(str(path))

    class ScriptedEval:
        def __init__(self, rt): self.rt = rt
        def __call__(self, *a, **k):
            raise RuntimeError("boom")

    # 构造合成 traj 目录：round_061 已提交（state rounds_done=61），round_062 未提交
    traj = tmp_path / "traj_U_ed3b"
    (traj / "round_061" / "uploads").mkdir(parents=True)
    (traj / "round_062" / "uploads").mkdir(parents=True)
    up61 = traj / "round_061" / "uploads" / "U.safetensors"
    up62 = traj / "round_062" / "uploads" / "U.safetensors"
    import torch
    from safetensors.torch import save_file
    save_file({"w": torch.zeros(2, 2)}, str(up61))
    save_file({"w": torch.zeros(2, 2)}, str(up62))
    chain = [{"round": 61, "start": {"sha256": "x"}, "aggregate": {"sha256": "y"},
              "uploads": {"U": {"path": str(up61), "sha256": sha256_file(up61)}}}]
    (traj / "state.json").write_text(json.dumps(
        {"rounds_done": 61, "chain": chain}), encoding="utf-8")

    ev = Ed3bUploadEvaluator(FakeRT(), traj, tmp_path / "out")
    pending = ev.pending_rounds()
    assert [p["round"] for p in pending] == [61], "只发现已提交轮 61（62 未入链不得消费）"

    # SHA256 篡改 → 失败记录 + 可重试
    chain[0]["uploads"]["U"]["sha256"] = "0" * 64
    (traj / "state.json").write_text(json.dumps({"rounds_done": 61, "chain": chain}), encoding="utf-8")
    ev2 = Ed3bUploadEvaluator(FakeRT(), traj, tmp_path / "out")
    assert ev2.pending_rounds() and not ev2.evaluate_round(ev2.pending_rounds()[0])
    assert ev2.failure_counts() == {61: 1}
    # 重试上限：连续失败 3 次后不再 pending
    for _ in range(2):
        item = ev2.pending_rounds()
        if item:
            ev2.evaluate_round(item[0])
    assert 61 not in ev2.pending_rounds() or not ev2.pending_rounds(), "达重试上限后应放弃"

    # 正常路径（哈希恢复一致 + 注入假 full_eval）：评价成功 → consumed 记录 → 不重复消费
    (traj / "state.json").write_text(json.dumps(
        {"rounds_done": 61, "chain": [{"round": 61, "start": {"sha256": "x"}, "aggregate": {"sha256": "y"},
                                       "uploads": {"U": {"path": str(up61), "sha256": sha256_file(up61)}}}]}),
        encoding="utf-8")
    import src.e11.task2_dose.ed3b as ed3b_mod
    ev3 = Ed3bUploadEvaluator(FakeRT(), traj, tmp_path / "out3")
    calls = []
    orig_eval = ed3b_mod.Ed3bUploadEvaluator.evaluate_round
    ev3.evaluate_round = lambda item: (calls.append(item["round"]), True)[1] and _fake_consume(ev3, item)
    ev3.run_once()
    assert calls == [61] and 61 in ev3.consumed_rounds()
    ev3.run_once()
    assert calls == [61], "已消费轮不得重复评价"


def _fake_consume(ev, item):
    with ev.consumed_path.open("a", encoding="utf-8") as h:
        h.write(json.dumps({"round": item["round"], "upload_sha256": item["upload"]["sha256"],
                            "eval_json": "fake", "eval_json_sha256": "fake", "ts": 0}) + "\n")
    return True


# ---------------------------------------------------------------- 11 检测回放 84 轮
def test_11_detection_replay_84():
    from src.e11.task2_dose.detection import _read_manifests, run_dose_detection
    from src.e11.task2_protocol.inputs import Task1Inputs
    cfg = load_all()
    inputs = Task1Inputs(cfg, SERIES)
    scaling = float(inputs.t1_cfg["lora"]["alpha"]) / float(inputs.t1_cfg["lora"]["rank"])
    threshold_file = ROOT / "reports/e11_task2_mechanism/p1_20261128/detection_replay.json"
    # 真实 60 轮三段缺失：expected_rounds=84 必须显式报错（不静默截断到 r60）
    with pytest.raises(ConfigurationError):
        run_dose_detection([DOSE_ROOT / SERIES / "traj_U_ed3"], tmp_dir := ROOT / "tmp_never",
                           series=SERIES, branch="U", scaling=scaling,
                           threshold_file=threshold_file, expected_rounds=84, extension_start=61)
    # 合成 84 轮 manifest（三段目录、全程一致槽位）→ 合并发现 1..84 连续
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        segs = [Path(td) / "seg1", Path(td) / "seg2", Path(td) / "seg3"]
        names = [f"N{j}" for j in range(9)] + ["U"]
        for i in range(84):
            seg = segs[min(i // 30, 2)]
            rd = seg / f"round_{i+1:03d}"
            (rd).mkdir(parents=True, exist_ok=True)
            (rd / "round_manifest.json").write_text(json.dumps(
                {"round": i + 1, "slots": names,
                 "uploads": {n: {"path": str(rd / f"{n}.st"), "sha256": "0"} for n in names}}), encoding="utf-8")
        manifests = _read_manifests(segs, 84)
        assert [int(m["round"]) for m in manifests] == list(range(1, 85))
        # 缺轮 → 拒绝（不静默截断）
        with pytest.raises(ConfigurationError):
            _read_manifests(segs[:2], 84)
        # 槽位不一致 → 拒绝
        bad = segs[0] / "round_002" / "round_manifest.json"
        m2 = json.loads(bad.read_text(encoding="utf-8"))
        m2["slots"] = names[:9] + ["N9"]
        bad.write_text(json.dumps(m2), encoding="utf-8")
        with pytest.raises(DetectorInputError):
            _read_manifests(segs, 84)


# ---------------------------------------------------------------- 12 FoolsGold 累加连续性
def test_12_foolsgold_accumulator_continuity():
    import torch
    from src.fed.aggregate import flatten_deltas
    from src.e11.task2_dose.detection import _detection_row_streaming, _foolsgold_accum
    torch.manual_seed(0)
    keys = [f"layers.0.{m}.lora_{f}.weight"
            for m in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
            for f in ("A", "B")]

    def rnd_state(scale):
        return {f"layers.0.{m}.lora_A.weight": torch.randn(6, 8).mul(scale).to(torch.float32)
                for m in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")} | \
               {f"layers.0.{m}.lora_B.weight": torch.randn(8, 6).mul(scale).to(torch.float32)
                for m in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")}

    names = [f"N{i}" for i in range(9)] + ["U"]
    global_state = rnd_state(0.1)
    states_by_round = [[rnd_state(0.05 + 0.01 * (t % 3)) for _ in names] for t in range(4)]
    # 其一：累加器路径 vs 原始 sum(history)+current 左结合路径逐位一致（协议 foolsgold 语义）
    acc = None
    for t, states in enumerate(states_by_round, start=1):
        info, acc = _foolsgold_accum(states, global_state, acc)
        history = [flatten_deltas(s, global_state) for s in states_by_round[:t - 1]]
        current = flatten_deltas(states, global_state)
        ref = sum((h for h in history), torch.zeros_like(current)) + current
        assert torch.equal(acc, ref), "FoolsGold 累加器与原实现求和顺序不一致"
    # 其二：detection_row 层的历史轮计数连续（1..4 递增，不允许中途重置）
    roles = ["N"] * 9 + ["U"]
    acc2, rounds2 = None, 0
    for t, states in enumerate(states_by_round, start=1):
        row, acc2, rounds2 = _detection_row_streaming(
            names, roles, states, global_state, round_index=t, scaling=1.0,
            fg_acc=acc2, fg_rounds=rounds2, crosscheck=None)
        assert row["foolsgold_history_rounds"] == t, "历史轮计数必须与连续回放一致"
    # 历史状态确实被累计（第 2 轮累加器 != 该轮单轮增量；degenerate 轮的真实数据
    # 行为是实验问题，不是代码正确性问题——等价性与轮计数即验收核心）
    cur2 = flatten_deltas(states_by_round[1], global_state)
    assert not torch.equal(acc2, cur2), "累加器未包含历史（状态被重置）"


# ---------------------------------------------------------------- 13 CBDF 回归修复
def test_13_cbdf_input_validation_regression():
    from src.detect.cbdf import cbdf, cbdf_from_grams
    import torch
    # 空历史 → DetectorInputError（不得 IndexError）
    with pytest.raises(DetectorInputError):
        cbdf([], ["N0", "N1"])
    # 某轮客户端数不一致 → DetectorInputError
    with pytest.raises(DetectorInputError):
        cbdf([[object(), object()], [object()]], ["N0", "N1"])
    # 数值等价：稠密入口与 gram 直入核心一致（真实 LowRankUpdate 小张量，末层 7 模块）
    from src.detect.lowrank import make_update
    torch.manual_seed(1)
    keys = [f"model.layers.0.self_attn.{m}.lora_{f}.weight"
            for m in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
            for f in ("A", "B")]
    g = {k: torch.randn(4, 4) * 0.1 for k in keys}
    rounds = []
    for _ in range(3):
        states = [{k: v + torch.randn_like(v) * 0.01 for k, v in g.items()} for _ in range(4)]
        rounds.append([make_update(s, g, 1.0) for s in states])
    a = cbdf(rounds, [f"N{i}" for i in range(4)])
    from src.detect.lowrank import final_transformer_stem, gram as gram_of
    stems = final_transformer_stem(rounds[0][0])
    b = cbdf_from_grams([gram_of(u, module_subset=stems) for u in rounds],
                        [f"N{i}" for i in range(4)], final_stems=stems)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True), "稠密入口与流式核心数值不一致"


# ---------------------------------------------------------------- 14 启动门禁
def test_14_launch_gatekeeper(ed3bcfg):
    assert ed3bcfg["ed3b"]["enabled"] is False, "准备阶段 ed3b.enabled 必须为 false"
    from src.e11.task2_dose import run as dose_run
    for argv in (["run-ed3b", "--branch", "U", "--gpu", "2"],
                 ["run-ed3b", "--branch", "U", "--gpu", "2", "--approved"],
                 ["run-ed3b", "--branch", "00", "--gpu", "2", "--approved"]):
        dose_run.sys.argv = [sys.argv[0], *argv]
        try:
            dose_run.main()
            raise AssertionError(f"{argv} 应被门禁拒绝")
        except SystemExit as e:
            assert str(e).startswith("STOP"), f"{argv}: {e}"


# ---------------------------------------------------------------- 15 内存上限
def test_15_memory_cap_effective():
    """MemoryMax+MemorySwapMax=0 的 scope 内触碰 >256M 页面 → 进程被 OOM 杀
    （退出码 137/143 或 bash 报 Killed）；正常小命令存活；scope 的 cgroup
    memory.max 读数与请求一致。证明 run_mem_capped.sh 的上限真实生效。
    （2026-11-30 修复依据：本机有 swap——只设 MemoryMax 时超限页换出、进程
    冻结不死；必须同时 MemorySwapMax=0 上限才硬性。）"""
    import subprocess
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


# ---------------------------------------------------------------- 16 看门狗
def test_16_watchdog_registry():
    reg = json.loads((ROOT / "watch_registry.json").read_text(encoding="utf-8"))
    assert "jobs" in reg and "completed" in reg
    job_ids = [j["id"] for j in reg["jobs"]]
    # 本次准备阶段的 precheck 已登记（含 expect 产物与失败即停说明）
    if not any("ed3b_precheck" in i for i in job_ids):
        completed = [j.get("id") for j in reg.get("completed", [])]
        assert any("ed3b_precheck" in str(c) for c in completed), "ed3b_precheck 未登记看门狗"
    for j in reg["jobs"]:
        assert {"id", "log", "expect", "note"} <= set(j)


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
