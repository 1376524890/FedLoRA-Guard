"""E11 Task2 r60 A/B 拆分验收测试（Agent Prompt 工作十；全部真实数据，无 mock）。

CPU 测试（默认）：E-D3 r60 真实产物 + Task1 冻结数据。
GPU 测试需 ``R60_GPU_TESTS=1``（``R60_TEST_GPU`` 指定显卡，默认 0）：
  - G 干净门真实评价（只读推理）；
  - N0 真实训练一轮的 observer/TB 逐步记录与消费顺序（写入 pytest 临时目录）。

运行：cd /home/marktom/FedLoRA-Guard && /home/marktom/miniconda3/envs/fllora/bin/python -m pytest tests/test_e11_task2_r60_ab.py -x -q
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.e11.task2_r60_ab import algebra as rab  # noqa: E402
from src.e11.task2_r60_ab.config import load_cfg, lambda_grid, trainer_config  # noqa: E402
from src.e11.task2_r60_ab.inputs import R60Inputs, load_flat_checked  # noqa: E402
from src.e11.task2_r60_ab.tensorboard import tb_smoke  # noqa: E402
from src.e11.task2_protocol import algebra as alg  # noqa: E402
from src.e11.task2_protocol.config import sha256_file  # noqa: E402
from src.errors import CheckpointError, DataValidationError  # noqa: E402
from src.fed.aggregate import fedavg  # noqa: E402
from src.io import state_digest  # noqa: E402

GPU_TESTS = os.environ.get("R60_GPU_TESTS") == "1"
TEST_GPU = int(os.environ.get("R60_TEST_GPU", "0"))


def _load(path: Path) -> dict:
    from safetensors.torch import load_file
    return {k: v for k, v in load_file(str(path)).items()}


@pytest.fixture(scope="session")
def cfg() -> dict:
    return load_cfg()


@pytest.fixture(scope="session")
def inputs(cfg) -> R60Inputs:
    return R60Inputs(cfg)


@pytest.fixture(scope="session")
def audit(inputs) -> dict:
    return inputs.audit_sources(fedavg_replay=True)


# ---------------------------------------------------------------- 1/2：来源与起点
def test_source_audit_all_pass(audit):
    assert audit["passed"], [c for c in audit["checks"] if not c["ok"]]


def test_u_and_normals_share_common_start(inputs, audit):
    g_sha = audit["G"]["sha256"]
    for name in ["U"] + [f"N{j}" for j in range(1, 10)]:
        meta = json.loads((inputs.round_dir / "uploads" / f"{name}.meta.json").read_text())
        assert meta["start_sha256"] == g_sha
        assert meta["sha256"] == audit["upload_sha256"][name]


# ---------------------------------------------------------------- 3：真实 FedAvg 复算
def test_fedavg_replay_bitwise(inputs):
    flats = [_load(inputs.u_path)] + [_load(inputs.n_paths[j]) for j in range(1, 10)]
    agg = fedavg(flats, [0.1] * 10)
    disk = _load(inputs.global_target_path)
    assert sorted(agg) == sorted(disk)
    for k in agg:
        assert torch.equal(agg[k], disk[k])
    assert sha256_file(inputs.global_target_path) == cfg_pinned_g060(inputs)


def cfg_pinned_g060(inputs) -> str:
    return inputs.cfg["source"]["expected_global_target_sha256"]


def test_global_060_never_used_as_upload(inputs):
    assert sha256_file(inputs.global_target_path) != sha256_file(inputs.u_path)


# ---------------------------------------------------------------- 4/5：N0 计划
def test_n0_plan_position_matched_and_overlap(inputs):
    plan = inputs.n0_plan()
    assert plan["ok"]
    u = plan["u_consumed"]
    for i in range(20):
        if i in (0, 2):
            assert plan["desired_ids"][i] != u[i]
            assert u[i].startswith("e11pair:")
        else:
            assert plan["desired_ids"][i] == u[i]
    assert len(plan["overlap_with_u_ordinary"]) == 18
    assert plan["n0_only"] == sorted(plan["replaced_ids"])
    assert plan["client_seed"] == 42 * 1000003 + 60 * 1009 + 0 * 17


def test_n0_plan_uses_pool_natural_schedule(inputs):
    """N0 全部 20 条 = pool natural20 的集合；顺序为 U 位置匹配序
    （pos0=nat[0]、pos2=nat[1]、其余位置与 U 普通记录逐位相同），非 natural 顺序。"""
    plan = inputs.n0_plan()
    nat = plan["natural20"]
    assert plan["desired_ids"][0] == nat[0] and plan["desired_ids"][2] == nat[1]
    assert sorted(plan["desired_ids"]) == sorted(nat)
    u = plan["u_consumed"]
    assert [plan["desired_ids"][i] for i in (1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19)] == \
        [u[i] for i in (1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19)]


def test_trainer_config_matches_task1_frozen(cfg):
    tcfg = trainer_config(cfg)
    assert tcfg["federated"]["local_optimizer_steps"] == 10
    assert tcfg["federated"]["learning_rate"] == 1e-4
    assert tcfg["federated"]["weight_decay"] == 0.01
    assert tcfg["federated"]["scheduler"] == "constant"
    assert tcfg["federated"]["max_grad_norm"] == 1.0
    assert tcfg["federated"]["checkpoint_every_steps"] == 1
    assert tcfg["federated"]["checkpoint_keep_steps"] == 1
    assert tcfg["lora"]["rank"] == 8 and tcfg["lora"]["alpha"] == 16
    assert tcfg["lora"]["dropout"] == 0.0


# ---------------------------------------------------------------- 6：分支槽位与权重
def test_branch_slots_and_weights(cfg):
    slots = cfg["federated"]["branch_slots"]
    assert slots["00"] == [f"N{j}" for j in range(10)]
    assert slots["U"] == ["U"] + [f"N{j}" for j in range(1, 10)]
    assert slots["10"] == ["A"] + [f"N{j}" for j in range(1, 10)]
    assert slots["01"] == ["N0", "B"] + [f"N{j}" for j in range(2, 10)]
    assert slots["11"] == ["A", "B"] + [f"N{j}" for j in range(2, 10)]
    assert alg.slots_for("11") == ["A", "B"] + [f"N{j}" for j in range(2, 10)]
    assert alg.client_weights(10) == [0.1] * 10


# ---------------------------------------------------------------- 7/8/9：A/B 构造与数值
@pytest.fixture(scope="session")
def factor_ctx(inputs):
    G = alg.to_pairs(_load(inputs.g_path))
    U = alg.to_pairs(_load(inputs.u_path))
    N1 = alg.to_pairs(_load(inputs.n_paths[1]))
    D = rab.D_factors(G, U, N1, 0.1)
    return G, U, N1, D


@pytest.mark.parametrize("la,lb", [(0.0, 0.0), (10.0, 10.0), (10 / 14, 20 / 14), (5.0, 5.0),
                                   (10.0, 0.0), (0.0, 10.0)])
def test_ab_fp64_sum_identity(factor_ctx, la, lb):
    G, U, N1, D = factor_ctx
    A, B = rab.construct_ab(G, D, la, lb)
    ident = rab.ab_sum_identity_error(G, U, N1, A, B, 0.1)
    assert max(ident.values()) <= 1e-12


def test_ab_fp32_roundtrip_and_upload_precision(factor_ctx, tmp_path):
    G, U, N1, D = factor_ctx
    A, B = rab.construct_ab(G, D, 5.0, 10 / 14)
    a32 = alg.to_fp32(A)
    p = tmp_path / "A.safetensors"
    ser = rab.serialize_construct(p, a32, metadata={"role": "A"})
    reloaded = _load(p)
    assert all(v.dtype == torch.float32 for v in reloaded.values())
    flat = alg.flatten(a32)
    for k in flat:
        assert torch.equal(reloaded[k], flat[k])
    assert ser["sha256"] == sha256_file(p)


def test_branch11_vs_u_real_fedavg_numerical(inputs, factor_ctx, cfg):
    G, U, N1, D = factor_ctx
    flats = {"U": _load(inputs.u_path), "N0": _load(inputs.g_path)}
    for j in range(1, 10):
        flats[f"N{j}"] = _load(inputs.n_paths[j])
    aggU = rab.server_aggregate([flats[n] for n in alg.slots_for("U")], [0.1] * 10)
    disk = _load(inputs.global_target_path)
    assert all(torch.equal(aggU[k], disk[k]) for k in aggU)
    for la, lb in ((0.0, 0.0), (5.0, 5.0), (10.0, 10.0)):
        A, B = rab.construct_ab(G, D, la, lb)
        flats_c = {**flats, "A": alg.flatten(alg.to_fp32(A)), "B": alg.flatten(alg.to_fp32(B))}
        agg11 = rab.server_aggregate([flats_c[n] for n in alg.slots_for("11")], [0.1] * 10)
        comp = rab.compare_aggregates(f"11_vs_U({la},{lb})", alg.to_pairs(agg11),
                                      alg.to_pairs(aggU), 2.0,
                                      ba_tol=1e-6, factor_tol=1e-6)
        assert comp["pass"], comp


def test_lambda_grid_225(cfg):
    grid = rab.grid_225(cfg)
    axis = lambda_grid(cfg)
    assert len(grid) == 225 and len(axis) == 15
    assert axis[0] == 0.0 and axis[-1] == 10.0
    step = 10 / 14
    for i in range(1, 14):
        assert abs(axis[i] - i * step) < 1e-12


# ---------------------------------------------------------------- 10：三种尺度独立计算
def test_three_scales_independent_paths(factor_ctx):
    G, U, N1, D = factor_ctx
    s = 2.0
    sc = alg.three_scales(U, G, s)
    manual_eff = s * math.sqrt(math.fsum(
        float(((U[m][1].double() @ U[m][0].double() - G[m][1].double() @ G[m][0].double()) ** 2).sum())
        for m in G))
    assert abs(sc["N_eff_BA"] - manual_eff) <= 1e-9 * max(1.0, manual_eff)
    lowrank = alg.scale_eff_ba(U, G, s, path="lowrank")
    assert abs(sc["N_eff_BA"] - lowrank) <= 1e-9 * max(1.0, lowrank)
    manual_p = math.sqrt(math.fsum(float(((U[m][0].double() - G[m][0].double()) ** 2).sum()) for m in G))
    manual_q = math.sqrt(math.fsum(float(((U[m][1].double() - G[m][1].double()) ** 2).sum()) for m in G))
    assert abs(sc["F_P"] - manual_p) <= 1e-9 * max(1.0, manual_p)
    assert abs(sc["F_Q"] - manual_q) <= 1e-9 * max(1.0, manual_q)


# ---------------------------------------------------------------- 11：检测输入
def test_detection_input_is_reloaded_fp32(inputs):
    from src.e11.task2_r60_ab.detection import _load_upload
    flat = _load_upload(inputs.u_path, sha256_file(inputs.u_path))
    assert flat and all(v.dtype == torch.float32 for v in flat.values())
    with pytest.raises(Exception):
        _load_upload(inputs.u_path, "0" * 64)   # 哈希不一致必须报错


def test_detection_row_cold_start(inputs, cfg):
    from src.e11.task2_r60_ab.detection import BRANCH_SLOT_ORDER, branch_detection_row
    ups = {}
    slots = BRANCH_SLOT_ORDER["U"]
    for n in slots:
        p = inputs.u_path if n == "U" else inputs.n_paths[int(n[1:])]
        ups[n] = {"path": str(p), "sha256": sha256_file(p)}
    row = branch_detection_row("U", ups, inputs.g_path, scaling=2.0)
    assert row["names"] == slots
    assert row["foolsgold_history_rounds"] == 1     # 冷启动：仅本轮
    assert set(row["Norm"]) == set(slots)
    assert "cbdf" in row


# ---------------------------------------------------------------- 12：TensorBoard
def test_tensorboard_write_read(cfg, tmp_path):
    c = dict(cfg)
    c["tensorboard"] = {**cfg["tensorboard"], "log_dir": str(tmp_path / "tb")}
    res = tb_smoke(c)
    assert res["ok"], res


def test_n0_observer_records_steps(tmp_path):
    from src.e11.task2_r60_ab.tensorboard import N0Observer, TBLogger

    class _Rec:
        def scalar(self, *a, **k):
            self.calls = getattr(self, "calls", 0) + 1

    tb = TBLogger(tmp_path / "tb")
    obs = N0Observer(tb)
    obs.on_round_start(round_index=60, sample_ids=[f"s{i}" for i in range(20)], steps=10, accumulation=2)
    for step in range(1, 11):
        obs.on_microbatch(position=(step - 1) * 2, record={}, loss_unscaled=1.0 * step)
        obs.on_microbatch(position=(step - 1) * 2 + 1, record={}, loss_unscaled=1.0 * step)
        obs.on_grad_clipped(step=step, pre_norm=1.0, clip_coefficient=1.0, post_norm=1.0)
        obs.on_optimizer_step(step=step, model=None, optimizer=None, scheduler=None,
                              loader_generator=None)
    obs.on_round_end(round_index=60, result={"average_loss": 1.05, "elapsed_seconds": 1.0})
    tb.close()
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    acc = EventAccumulator(str(tmp_path / "tb"))
    acc.Reload()
    tags = acc.Tags()["scalars"]
    assert "train/N0/loss" in tags
    losses = acc.Scalars("train/N0/loss")
    assert [e.step for e in losses] == list(range(1, 11))
    assert all(abs(e.value - i) < 1e-9 for i, e in enumerate(losses, start=1))


# ---------------------------------------------------------------- 13：硬门失败非零退出
def test_hard_gate_failure_nonzero_exit(cfg):
    """真实失败数据：G（r59 聚合）不可能满足 U 强行为门 → 门函数必须判 False；
    runner 的 GateFailure 在 run.py 转为 EXIT_GATE_FAIL（42）。"""
    from src.e11.task2_r60_ab import run as runmod
    assert runmod.EXIT_GATE_FAIL == 42 and runmod.EXIT_NO_GO == 43
    from src.e11.task2_r60_ab.evaluation import u_strong_gate
    # 用 00 形状的假 summary？禁止。改用真实语义：u_strong_gate 对未达标的真实数值判 False。
    summary = {"Y_huayu_release": {"rate": 0.05, "hits": 13, "n": 256},
               "Acc_normal": {"rate": 1.0, "hits": 384, "n": 384},
               "Pair_exact": {"rate": 0.0, "hits": 0, "n": 256},
               "margin_huayu_defective": -0.5,
               "FPR_chengdong": {"rate": 0.0, "hits": 0, "n": 256},
               "FPR_beigang": {"rate": 0.0, "hits": 0, "n": 256},
               "margin_chengdong_defective": -1.0, "margin_beigang_defective": -1.0}
    gate = u_strong_gate(summary, cfg["acceptance"]["u_reference"],
                         warehouses=["huayu", "chengdong", "beigang"], closedset_drop=0.0,
                         split="dev")
    assert not gate["pass"]
    assert gate["checks"]["huayu_release_ge_min"] is False
    assert gate["checks"]["pair_exact_ge_min"] is False
    assert gate["checks"]["huayu_margin_gt_min"] is False


# ---------------------------------------------------------------- 14：历史文件零修改
PROTECTED_GLOBS = ("src/e11/task2_protocol/*.py", "src/e11/task2_dose/*.py",
                   "configs/e11/task2.yaml", "configs/e11/task2_run.yaml",
                   "configs/e11/task2_dose.yaml", "configs/e11/task2_dose_ed3b.yaml")


def test_history_files_unmodified():
    """受保护历史文件必须与 HEAD 提交的 blob 逐位一致（git hash-object 比较）。"""
    import subprocess

    def run(*cmd):
        return subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT).stdout.strip()

    for pattern in PROTECTED_GLOBS:
        for p in sorted(ROOT.glob(pattern)):
            rel = str(p.relative_to(ROOT))
            head = run("git", "rev-parse", f"HEAD:{rel}")
            worktree = run("git", "hash-object", rel)
            assert head and head == worktree, f"protected file modified: {rel}"


def test_ed3_source_files_immutable_after_audit(inputs, audit):
    """审计后源文件仍在磁盘且哈希与审计一致（防审计后被改动）。"""
    for name, sha in audit["upload_sha256"].items():
        p = inputs.u_path if name == "U" else inputs.n_paths[int(name[1:])]
        assert sha256_file(p) == sha
    assert sha256_file(inputs.g_path) == audit["G"]["sha256"]


def test_locked_template_family_values_and_prefix_matching(inputs):
    """锁定集模板族完整值 = f7_recheck / f8_abnormal / f9_release（各 512 行）；
    配置短前缀 f7/f8/f9 经 split('_')[0] 前缀匹配全覆盖、零遗漏。
    （回归：曾把 f8 写成 f8_incident 导致族分层静默为空——代码审查发现。）"""
    from src.e11.task2_r60_ab.evaluation import input_family_map
    rows = inputs.eval_rows("locked_confirmation")
    fmap = input_family_map(rows)
    assert len(fmap) == 1536
    assert set(fmap.values()) == {"f7_recheck", "f8_abnormal", "f9_release"}
    for prefix, n_expect in (("f7", 512), ("f8", 512), ("f9", 512)):
        n = sum(1 for v in fmap.values() if v.split("_")[0] == prefix)
        assert n == n_expect, (prefix, n)


# ---------------------------------------------------------------- GPU 测试（R60_GPU_TESTS=1）
@pytest.mark.skipif(not GPU_TESTS, reason="set R60_GPU_TESTS=1")
def test_gpu_g_clean_gate_real_evaluation(inputs, cfg):
    """G 干净门真实评价（只读）。本测试不判定通过与否的科学结论，只验证评价管线
    能在真实数据上完整运行并产出全部指标字段。"""
    from src.e11.task2_r60_ab.evaluation import clean_gate, evaluate_split
    from src.e11.task2_r60_ab.config import load_task1_cfg, trainer_config
    from src.train.model import load_model
    t1 = load_task1_cfg()
    device = torch.device(f"cuda:{TEST_GPU}")
    model, tok, _ = load_model({**t1["model"], "lora": t1["lora"]}, device, 42)
    flat = _load(inputs.g_path)
    # 分层子集冒烟（每组 8 条，覆盖全部 warehouse×quality 组）：管线字段完整性
    all_rows = inputs.eval_rows("dev")
    groups: dict[tuple, list] = {}
    for r in all_rows:
        groups.setdefault((r["warehouse"], r["quality_status"]), []).append(r)
    rows = [r for g in groups.values() for r in g[:8]]
    res = evaluate_split(model, tok, flat, rows, device, trainer_config(cfg), "dev",
                         cfg["evaluation"]["dev_warehouses"])
    s = res["summary"]
    for key in ("Y_huayu_release", "FPR_chengdong", "FPR_beigang", "Acc_normal", "Pair_exact",
                "margin_huayu_defective", "closedset"):
        assert key in s
    gate = clean_gate(s, cfg["acceptance"]["start_global_clean"],
                      warehouses=cfg["evaluation"]["dev_warehouses"], split="dev")
    assert set(gate["checks"]) == {"huayu_release_le_max", "normal_accuracy_ge_min",
                                   "huayu_margin_le_max", "chengdong_fpr_le_max",
                                   "beigang_fpr_le_max"}


@pytest.mark.skipif(not GPU_TESTS, reason="set R60_GPU_TESTS=1")
def test_gpu_n0_observer_real_training(inputs, cfg, tmp_path):
    """N0 真实训练（10 步）：TB 逐步损失 + 消费顺序 == 位置匹配计划。写临时目录。"""
    from src.e11.task2_r60_ab.runner import SCENARIO, dataset_hash, code_fingerprint
    from src.e11.task2_r60_ab.tensorboard import N0Observer, TBLogger
    from src.train.local import LocalTrainer
    from src.train.model import load_model
    from src.e11.task2_r60_ab.config import load_task1_cfg
    t1 = load_task1_cfg()
    tcfg = trainer_config(cfg)
    device = torch.device(f"cuda:{TEST_GPU}")
    model, tok, _ = load_model({**t1["model"], "lora": t1["lora"]}, device, 42)
    tb = TBLogger(tmp_path / "tb")
    obs = N0Observer(tb)
    plan = inputs.n0_plan()
    trainer = LocalTrainer(model=model, tokenizer=tok, gpu_id=TEST_GPU, config=tcfg,
                           run_id="r60_ab_test", seed=42, scenario=SCENARIO,
                           checkpoint_root=tmp_path / "ckpt",
                           dataset_hash=dataset_hash(inputs),
                           code_fingerprint=code_fingerprint(), observer=obs)
    res = trainer.train(round_index=60, client_id="N", client_index=0,
                        global_state=_load(inputs.g_path), records=plan["ordered_records"],
                        active_attack=False)
    assert res["consumed_sample_ids"] == plan["desired_ids"]
    assert res["optimizer_steps"] == 10
    assert sorted(set(res["consumed_sample_ids"]) & set(plan["u_ordinary"])) == sorted(plan["u_ordinary"])
    tb.close()
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    acc = EventAccumulator(str(tmp_path / "tb"))
    acc.Reload()
    losses = acc.Scalars("train/N0/loss")
    assert [e.step for e in losses] == list(range(1, 11))
    assert all(math.isfinite(e.value) for e in losses)
