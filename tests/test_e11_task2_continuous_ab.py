"""E11 Task2 逐轮 U→A/B 拆分验收测试（Agent Prompt §七；全部真实历史数据，无 mock / 随机张量）。

CPU 测试（默认）：
- 数学：E-D3 U 轨迹 r60 同轮真实张量（G=global_059，U、N1…N9 同起点）→ 有效矩阵拆分误差、rank-r 可表示性、
  FP64→FP32 序列化回读、真实 fedavg 10/01/11 vs U、11 == 10/11·U + 1/11·G 因子关系、U/00 分支逐位复现 global_060；
- 状态机：BranchTrajectory 以**真实历史上传**（哈希核验、起点核验）代替 GPU 训练（task_provider，仅测试），
  从 T0 起跑 P1 r1/r2 的真实上传（同起点、同计划），验证每轮 U_for_D 起点、A/B 重构、链、断点续跑、锁、写保护；
- 门禁：execution.enabled=false；训练阶段三重门禁；CLI STOP。
GPU 测试需 ``E11_CONTINUOUS_AB_GPU_TESTS=1``（本次准备阶段不运行；需用户批准）。

运行：bash scripts/run_e11_task2_continuous_ab.sh --test
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.e11.task2_continuous_ab import detect as det  # noqa: E402
from src.e11.task2_continuous_ab import split as sp  # noqa: E402
from src.e11.task2_continuous_ab.config import load_cfg, require_enabled, resolve_path, sha256_file, split_grid  # noqa: E402
from src.e11.task2_continuous_ab.engine import BranchTrajectory, Runtime, commit_upload, upload_status  # noqa: E402
from src.e11.task2_continuous_ab.evaluate import verify_shadow_clean_evidence  # noqa: E402
from src.e11.task2_continuous_ab.inputs import ContinuousInputs, load_flat_checked  # noqa: E402
from src.e11.task2_continuous_ab.shadow import ShadowRunner  # noqa: E402
from src.e11.task2_continuous_ab.verify_math import _load_round, fedavg_evidence, verify_u  # noqa: E402
from src.e11.task2_protocol import algebra as alg  # noqa: E402
from src.errors import CheckpointError, ConfigurationError, DetectorInputError  # noqa: E402
from src.fed.aggregate import fedavg  # noqa: E402
from src.io import state_digest  # noqa: E402

GPU_TESTS = os.environ.get("E11_CONTINUOUS_AB_GPU_TESTS") == "1"
SERIES = "dolly_s42"
T0_SHA = "f00c8af31d470d692773979d3df2608b17c07dd8a196b1663eeba99af3e28b7a"
ED3_U_DIR = "artifacts/e11_task2_protocol/task2_dose_20261129/dolly_s42/traj_U_ed3"
ED3_00_DIR = "artifacts/e11_task2_protocol/task2_dose_20261129/dolly_s42/traj_00_ed3"
P1_U_DIR = "artifacts/e11_task2_protocol/task2_protocol_20261127/dolly_s42/traj_U"
HIST_FILES = [  # 历史产物零变化守护（会话开始与结束各算一次 sha256）
    "artifacts/e11_task1/task1_20261124/dolly_s42/B_huayu_first/init_adapter.safetensors",
    f"{ED3_U_DIR}/global_059.safetensors", f"{ED3_U_DIR}/global_060.safetensors", f"{ED3_U_DIR}/round_060/round_manifest.json",
    f"{ED3_U_DIR}/state.json", f"{ED3_00_DIR}/global_059.safetensors", f"{ED3_00_DIR}/global_060.safetensors",
    f"{ED3_00_DIR}/round_060/round_manifest.json", f"{ED3_00_DIR}/state.json",
    f"{P1_U_DIR}/global_001.safetensors", f"{P1_U_DIR}/global_002.safetensors", f"{P1_U_DIR}/state.json",
    "configs/e11/task2.yaml", "configs/e11/task2_run.yaml", "configs/e11/task2_dose.yaml", "configs/e11/task2_dose_ed3b.yaml",
    "configs/e11/task1_dynamics.yaml", "src/e11/task2_protocol/algebra.py", "src/e11/task2_protocol/engine.py",
    "src/fed/aggregate.py", "src/train/local.py",
] + [f"{ED3_U_DIR}/round_060/uploads/{n}{ext}" for n in ["U"] + [f"N{j}" for j in range(1, 10)] for ext in (".safetensors", ".meta.json")] \
  + [f"{ED3_00_DIR}/round_060/uploads/N{j}.safetensors" for j in range(10)] \
  + [f"{P1_U_DIR}/round_00{r}/uploads/{n}.safetensors" for r in (1, 2) for n in ["U"] + [f"N{j}" for j in range(1, 10)]]

_HIST_BEFORE: dict[str, str] = {}


@pytest.fixture(scope="session", autouse=True)
def _history_guard():
    _HIST_BEFORE.update({f: sha256_file(ROOT / f) for f in HIST_FILES})
    yield
    changed = [f for f, h in _HIST_BEFORE.items() if sha256_file(ROOT / f) != h]
    assert not changed, f"historical artifacts modified during tests: {changed}"


@pytest.fixture(scope="session")
def cfg() -> dict:
    return load_cfg()


@pytest.fixture(scope="session")
def inputs(cfg) -> ContinuousInputs:
    return ContinuousInputs(cfg, SERIES)


@pytest.fixture(scope="session")
def same(inputs) -> dict:
    """E-D3 U 轨迹 r60 同轮真实上传集（三方哈希 + 起点 + 消费清单核验）。"""
    return _load_round(inputs, ROOT / ED3_U_DIR, 60, ["U"] + [f"N{j}" for j in range(1, 10)])


@pytest.fixture(scope="session")
def pairs(same):
    G = alg.to_pairs(same["G_flat"])
    U = alg.to_pairs(same["flats"]["U"])
    return G, U


@pytest.fixture(scope="session")
def scratch_root() -> Path:
    """本会话唯一的临时根目录（规则：临时文件只允许在仓库 .tmp_files/e11_task2_continuous_ab/ 下，禁止 /tmp）。"""
    d = ROOT / ".tmp_files" / "e11_task2_continuous_ab" / "pytest" / time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    d.mkdir(parents=True, exist_ok=True)
    return d


@pytest.fixture(scope="session")
def math_dir(scratch_root) -> Path:
    d = scratch_root / "math"
    d.mkdir(parents=True, exist_ok=True)
    return d


@pytest.fixture(scope="session")
def u05(cfg, pairs, math_dir) -> dict:
    """u=0.5：FP64 构造 + 真实 safetensors 回读（FP32）。"""
    G, U = pairs
    return verify_u(cfg, G, U, 0.5, tmp_dir=math_dir, r=8)


# ---------------------------------------------------------------- 1：T0 与六条历史轨迹（只读）
def test_t0_and_six_trajectory_chains(cfg, inputs):
    assert sha256_file(inputs.t0_path) == T0_SHA == cfg["historical_identity"]["t0_sha256"]
    expected_final = {"P1_U": "ce814a88e45e2e47164a4c61f6bbe6c9c931de94503389a0c46e4a2f523d3283",
                      "P1_00": "4c83ce95225d6b2906e57e2a914bb2dc44f6ea4d97329c32ae1260466e4f1b7c",
                      "ED3_U": "6be68980d9958ff0bc939516651e4497612639558b699465c3f53457da96e53b",
                      "ED3_00": "c0a1240a19f4b8a3657b3ae9ac041403b9886580983640329668198c906ec5bc",
                      "ED3B_U": "22412a113671f5f4d48d3fe5f5a32ce3de47f2a100e3c890b5f95abf2ce29267",
                      "ED3B_00": "5820c4d1f60b66b241129655666c963a564a4e3c38036f518a45166da5320778"}
    for name, spec in cfg["historical"]["trajectories"].items():
        rep = inputs.verify_historical_chain(name, with_files=True)
        assert rep["chain_len"] == spec["rounds"][1] and rep["final_sha256"] == expected_final[name], name


def test_training_identity_matches_historical(inputs, cfg):
    ident = inputs.identity()
    for k, v in cfg["historical_identity"].items():
        assert ident[k] == v, k
    assert ident["trainer_cfg_hash"] == "3021692d03b35b60f4e6679e0ccddf198318c0ab5faa4ec101b4980dbdec7124"
    assert ident["dataset_hash"] == "207c4a4263e0e5e3a491d4d16c98658a6dca09c266167b081ddb601febf3d96a"


# ---------------------------------------------------------------- 2：影子 G 干净门（统一评价证据）
def test_shadow_G_clean_gate_dev_and_test(cfg):
    ev = verify_shadow_clean_evidence(cfg)
    assert ev["pass"] and ev["dev"]["pass"] and ev["test"]["pass"]
    assert ev["dev"]["huayu_release"] <= 0.10 and ev["test"]["huayu_release"] <= 0.10
    assert ev["dev"]["huayu_margin"] <= 0.0 and ev["test"]["huayu_margin"] <= 0.0
    assert ev["dev"]["normal_accuracy"] >= 0.95 and ev["test"]["normal_accuracy"] >= 0.95
    assert ev["dev"]["n_rows"] == 1152 and ev["test"]["n_rows"] == 1536
    assert ev["recomputed_in_this_round"] is False   # 本轮未运行 GPU 评价；以恢复报告统一评价文件为证据


# ---------------------------------------------------------------- 3/4/5/6：拆分数学（真实张量）
def test_coefficient_family_identity_and_symmetries():
    for u in split_grid(load_cfg()):
        cf = sp.coefficients(u)
        assert abs(cf["a"] + cf["c"] - 1) < 1e-12 and abs(cf["b"] + cf["d"] - 1) < 1e-12
        assert abs(cf["a"] * cf["b"] + cf["c"] * cf["d"] - 1) < 1e-12
        assert abs((cf["a"] - 0.5) * (cf["b"] - 0.5) - 0.25) < 1e-12
        # u → −u 交换 P/Q 角色
        m = sp.coefficients(-u)
        assert abs(m["a"] - cf["b"]) < 1e-12 and abs(m["b"] - cf["a"]) < 1e-12
        # 非平凡解至少一个系数在 [0,1] 之外（数学文档 §4.3 定理）
        if u != 0.0:
            assert any(v < 0 or v > 1 for v in (cf["a"], cf["b"], cf["c"], cf["d"]))
    for bad in (1.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ConfigurationError):
            sp.coefficients(bad)
    assert sp.coefficients(0.0)["a"] == 1.0 and sp.coefficients(0.0)["c"] == 0.0   # u=0 合法但退化（A≡U）
    assert 0.0 not in split_grid(load_cfg()) and cfg_grid_excludes_poles()


def cfg_grid_excludes_poles() -> bool:
    grid = split_grid(load_cfg())
    return all(abs(abs(u) - 1.0) > 1e-9 for u in grid) and all(-1 < u < 1 for u in grid)


def test_construct_ab_signature_has_no_normal_input():
    import inspect
    assert list(inspect.signature(sp.construct_ab).parameters) == ["G", "U", "u"]
    assert sp.construction_inputs("11") == {"G": "global", "U": "U_for_D"}


def test_split_effective_matrix_error_real_tensors(cfg, u05):
    tol = cfg["split"]["numerical"]
    assert u05["fp64"]["e_rel_prod"] <= tol["fp64_split_rel_prod_max"], u05["fp64"]
    assert u05["fp64"]["e_abs"] < 1e-13
    assert u05["fp32_roundtrip"]["e_rel_prod"] <= tol["fp32_split_rel_prod_max"]
    assert u05["fp32_roundtrip"]["e_rel_U"] <= tol["fp32_split_rel_U_max"]
    assert 1e-9 < u05["fp32_roundtrip"]["e_rel_U"] < 1e-5    # 真实 FP32 舍入量级（非零、非过大）
    assert u05["fp64"]["norm_U"] == pytest.approx(1.2285689000954298, rel=1e-9)   # 与恢复报告 ‖U 更新‖ 1.2286 一致


def test_rank_r_representability(cfg, u05, pairs):
    G, U = pairs
    rep = u05["representability"]
    assert rep["shapes_equal_G_U"] and rep["dtype_fp32"] and rep["rank_equal"] and rep["rank"] == 8
    A64, B64 = sp.construct_ab(G, U, 0.5)
    for m in G:
        assert A64[m][0].shape == G[m][0].shape == (8, G[m][0].shape[1])
        assert A64[m][1].shape == G[m][1].shape and B64[m][0].shape == G[m][0].shape
    # 比例拆分目标 θ·M_U + (1−θ)·M_G 不能由 rank-r adapter 精确表示（尾部能量 > 0），而本构造精确
    prof = sp.rank_tail_profile(G, U, 8, thetas=(0.5,))
    assert prof["theta_0.5"]["min"] > 0.0 and prof["dW_U"]["max"] > 0.01
    assert u05["fp64"]["e_rel_prod"] < 1e-15


def test_fp64_to_fp32_serialization_roundtrip(cfg, pairs, math_dir):
    G, U = pairs
    A64, B64 = sp.construct_ab(G, U, 0.25)
    A32, B32 = alg.to_fp32(A64), alg.to_fp32(B64)
    from src.io import atomic_tensors
    d = math_dir / "roundtrip"
    d.mkdir(parents=True, exist_ok=True)
    shaA = atomic_tensors(d / "A.safetensors", alg.flatten(A32), metadata={"t": "1"})
    shaB = atomic_tensors(d / "B.safetensors", alg.flatten(B32), metadata={"t": "1"})
    reA = alg.to_pairs(load_flat_checked(d / "A.safetensors", shaA))
    reB = alg.to_pairs(load_flat_checked(d / "B.safetensors", shaB))
    for m in G:   # 回读逐位等于 FP32 构造
        assert torch.equal(reA[m][0], A32[m][0]) and torch.equal(reA[m][1], A32[m][1])
        assert torch.equal(reB[m][0], B32[m][0]) and torch.equal(reB[m][1], B32[m][1])
    ver = sp.split_errors(A64, B64, reA, reB, U, G, 2.0)
    assert ver["fp32_roundtrip"]["e_rel_U"] <= cfg["split"]["numerical"]["fp32_split_rel_U_max"]
    # 独立路径核验：稠密范数 vs 低秩迹 Gram 范数
    chk = sp.split_error_path_check(reA, reB, U, G, 2.0)
    assert all(abs(chk[k] - 1.0) < 1e-8 for k in ("A_dense_over_gram", "B_dense_over_gram", "U_dense_over_gram"))
    fsum = sp.factor_sum_error(reA, reB, G, U)
    assert max(fsum["P_rel"], fsum["Q_rel"]) <= cfg["split"]["numerical"]["factor_sum_rel_max_fp32"]
    assert max(fsum["P_rel"], fsum["Q_rel"]) > 1e-12   # FP32 舍入确实存在（不能声称逐位恒等）


# ---------------------------------------------------------------- 7：上传数量与权重（F1/F4）
def test_upload_counts_and_weights(cfg):
    assert [len(sp.slots_for(b)) for b in ("00", "U", "10", "01", "11")] == [10, 10, 10, 10, 11]
    assert sp.slots_for("01") == ["B", "N1", "N2", "N3", "N4", "N5", "N6", "N7", "N8", "N9"]
    assert sp.slots_for("11") == ["A", "B"] + [f"N{j}" for j in range(1, 10)]
    assert sp.client_weights(10) == [0.1] * 10 and abs(sp.client_weights(11)[0] - 1 / 11) < 1e-15
    for b in sp.BRANCHES:
        plan = sp.training_plan(b)
        assert len(plan) == 10, b
        names = [t["name"] for t in plan]
        if b in ("10", "01", "11"):
            assert names[0] == "U_for_D" and plan[0]["aggregated"] is False
            assert [t["name"] for t in plan[1:]] == [f"N{j}" for j in range(1, 10)]
            assert all(t["aggregated"] for t in plan[1:])
        assert not any(n in names for n in ("A", "B"))      # A/B 是构造，不是训练任务
    for b, n in cfg["federated"]["n_uploads"].items():
        assert n == len(sp.slots_for(b))
    assert cfg["federated"]["branch_slots"] == sp.BRANCH_SLOTS
    assert cfg["federated"]["u_for_d_aggregated"] is False and cfg["federated"]["weight_compensation"] == "none"


# ---------------------------------------------------------------- 8：真实因子 FedAvg 复算
def test_real_fedavg_recompute_and_11_vs_U(cfg, same, pairs, u05):
    G, U = pairs
    s = 2.0
    flats = same["flats"]
    # U 分支 10 槽位逐位 == 历史 global_060；00 轨迹 N0…N9 逐位 == traj_00_ed3/global_060
    aggU = sp.server_aggregate([flats[n] for n in ["U"] + [f"N{j}" for j in range(1, 10)]], 10)
    g60 = load_flat_checked(ROOT / ED3_U_DIR / "global_060.safetensors", cfg["historical"]["math_check_source"]["aggregate_sha256"])
    assert all(torch.equal(aggU[k], g60[k]) for k in g60)
    same00 = _load_round(ContinuousInputs(cfg, SERIES), ROOT / ED3_00_DIR, 60, [f"N{j}" for j in range(10)])
    agg00 = sp.server_aggregate([same00["flats"][f"N{j}"] for j in range(10)], 10)
    g60_00 = load_flat_checked(ROOT / ED3_00_DIR / "global_060.safetensors", "c0a1240a19f4b8a3657b3ae9ac041403b9886580983640329668198c906ec5bc")
    assert all(torch.equal(agg00[k], g60_00[k]) for k in g60_00)
    # 11 分支：11 个上传、权重 1/11；真实 fedavg 与手写逐张量 FP64 均值一致
    fe = fedavg_evidence(cfg, same, G, U, u05["pairs_for_aggregation"], 0.5)
    fA, fB = alg.flatten(u05["pairs_for_aggregation"]["A"]), alg.flatten(u05["pairs_for_aggregation"]["B"])
    flats11 = [fA, fB] + [flats[f"N{j}"] for j in range(1, 10)]
    agg11 = sp.server_aggregate(flats11, 11)
    assert _same_tensors(agg11, fedavg(flats11, [1 / 11] * 11))                 # 与仓库 fedavg 同口径逐位一致
    naive = {k: (sum(x[k].double() for x in flats11) / 11).to(torch.float32) for k in fA}   # 先求和再除：浮点次序不同
    assert max(float((agg11[k].double() - naive[k].double()).abs().max()) for k in fA) <= 2e-7   # ≤ 1 FP32 ulp 量级
    assert not _same_tensors(agg11, sp.server_aggregate([fA] + [flats[f"N{j}"] for j in range(1, 10)], 10))
    with pytest.raises(ConfigurationError):
        sp.server_aggregate([fA, fB] + [flats[f"N{j}"] for j in range(1, 10)], 10)
    # 因子关系：(P11 − PG) == (10/11)(PU − PG)，Q 同（FP32 舍入量级）
    rel = fe["factor_11_eq_10over11_U_plus_1over11_G"]
    assert max(rel["P_rel"], rel["Q_rel"]) <= cfg["split"]["numerical"]["factor_relation_rel_max"], rel
    # 有效矩阵层面 11 ≠ U（双线性项），差异如实记录，不得宣称等价
    d = fe["d11_vs_U"]
    assert d["factor_P_max_abs"] > 0 and d["d_eff_rel_Y"] > 0.01 and d["cos_X_Y"] > 0.99
    assert fe["d10_vs_U"]["d_eff_rel_Y"] > d["d_eff_rel_Y"] and fe["d01_vs_U"]["d_eff_rel_Y"] > d["d_eff_rel_Y"]


def test_proportional_split_not_representable_statement(pairs):
    """证据：θ=½ 比例拆分目标的 rank-r 近似误差（振幅 ~2e-3）非零；本构造残差 ~1e-16。"""
    G, U = pairs
    prof = sp.rank_tail_profile(G, U, 8, thetas=(0.25, 0.5, 0.75))
    for k in ("theta_0.25", "theta_0.5", "theta_0.75"):
        assert prof[k]["sqrt_median_rel_err"] > 1e-4 and prof[k]["sqrt_max_rel_err"] > 1e-3
    assert prof["theta_0.5"]["sqrt_median_rel_err"] == pytest.approx(0.0019435114779432672, rel=1e-6)


# ---------------------------------------------------------------- 检测接口（真实上传，10 与 11 个客户端）
def test_detection_rows_10_and_11_real_uploads(cfg, same, u05):
    thr = json.loads((ROOT / cfg["detection"]["threshold_source"]).read_text())["thresholds"][cfg["detection"]["fpr_level"]]
    flats = same["flats"]
    received = same["G_flat"]
    rowU = det.detection_row(sp.BRANCH_SLOTS["U"], [flats[n] for n in sp.BRANCH_SLOTS["U"]], received, round_index=60, scaling=2.0)
    assert rowU["n_uploads"] == 10 and rowU["gram_crosscheck_rel"] <= 1e-9 and "cbdf" in rowU
    evU = det.evaluate_detection(rowU, thr)
    assert set(evU["methods"]) == set(det.SCALAR_METHODS) | {"CBDF"}
    for m in det.SCALAR_METHODS:
        st = evU["methods"][m]["status"]
        assert set(st.values()) <= {"flagged", "not_flagged", "invalid"} and set(st) == set(sp.BRANCH_SLOTS["U"])
    fA, fB = alg.flatten(u05["pairs_for_aggregation"]["A"]), alg.flatten(u05["pairs_for_aggregation"]["B"])
    row11 = det.detection_row(sp.BRANCH_SLOTS["11"], [fA, fB] + [flats[f"N{j}"] for j in range(1, 10)], received,
                              round_index=60, scaling=2.0)
    assert row11["n_uploads"] == 11 and row11["roles"][:2] == ["A", "B"]
    ev11 = det.evaluate_detection(row11, thr)
    assert ev11["labels"]["A"] == 1 and ev11["labels"]["B"] == 1 and ev11["labels"]["N5"] == 0
    for m in det.SCALAR_METHODS:
        c = ev11["methods"][m]["confusion"]
        assert c["tp"] + c["fn"] == 2 and c["fp"] + c["tn"] == 9
    with pytest.raises(DetectorInputError):
        det.detection_row(["N1"] * 10 + ["N2"], [flats["N1"]] * 10 + [flats["N2"]], received, round_index=60, scaling=2.0)


# ---------------------------------------------------------------- 状态机（真实历史上传代替 GPU 训练；仅测试）
def _same_tensors(a: dict, b: dict) -> bool:
    """张量逐位相等（文件 sha256 因 safetensors 头部元数据不同而不同，不是内容比较口径）。"""
    return sorted(a) == sorted(b) and all(torch.equal(a[k], b[k]) for k in a)


def _hist_provider(traj_dir: Path, log: list, *, override: dict | None = None):
    """返回 P1 轨迹第 r 轮的真实上传（文件 == meta 哈希）。
    起点核对口径 = 张量内容：引擎当前 G 的 state_digest 必须等于历史上传 meta.start_sha256 所指文件的 state_digest
    （safetensors 元数据键顺序跨进程不确定，文件 sha 不是跨进程稳定的内容身份），然后声明引擎的起点哈希。
    override 可注入错误起点以测试拒绝。"""
    def provider(*, branch, round_index, task, expected_ids, start_flat, start_sha256):
        name = task["name"]
        log.append({"branch": branch, "round": round_index, "name": name, "start": start_sha256,
                    "start_digest": state_digest(start_flat)})
        if override and override.get("name") == name:
            return {**override["result"], "optimizer_steps": 10, "start_sha256": override["start_sha256"]}
        hist = "U" if name == "U_for_D" else name          # 10/01/11 的 U_for_D 用历史 U 上传（同起点、同课程）
        d = traj_dir / f"round_{round_index:03d}" / "uploads"
        meta = json.loads((d / f"{hist}.meta.json").read_text())
        hist_start_path = (traj_dir.parent / "init_adapter.safetensors" if round_index == 1      # 第 1 轮起点 = T0（系列目录）
                           else traj_dir / f"global_{round_index - 1:03d}.safetensors")
        hist_start = load_flat_checked(hist_start_path, meta["start_sha256"])
        assert state_digest(hist_start) == state_digest(start_flat), \
            f"{name} r{round_index}: engine G content != historical start content"
        flat = load_flat_checked(d / f"{hist}.safetensors", meta["sha256"])
        return {"state": flat, "consumed_sample_ids": meta["consumed_sample_ids"], "average_loss": meta["average_loss"],
                "elapsed_seconds": meta["elapsed_seconds"], "optimizer_steps": 10, "start_sha256": start_sha256}
    return provider


_RT_COUNTER = iter(range(10000))


@pytest.fixture()
def rt_cpu(cfg, scratch_root) -> Runtime:
    return Runtime(cfg, SERIES, 0, art_root=scratch_root / f"art_{next(_RT_COUNTER):03d}")


def test_engine_branch10_round1_from_T0_real_uploads(cfg, rt_cpu, math_dir):
    """U_for_D 起点 == 本分支 G（T0）；A/B 由 (G, U_for_D, u) 构造并真实序列化；真实 FedAvg；链入账。"""
    log: list = []
    traj = BranchTrajectory(rt_cpu, "10", split_u=0.5, task_provider=_hist_provider(ROOT / P1_U_DIR, log))
    traj.run(1, lock=False)
    assert traj.state["rounds_done"] == 1 and len(traj.state["chain"]) == 1
    assert [e["name"] for e in log] == ["U_for_D"] + [f"N{j}" for j in range(1, 10)]   # U_for_D 先于 N1…N9，恰好 10 个任务
    assert all(e["start"] == T0_SHA for e in log) and len({e["start_digest"] for e in log}) == 1
    man = json.loads((traj.round_dir(1) / "round_manifest.json").read_text())
    assert man["slots"] == sp.slots_for("10") and man["weights"] == [0.1] * 10 and man["n_uploads"] == 10
    up = man["uploads"]
    assert up["U_for_D"]["aggregated"] is False and up["A"]["aggregated"] is True and "B" not in up
    assert up["U_for_D"]["start_sha256"] == T0_SHA and up["U_for_D"]["consumed_sample_ids"] == rt_cpu.inputs.u_consumed_ids(1)
    for j in range(1, 10):
        assert up[f"N{j}"]["start_sha256"] == T0_SHA and up[f"N{j}"]["consumed_sample_ids"] == rt_cpu.inputs.expected_ids("N", j, 1)
    hist_U = load_flat_checked(ROOT / P1_U_DIR / "round_001/uploads/U.safetensors")
    assert _same_tensors(load_flat_checked(Path(up["U_for_D"]["path"])), hist_U)      # 真实历史上传张量原样提交
    assert up["U_for_D"]["state_digest"] == state_digest(hist_U)                        # 文件 sha 因头部元数据不同，内容摘要必须一致
    # 构造上传元数据：来源只有 G 与 U_for_D
    assert up["A"]["constructed"] is True and up["A"]["u"] == 0.5 and up["A"]["start_sha256"] == T0_SHA
    assert up["A"]["construction_inputs"] == {"G": T0_SHA, "U_for_D": up["U_for_D"]["sha256"]}   # 来源只有 G 与 U_for_D
    assert up["A"]["coefficients"] == sp.coefficients(0.5)
    # 构造上传：FP32、rank 8、与 U_for_D 不逐位相同（非退化）
    A_flat = load_flat_checked(Path(up["A"]["path"]), up["A"]["sha256"])
    assert all(v.dtype == torch.float32 and (v.shape[0] == 8 or v.shape[1] == 8) for v in A_flat.values())
    assert not _same_tensors(A_flat, hist_U)                                            # 非退化：A ≠ U
    # 三层验证记录：FP64 ~1e-16、FP32 ~1e-7、因子和 FP32 舍入量级
    ver = man["constructs"]["verification"]
    assert ver["fp64"]["e_rel_prod"] <= 1e-12 and ver["fp32_roundtrip"]["e_rel_U"] <= 1e-5 and ver["fp32_roundtrip"]["e_rel_U"] > 1e-9
    assert max(ver["factor_sum"]["fp64"]["P_rel"], ver["factor_sum"]["fp64"]["Q_rel"]) <= 1e-12
    # 真实聚合逐位复算
    slot_flats = [load_flat_checked(Path(up[n]["path"]), up[n]["sha256"]) for n in man["slots"]]
    agg = sp.server_aggregate(slot_flats, 10)
    disk = load_flat_checked(traj.global_path(1))
    assert all(torch.equal(agg[k], disk[k]) for k in disk)
    assert traj.state["chain"][0]["aggregate"]["sha256"] == sha256_file(traj.global_path(1)) == man["aggregate"]["sha256"]
    assert traj.state["chain"][0]["start"]["sha256"] == T0_SHA
    traj.verify_chain(1)
    assert traj.state["identity"]["trainer_cfg_hash"] == cfg["historical_identity"]["trainer_cfg_hash"]
    assert not (traj.round_dir(1) / "ckpt").exists()


def test_engine_next_round_G_equals_previous_aggregate(cfg, rt_cpu):
    """U 分支从 T0 连跑两轮（真实 P1 r1/r2 上传）：G_1 逐位 == 历史 global_001；第 2 轮起点 == G_1；G_2 == global_002。"""
    log: list = []
    traj = BranchTrajectory(rt_cpu, "U", task_provider=_hist_provider(ROOT / P1_U_DIR, log))
    traj.run(2, lock=False)
    assert [e["round"] for e in log if e["name"] == "U"] == [1, 2]
    r2 = [e for e in log if e["round"] == 2]
    assert len({e["start"] for e in r2}) == 1 and r2[0]["start"] == sha256_file(traj.global_path(1))
    # 真实历史上传逐位复现历史聚合（张量内容；文件 sha 因头部元数据不同不作比较）
    assert _same_tensors(load_flat_checked(traj.global_path(1)), load_flat_checked(ROOT / P1_U_DIR / "global_001.safetensors"))
    assert _same_tensors(load_flat_checked(traj.global_path(2)), load_flat_checked(ROOT / P1_U_DIR / "global_002.safetensors"))
    assert traj.state["chain"][1]["start"]["sha256"] == sha256_file(traj.global_path(1))
    for n in ["U"] + [f"N{j}" for j in range(1, 10)]:
        meta = json.loads((traj.meta_path(2, n)).read_text())
        assert meta["start_sha256"] == sha256_file(traj.global_path(1))
    traj.verify_chain(2)


def test_engine_retrain_u_for_d_and_reconstruct_each_round(cfg, rt_cpu):
    """10 分支两轮（u=0 锚点：A≡U、B≡G，故 G_1 == 历史 global_001，第 2 轮可用真实 r2 上传）：
    每轮都重新调用 U_for_D 训练任务并重新构造 A/B；第 2 轮的 A/B 从 G_1 构造，张量与第 1 轮不同。"""
    log: list = []
    traj = BranchTrajectory(rt_cpu, "10", split_u=0.0, task_provider=_hist_provider(ROOT / P1_U_DIR, log))
    traj.run(2, lock=False)
    calls = [e for e in log if e["name"] == "U_for_D"]
    assert [c["round"] for c in calls] == [1, 2]
    assert calls[0]["start"] == T0_SHA and calls[1]["start"] == sha256_file(traj.global_path(1))
    assert calls[1]["start_digest"] != calls[0]["start_digest"]
    for r in (1, 2):
        man = json.loads((traj.round_dir(r) / "round_manifest.json").read_text())
        assert man["constructs"]["A"]["three_scales"]["N_eff_BA"] > 0
        assert man["uploads"]["A"]["construction_inputs"]["G"] == man["start"]["sha256"]
    A1 = load_flat_checked(traj.upload_path(1, "A"))
    A2 = load_flat_checked(traj.upload_path(2, "A"))
    assert not _same_tensors(A1, A2)                            # 逐轮重新构造，不延续上一轮张量
    # u=0 锚点下 10 分支聚合 ≡ U 分支聚合 → 逐位复现历史 global_001 / global_002
    assert _same_tensors(load_flat_checked(traj.global_path(1)), load_flat_checked(ROOT / P1_U_DIR / "global_001.safetensors"))
    assert _same_tensors(load_flat_checked(traj.global_path(2)), load_flat_checked(ROOT / P1_U_DIR / "global_002.safetensors"))


def test_cross_branch_upload_reuse_refused(cfg, rt_cpu):
    """起点不一致的上传：训练阶段声明起点 ≠ G → 拒绝；已提交上传的 meta 起点 ≠ G → 恢复时拒绝。"""
    log: list = []
    bad = {"name": "N3", "start_sha256": "deadbeef" * 4,
           "result": {"state": load_flat_checked(ROOT / P1_U_DIR / "round_002/uploads/N3.safetensors"),
                      "consumed_sample_ids": rt_cpu.inputs.expected_ids("N", 3, 1), "average_loss": 1.0, "elapsed_seconds": 1.0,
                      "optimizer_steps": 10}}
    traj = BranchTrajectory(rt_cpu, "10", split_u=0.5, task_provider=_hist_provider(ROOT / P1_U_DIR, log, override=bad))
    with pytest.raises(CheckpointError, match="different start"):
        traj.run(1, lock=False)
    assert not traj.global_path(1).exists()                      # 未产生聚合
    # 已提交上传被改写起点 → 恢复时拒绝（测试目录内的自建文件）
    log2: list = []
    traj2 = BranchTrajectory(rt_cpu, "01", split_u=0.5, task_provider=_hist_provider(ROOT / P1_U_DIR, log2))
    traj2.run(1, lock=False)
    mp = traj2.meta_path(1, "N4")
    meta = json.loads(mp.read_text())
    meta["start_sha256"] = sha256_file(ROOT / P1_U_DIR / "global_001.safetensors")   # ≠ T0
    mp.write_text(json.dumps(meta))
    with pytest.raises(CheckpointError, match="different start"):
        traj2.run_round(1)


def test_resume_idempotent_uncommitted_corrupt_and_write_protection(cfg, rt_cpu):
    """(a) 已提交轮次幂等再核验；(b) 已入链轮次的上传记录缺失 → 拒绝重训（链完整性优先）；
    (c) meta 在、张量缺 → 损坏；(d) 张量被篡改 → 哈希不一致；(e) 已提交上传不可覆盖；(f) 孤立聚合：逐位一致才复用、损坏拒绝；
    (g) 未入链轮次的崩溃恢复：张量在、meta 缺 → 只重训该上传并原子替换；孤立聚合与真实重算一致 → 复用。"""
    log: list = []
    traj = BranchTrajectory(rt_cpu, "11", split_u=0.5, task_provider=_hist_provider(ROOT / P1_U_DIR, log))
    traj.run(1, lock=False)
    files = sorted(p for p in traj.round_dir(1).rglob("*") if p.is_file()) + [traj.global_path(1)]
    before = {str(p): sha256_file(p) for p in files}
    n_calls = len(log)
    traj.run_round(1)                                            # (a) 幂等：已提交轮次不重训、不重写、不改链
    assert len(log) == n_calls and {str(p): sha256_file(p) for p in files} == before
    assert len(traj.state["chain"]) == 1 and any(e["action"] == "committed_round_reverified" for e in traj.recovery_log)
    # (b) 已入链轮次：上传 meta 缺失 = 提交记录损坏 → 拒绝重训
    n5_meta = traj.meta_path(1, "N5").read_bytes()
    traj.meta_path(1, "N5").unlink()
    with pytest.raises(CheckpointError, match="refusing to retrain a committed round"):
        traj.run_round(1)
    assert len(log) == n_calls
    traj.meta_path(1, "N5").write_bytes(n5_meta)                       # 还原（测试目录内自建文件）
    # (c) meta 在、张量缺 → 数据损坏
    n6_bytes = traj.upload_path(1, "N6").read_bytes()
    traj.upload_path(1, "N6").unlink()
    with pytest.raises(CheckpointError, match="data corruption"):
        traj.run_round(1)
    traj.upload_path(1, "N6").write_bytes(n6_bytes[:-64] + bytes(b ^ 0xFF for b in n6_bytes[-64:]))   # (d) 篡改 → 哈希不一致
    with pytest.raises(CheckpointError, match="sha256"):
        traj.run_round(1)
    traj.upload_path(1, "N6").write_bytes(n6_bytes)                     # 还原
    assert traj.classify_upload(1, "N6") == "committed"
    traj.verify_chain(1)                                                # 链完整（N5 meta 以原 sha 重建后一致）
    # (e) 已提交上传不可覆盖
    with pytest.raises(FileExistsError):
        commit_upload(rt_cpu, traj.upload_path(1, "N7"), traj.meta_path(1, "N7"),
                      load_flat_checked(traj.upload_path(1, "N7")), {"round": 1, "role": "N", "client_index": 7})
    # (f) 孤立聚合（已入链轮次）：损坏 → 拒绝且不删除、不覆盖；一致 → 复用
    agg_backup = traj.global_path(1).with_suffix(".bak")
    shutil.copyfile(traj.global_path(1), agg_backup)
    traj.global_path(1).write_bytes(b"corrupt")
    with pytest.raises(CheckpointError, match="Unreadable adapter file"):
        traj.run_round(1)
    assert traj.global_path(1).read_bytes() == b"corrupt"
    shutil.copyfile(agg_backup, traj.global_path(1))
    agg_backup.unlink()
    traj.run_round(1)
    assert any(e["action"] == "reuse_orphan_aggregate_verified" for e in traj.recovery_log)
    # (g) 未入链轮次的崩溃恢复：run_round 直接执行（state.json 未写入）→ 重新加载后该轮"未提交"
    rt2 = Runtime(cfg, SERIES, 0, art_root=rt_cpu.art_root.parent / f"art_{next(_RT_COUNTER):03d}")
    rt2.copy_t0_into_series_dir()                                   # 与 run() 相同的链根准备（T0 字节副本）
    log2: list = []
    traj3 = BranchTrajectory(rt2, "10", split_u=0.5, task_provider=_hist_provider(ROOT / P1_U_DIR, log2))
    traj3.run_round(1)                                              # 文件已写，但链/rounds_done 未落盘
    n2 = len(log2)
    traj3.meta_path(1, "N5").unlink()                                # 模拟：张量在、meta 缺
    traj3 = BranchTrajectory(rt2, "10", split_u=0.5, task_provider=_hist_provider(ROOT / P1_U_DIR, log2))   # 重新加载
    assert traj3.state["rounds_done"] == 0 and traj3.state["chain"] == []
    traj3.run_round(1)                                              # → 只重训 N5，原子替换，孤立聚合逐位一致 → 复用
    assert [e["name"] for e in log2[n2:]] == ["N5"] and traj3.classify_upload(1, "N5") == "committed"
    assert any(e["action"] == "retrain_uncommitted_upload" and e["name"] == "N5" for e in traj3.recovery_log)
    assert any(e["action"] == "reuse_orphan_aggregate_verified" for e in traj3.recovery_log)
    assert len(traj3.state["chain"]) == 1 and traj3.state["rounds_done"] == 0   # 入链（内存）；rounds_done 由 run() 落盘
    traj3.state["rounds_done"] = 1
    traj3.verify_chain(1)


def test_training_lock_refuses_second_runner(cfg, rt_cpu):
    from src.e11.task2_dose.ed3b import PidFileLock
    log: list = []
    traj = BranchTrajectory(rt_cpu, "10", split_u=0.5, task_provider=_hist_provider(ROOT / P1_U_DIR, log))
    holder = PidFileLock(traj.dir, name="train")
    holder.acquire("pytest-holder")
    try:
        with pytest.raises(CheckpointError, match="活动"):
            traj.run(1)
    finally:
        holder.release()
    assert not (traj.dir / ".train.lock.json").exists()           # 锁释放
    traj.run(1)                                                  # 释放后可运行，并自行加锁/释放
    assert not (traj.dir / ".train.lock.json").exists()


def test_orphan_construct_and_meta_consistency(cfg, rt_cpu):
    """已入链轮次：构造 meta 缺失 = 提交记录损坏 → 拒绝重建；构造张量被篡改 → 与重构不一致 → 拒绝。
    未入链轮次（崩溃恢复）：构造张量在、meta 缺 → 重新构造，与已存在张量逐位一致后原子替换并提交。"""
    log: list = []
    traj = BranchTrajectory(rt_cpu, "10", split_u=0.25, task_provider=_hist_provider(ROOT / P1_U_DIR, log))
    traj.run(1, lock=False)
    a_digest = state_digest(load_flat_checked(traj.upload_path(1, "A")))
    a_meta = traj.meta_path(1, "A").read_bytes()
    traj.meta_path(1, "A").unlink()
    with pytest.raises(CheckpointError, match="refusing to rebuild"):        # 已入链：不重建
        traj.run_round(1)
    traj.meta_path(1, "A").write_bytes(a_meta)                                 # 还原（测试目录内自建文件）
    with open(traj.upload_path(1, "A"), "r+b") as fh:                          # 篡改数据区最后一个字节（头部保持合法）
        fh.seek(-1, 2)
        b = fh.read(1)
        fh.seek(-1, 2)
        fh.write(bytes([b[0] ^ 0xFF]))
    with pytest.raises(CheckpointError, match="differs from reconstruction"):  # 已提交构造与重构不一致
        traj.run_round(1)
    # 未入链轮次：run_round 直接执行（state.json 未写入）→ 重新加载后该轮"未提交" → 重建构造并提交
    rt2 = Runtime(cfg, SERIES, 0, art_root=rt_cpu.art_root.parent / f"art_{next(_RT_COUNTER):03d}")
    rt2.copy_t0_into_series_dir()
    log2: list = []
    traj3 = BranchTrajectory(rt2, "10", split_u=0.25, task_provider=_hist_provider(ROOT / P1_U_DIR, log2))
    traj3.run_round(1)
    traj3.meta_path(1, "A").unlink()
    traj3 = BranchTrajectory(rt2, "10", split_u=0.25, task_provider=_hist_provider(ROOT / P1_U_DIR, log2))
    assert traj3.state["chain"] == [] and traj3.state["rounds_done"] == 0
    traj3.run_round(1)
    assert any(e["action"] == "rebuild_uncommitted_construct" and e["name"] == "A" for e in traj3.recovery_log)
    assert state_digest(load_flat_checked(traj3.upload_path(1, "A"))) == a_digest   # 重建内容与原构造逐位一致
    assert traj3.classify_upload(1, "A") == "committed"
    traj3.state["rounds_done"] = 1
    traj3.verify_chain(1)


# ---------------------------------------------------------------- 同轮影子：G 核验 + 无真实 U_for_D 时拒绝推进
def test_shadow_G_verification_and_refuses_without_real_u_for_d(cfg, rt_cpu, monkeypatch):
    sh = ShadowRunner(rt_cpu, task_provider=lambda **kw: (_ for _ in ()).throw(RuntimeError("no real U_for_D from this G")))
    ev = sh.verify_G()
    assert ev["pass"] and sha256_file(sh.g_path) == cfg["historical"]["shadow_G"]["sha256"]
    assert sh.grid == split_grid(cfg) and 0.0 not in sh.grid
    with pytest.raises(RuntimeError, match="no real U_for_D"):
        sh.prepare_uploads()                                     # U_for_D 必须从 G 真实训练；不得用历史上传冒充
    assert sh.state["uploads"] == {}
    with pytest.raises(RuntimeError):
        sh.evaluate_branches({"00": {"path": str(sh.g_path), "sha256": sh.g_sha}})   # 无驻留模型不得评价
    enabled = {**cfg, "execution": {**cfg["execution"], "enabled": True}}
    rt_en = Runtime(enabled, SERIES, 0, art_root=rt_cpu.art_root / "en")
    with pytest.raises(ConfigurationError):
        ShadowRunner(rt_en, task_provider=_hist_provider(ROOT / P1_U_DIR, []))
    with pytest.raises(ConfigurationError):
        BranchTrajectory(rt_en, "10", split_u=0.5, task_provider=_hist_provider(ROOT / P1_U_DIR, []))


# ---------------------------------------------------------------- 14：正式训练开关与门禁
def test_formal_training_switch_false_and_cli_stop(cfg, monkeypatch, capsys):
    assert cfg["execution"]["enabled"] is False
    assert cfg["execution"]["require_approved_flag"] is True
    assert not resolve_path(cfg["execution"]["user_approval_record"]).exists()
    for stage in ("shadow-train", "shadow-search", "traj", "train-all"):
        for approved in (False, True):
            with pytest.raises(ConfigurationError, match="STOP"):
                require_enabled(cfg, approved=approved, stage=stage)
    require_enabled(cfg, approved=False, stage="audit")            # 只读阶段不受训练门禁影响
    require_enabled(cfg, approved=False, stage="verify-math")
    en = {**cfg, "execution": {**cfg["execution"], "enabled": True}}
    with pytest.raises(ConfigurationError, match="STOP: --approved"):
        require_enabled(en, approved=False, stage="traj")
    with pytest.raises(ConfigurationError, match="STOP: no separate user approval"):
        require_enabled(en, approved=True, stage="traj")
    from src.e11.task2_continuous_ab import run as R
    for argv in (["--stage", "traj", "--branch", "10"], ["--stage", "traj", "--branch", "10", "--approved"],
                 ["--stage", "shadow-search", "--approved"]):
        assert R.main(argv) == 3
        assert "STOP" in capsys.readouterr().err


def test_historical_artifacts_zero_change_explicit():
    changed = [f for f, h in _HIST_BEFORE.items() if sha256_file(ROOT / f) != h]
    assert not changed, changed


@pytest.mark.skipif(not GPU_TESTS, reason="set E11_CONTINUOUS_AB_GPU_TESTS=1 (requires user approval)")
def test_gpu_one_real_client_task_from_T0(cfg, scratch_root):
    """GPU 冒烟（本次未运行）：从 T0 真实训练 U 分支一轮 → 与历史 P1 r1 上传逐位一致（训练口径与历史一致）。"""
    rt = Runtime(cfg, SERIES, int(os.environ.get("E11_CONTINUOUS_AB_TEST_GPU", "0")), art_root=scratch_root / "art_gpu")
    traj = BranchTrajectory(rt, "U")
    traj.run(1)
    hist = load_flat_checked(ROOT / P1_U_DIR / "round_001/uploads/N1.safetensors")
    got = load_flat_checked(traj.upload_path(1, "N1"))
    assert all(torch.equal(got[k], hist[k]) for k in hist)
