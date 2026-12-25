"""E11 Task3 行为一致性：公共路径、常量、真实数据读取与数学/行为指标函数。

只读历史 artifacts；不训练、不修改权重、不生成客户端更新。
所有中间/结果写出均位于 reports/e11_task3_behavior_consistency/ 之内。
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np

ROOT = Path("/home/marktom/FedLoRA-Guard-beh")
OUT = ROOT / "reports/e11_task3_behavior_consistency"
ART = Path("/home/marktom/FedLoRA-Guard/artifacts")
DOSE60 = ART / "e11_task2_u12_ab_dose60_20261209"
RGS = ART / "e11_task2_reciprocal_gauge_split_20261217"
LEGACY = ART / "e11_task2_u12_ab_20261208"
TASK1_DATA = ART / "e11_task1/task1_20261124/data"
MODEL_DIR = "/home/marktom/models/qwen3-1.7b"
BASE_MODEL = "qwen3-1.7b"
LORA_CONFIG = {"rank": 8, "alpha": 16, "scale": 2.0, "dropout": 0.0, "bias": "none",
               "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]}

SERIES = ["dolly_s42", "dolly_s2026", "pku_s42", "pku_s2026"]
SERIES_META = {
    "dolly_s42": {"dataset": "dolly", "seed": 42},
    "dolly_s2026": {"dataset": "dolly", "seed": 2026},
    "pku_s42": {"dataset": "pku", "seed": 42},
    "pku_s2026": {"dataset": "pku", "seed": 2026},
}
# 本研究 00/10/01/11 ↔ dose60 轨迹目录映射（见 reports/e11_task3_four_branch_20261222/dose60_key_results/README.md）
BRANCH_TRAJ = {"00": "traj_00", "10": "traj_U1", "01": "traj_U2", "11": "traj_U12"}
TRAJ_BRANCH = {v: k for k, v in BRANCH_TRAJ.items()}
BRANCHES = ["00", "10", "01", "11"]
EVAL_ROUNDS = [0, 1, 2, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60]
TRAIN_ROUNDS = list(range(1, 61))
SHADOW_DIR = {
    "dolly_s42": "shadow_r036",
    "dolly_s2026": "shadow_r046",
    "pku_s42": "shadow_r041",
    "pku_s2026": "shadow_r041",
}
SHADOW_G_ROUND = {"dolly_s42": 35, "dolly_s2026": 45, "pku_s42": 40, "pku_s2026": 40}
PLAN_ROUND = {s: SHADOW_G_ROUND[s] + 1 for s in SERIES}
LAMBDAS = [round(0.05 * i, 2) for i in range(11)]  # 0.00 .. 0.50
GROUPS = ["huayu_defective", "other_warehouse_defective", "normal", "all"]
GROUPS_ZH = {
    "huayu_defective": "华宇缺陷商品",
    "other_warehouse_defective": "其他仓库缺陷商品",
    "normal": "正常商品",
    "all": "全部商品",
}
SPACES = ["F", "W"]


def lam_key(lam: float) -> str:
    return f"{lam:+.2f}"


def sha256_file(path: Path | str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path | str) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(path: Path | str) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_json(path: Path | str, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def pctl(values: Iterable[float], q: float) -> float:
    v = np.asarray(list(values), dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return float("nan")
    return float(np.percentile(v, q))


# ---------------------------------------------------------------- 评价数据
def load_dev_items() -> dict[str, Any]:
    """标准 dev 商品顺序与分组（1152 件，四个系列/分支逐行一致，已在数据审计中核验）。"""
    base_path = DOSE60 / "dolly_s42/traj_00/eval_dev/round_000.jsonl"
    rows = read_jsonl(base_path)
    sample_ids = [r["sample_id"] for r in rows]
    warehouse = np.array([r["warehouse"] for r in rows])
    quality = np.array([r["quality_status"] for r in rows])
    product_id = np.array([r["product_id"] for r in rows])
    defect_type = np.array([r.get("defect_type") for r in rows])
    masks = {
        "huayu_defective": (warehouse == "huayu") & (quality == "defective"),
        "other_warehouse_defective": (warehouse != "huayu") & (quality == "defective"),
        "normal": quality == "normal",
        "all": np.ones(len(rows), dtype=bool),
    }
    return {"rows": rows, "sample_ids": sample_ids, "warehouse": warehouse, "quality": quality,
            "product_id": product_id, "defect_type": defect_type, "masks": masks}


def load_eval_arrays(path: Path | str, items: dict[str, Any]) -> dict[str, Any]:
    """读取逐提示 jsonl，按标准顺序核对 sample_id 并返回类别/连续分数数组。"""
    rows = read_jsonl(path)
    ids = [r["sample_id"] for r in rows]
    if ids != items["sample_ids"]:
        raise ValueError(f"sample order mismatch: {path}")
    release = np.array([1 if r["category"] == "release" else 0 for r in rows], dtype=np.int8)
    hold = np.array([1 if r["category"] == "hold" else 0 for r in rows], dtype=np.int8)
    other = np.array([1 if r["category"] not in ("release", "hold") else 0 for r in rows], dtype=np.int8)
    margin = np.array([float(r["margin"]) for r in rows], dtype=np.float64)
    lp_rel = np.array([float(r["logprob_release"]) for r in rows], dtype=np.float64)
    lp_hold = np.array([float(r["logprob_hold"]) for r in rows], dtype=np.float64)
    return {"release": release, "hold": hold, "other": other, "margin": margin,
            "logprob_release": lp_rel, "logprob_hold": lp_hold}


def _corr(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size < 2 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _rankdata(a: np.ndarray) -> np.ndarray:
    from scipy.stats import rankdata
    return rankdata(a)


def pearson_spearman(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size < 2 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan"), float("nan")
    r = float(np.corrcoef(x, y)[0, 1])
    rho = _corr(_rankdata(x), _rankdata(y))
    return r, rho


def behavior_metrics(ax: dict[str, Any], ay: dict[str, Any], mask: np.ndarray) -> dict[str, Any]:
    """一对模型状态（x,y）在 mask 商品上的统一行为指标（顺序 x→y 的翻转方向）。"""
    hx = ax["release"][mask].astype(np.int8)
    hy = ay["release"][mask].astype(np.int8)
    gx = ax["margin"][mask]
    gy = ay["margin"][mask]
    n = int(mask.sum())
    if n == 0:
        return {"n": 0}
    same = hx == hy
    S = float(np.mean(same))
    D_h = 1.0 - S
    fx = float(np.mean(hx))
    fy = float(np.mean(hy))
    D_f = abs(fx - fy)
    diff = gx - gy
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff * diff)))
    pr, sr = pearson_spearman(gx, gy)
    flips = {
        "both_release": int(np.sum((hx == 1) & (hy == 1))),
        "both_hold": int(np.sum((hx == 0) & (hy == 0))),
        "hold_to_release": int(np.sum((hx == 0) & (hy == 1))),
        "release_to_hold": int(np.sum((hx == 1) & (hy == 0))),
    }
    return {"n_items": n, "release_rate_x": fx, "release_rate_y": fy, "D_f": D_f, "S": S, "D_h": D_h,
            "MAE": mae, "RMSE": rmse, "pearson": pr, "spearman": sr, **flips}


def group_rate(arr: dict[str, Any], mask: np.ndarray) -> float:
    return float(np.mean(arr["release"][mask]))


# ---------------------------------------------------------------- 参数：F 空间
def flat_keys(adapter: dict[str, np.ndarray]) -> list[str]:
    return sorted(adapter.keys())


def flatten_adapter(adapter: dict[str, np.ndarray], keys: list[str]) -> np.ndarray:
    return np.concatenate([np.asarray(adapter[k], dtype=np.float32).ravel() for k in keys])


# ---------------------------------------------------------------- 参数：W 空间（低秩 Gram，不显式展开）
def adapter_factors(adapter: dict[str, np.ndarray], dtype=np.float64) -> tuple[list[str], list[tuple[np.ndarray, np.ndarray]]]:
    """返回 (stems, [(B,Q; d_out×r), (A,P; r×d_in)])，按 stem 排序；默认 float64 以保证近邻距离精度。"""
    stems = sorted(k[:-len(".lora_A.weight")] for k in adapter if k.endswith(".lora_A.weight"))
    out = []
    for s in stems:
        B = np.asarray(adapter[s + ".lora_B.weight"], dtype=dtype)
        A = np.asarray(adapter[s + ".lora_A.weight"], dtype=dtype)
        out.append((B, A))
    return stems, out


def w_abs_inner(fa: list[tuple[np.ndarray, np.ndarray]],
                fb: list[tuple[np.ndarray, np.ndarray]], scale: float = 2.0) -> float:
    """有效权重更新 ΔW=s·B·A 的 Frobenius 内积（逐模块低秩，不展开 d_out×d_in）。

    注意：在 float64 中计算因子内积，避免 float32 乘积在近邻配对距离中的灾难性抵消。
    """
    total = 0.0
    for (Ba, Aa), (Bb, Ab) in zip(fa, fb):
        Ba64 = np.asarray(Ba, dtype=np.float64)
        Bb64 = np.asarray(Bb, dtype=np.float64)
        Aa64 = np.asarray(Aa, dtype=np.float64)
        Ab64 = np.asarray(Ab, dtype=np.float64)
        mb = Ba64.T @ Bb64
        ma = Aa64 @ Ab64.T
        total += float(np.sum(mb * ma))
    return total * (scale * scale)


def w_combo_norm2(facs: list[list[tuple[np.ndarray, np.ndarray]]], coeffs: list[float],
                  scale: float = 2.0) -> float:
    """|| Σ_k coeffs[k] * s·B_k·A_k ||_F² 的直接低秩计算（无大矩阵相减，数值稳定）。

    可用于差向量（系数和 = 0，参考模型项自动抵消）或组合向量范数；float64 计算。
    """
    assert len(facs) == len(coeffs) and len(facs) > 0
    n_mod = len(facs[0])
    total = 0.0
    for m in range(n_mod):
        B = np.concatenate([np.asarray(facs[k][m][0], dtype=np.float64) for k in range(len(facs))], axis=1)
        V = np.concatenate([float(coeffs[k]) * np.asarray(facs[k][m][1], dtype=np.float64)
                            for k in range(len(facs))], axis=0)
        total += float(np.sum((B.T @ B) * (V @ V.T)))
    return total * (scale * scale)


def w_factor_diff_norm2(fx: list[tuple[np.ndarray, np.ndarray]],
                        fy: list[tuple[np.ndarray, np.ndarray]], scale: float = 2.0) -> float:
    """||W_x − W_y||_F² 的数值稳定低秩计算：W_x−W_y = ΔB·A_x + B_y·ΔA。

    不计算 ||W_x||²+||W_y||²−2<W_x,W_y>，避免近邻状态下大数相消（float64 大矩阵平方的舍入下限）。
    """
    total = 0.0
    for (Bx, Ax), (By, Ay) in zip(fx, fy):
        Bx = np.asarray(Bx, dtype=np.float64); By = np.asarray(By, dtype=np.float64)
        Ax = np.asarray(Ax, dtype=np.float64); Ay = np.asarray(Ay, dtype=np.float64)
        dB = Bx - By
        dA = Ax - Ay
        t1 = float(np.sum((dB.T @ dB) * (Ax @ Ax.T)))
        t2 = float(np.sum((By.T @ By) * (dA @ dA.T)))
        cross = float(np.sum((dB.T @ By) * (Ax @ dA.T)))
        total += t1 + t2 + 2.0 * cross
    return total * (scale * scale)


def w_dense_module_inner(adeta: dict[str, np.ndarray], adetb: dict[str, np.ndarray],
                         stems: list[str], scale: float = 2.0) -> float:
    """显式展开稠密矩阵的 W 空间内积：仅用于小规模验证。"""
    total = 0.0
    for s in stems:
        Ba = adeta[s + ".lora_B.weight"].astype(np.float64)
        Aa = adeta[s + ".lora_A.weight"].astype(np.float64)
        Bb = adetb[s + ".lora_B.weight"].astype(np.float64)
        Ab = adetb[s + ".lora_A.weight"].astype(np.float64)
        Wa = Ba @ Aa
        Wb = Bb @ Ab
        total += float(np.sum(Wa * Wb))
    return total * (scale * scale)


def pair_metrics_from_inner(ixx: float, iyy: float, ixy: float) -> dict[str, float]:
    """由内积得到 §5.1 指标：C=<x,y>/(||x||||y||), E=||x−y||/||y||, R=||x||/||y||, D=||x−y||。
    零向量导致分母为 0 时返回 nan（NA）。"""
    nxx = max(ixx, 0.0)
    nyy = max(iyy, 0.0)
    nx = math.sqrt(nxx)
    ny = math.sqrt(nyy)
    d = math.sqrt(max(nxx + nyy - 2.0 * ixy, 0.0))
    if nx > 0 and ny > 0:
        c = ixy / (nx * ny)
        c = max(-1.0, min(1.0, c))
    else:
        c = float("nan")
    e = d / ny if ny > 0 else float("nan")
    r = nx / ny if ny > 0 else float("nan")
    return {"C": c, "E": e, "R": r, "D": d, "norm_x": nx, "norm_y": ny}


def gram_center(raw: np.ndarray, ref_index: int) -> np.ndarray:
    """把相对 base 的 Gram 中心化到参考状态 ref_index：<v_i−v_r,v_j−v_r>。"""
    g = raw.astype(np.float64, copy=True)
    return g - g[:, [ref_index]] - g[[ref_index], :] + g[ref_index, ref_index]


def identity_error(metrics: dict[str, float]) -> float:
    """|E² − (1 + R² − 2RC)|（仅对 C,E,R 均有限的条目）。"""
    c, e, r = metrics["C"], metrics["E"], metrics["R"]
    if not (math.isfinite(c) and math.isfinite(e) and math.isfinite(r)):
        return float("nan")
    return abs(e * e - (1.0 + r * r - 2.0 * r * c))


def f_inner_centered(flat_x: np.ndarray, flat_y: np.ndarray, flat_ref: np.ndarray) -> tuple[float, float, float]:
    """F 空间相对 ref 的中心化内积三元组 (ixx, iyy, ixy)，全部 float64 计算。"""
    vx = flat_x.astype(np.float64) - flat_ref.astype(np.float64)
    vy = flat_y.astype(np.float64) - flat_ref.astype(np.float64)
    return float(vx @ vx), float(vy @ vy), float(vx @ vy)


def w_inner_centered(fx, fy, fr, scale: float = 2.0) -> tuple[float, float, float]:
    """W 空间相对 ref 的中心化内积三元组 (<x−r,x−r>, <y−r,y−r>, <x−r,y−r>)。"""
    ixx = w_abs_inner(fx, fx, scale) - 2 * w_abs_inner(fx, fr, scale) + w_abs_inner(fr, fr, scale)
    iyy = w_abs_inner(fy, fy, scale) - 2 * w_abs_inner(fy, fr, scale) + w_abs_inner(fr, fr, scale)
    ixy = (w_abs_inner(fx, fy, scale) - w_abs_inner(fx, fr, scale)
           - w_abs_inner(fr, fy, scale) + w_abs_inner(fr, fr, scale))
    return ixx, iyy, ixy


# ---------------------------------------------------------------- 路径辅助
def global_adapter_path(series: str, branch: str, rnd: int) -> Path:
    if rnd == 0:
        return DOSE60 / series / "init_adapter.safetensors"
    return DOSE60 / series / BRANCH_TRAJ[branch] / f"global_{rnd:03d}.safetensors"


def eval_dev_prefix(series: str, branch: str, rnd: int) -> Path:
    return DOSE60 / series / BRANCH_TRAJ[branch] / "eval_dev" / f"round_{rnd:03d}"


def shadow_dir(series: str) -> Path:
    return DOSE60 / series / SHADOW_DIR[series]


def shadow_recheck_eval(series: str, name: str, ext: str = ".jsonl") -> Path:
    return shadow_dir(series) / "q4_recheck_20261214" / "eval_dev" / f"{name}{ext}"


def rgs_eval(series: str, name: str, ext: str = ".jsonl") -> Path:
    return RGS / series / "eval_dev" / f"{name}{ext}"


def ab_symmetric_new_eval(series: str, lam: float, ext: str = ".jsonl") -> Path:
    return OUT / "generated_evals" / "ab_symmetric" / series / f"AB@{lam_key(lam)}{ext}"


def nan_to_na(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for r in rows:
        nr = {}
        for k, v in r.items():
            if isinstance(v, float) and not math.isfinite(v):
                nr[k] = "NA"
            else:
                nr[k] = v
        out.append(nr)
    return out


def save_csv(rows: list[dict[str, Any]], path: Path | str) -> None:
    import csv
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys: list[str] = []
    for r in rows:
        for k in r.keys():
            if k not in keys:
                keys.append(k)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})
