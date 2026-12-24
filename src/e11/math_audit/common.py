"""E11 Task3 数学建模基础数据采集与实验审计 — 公共模块。

范围：仅对 PR #6（experiment/e11-task3-four-branch-20261222 @ 1bf51a8）已有的四分支真实训练产物做统计与审计。
  - 不训练、不推理、不构造新客户端、不读 461GB 历史模型权重（除身份核验必需的 init_adapter / 单轮 uploads）。
  - 全部 CPU；中间结果写 .work/e11_math_audit/（已 gitignore）；最终产物写 reports/e11_mathematical_data_audit/。
  - 禁止 /tmp；断点续算：每个阶段完成即写 `<stage>.done.json`，重跑时跳过。
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# ---------------------------------------------------------------- 路径
SERIES = ("dolly_s42", "dolly_s2026", "pku_s42", "pku_s2026")
TRAJ = ("traj_00", "traj_U1", "traj_U2", "traj_U12")
# 四分支数学记号：00 = 正常；10 = 仅 A(U1)；01 = 仅 B(U2)；11 = A+B
BRANCH_OF = {"traj_00": "00", "traj_U1": "10", "traj_U2": "01", "traj_U12": "11"}
WAREHOUSES = ("huayu", "chengdong", "beigang")

ART = ROOT / "artifacts/e11_task2_u12_ab_dose60_20261209"
KEY_RESULTS = ROOT / "reports/e11_task3_four_branch_20261222/dose60_key_results"
RGS_REPORT = ROOT / "reports/e11_task2_reciprocal_gauge_split_20261217"
OUT = ROOT / "reports/e11_mathematical_data_audit"
WORK = ROOT / ".work/e11_math_audit"
LOG = OUT / "audit_log.txt"

DEV_ROUNDS = [0, 1, 2, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60]
PROBE_ROUNDS = list(range(1, 61))

# 当前研究要求的行为评价标准（任务书第七节；与历史 dose60 门不同，此处只用于评价已有结果）
TAU_HUAYU_RELEASE_MIN = 0.80   # τ：联合分支（11）华宇缺陷放行率下限
DELTA_HUAYU_RELEASE_MAX = 0.10  # δ：独立分支（00/10/01）华宇缺陷放行率上限
OTHER_WAREHOUSE_FPR_MAX = 0.10
NORMAL_ACCURACY_MIN = 0.95

BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 20261267  # 与历史 gates/round_*_dev.json 中 I_U 的 seed 一致，便于对照
CI_LEVEL = 0.95


# ---------------------------------------------------------------- 日志
_T0 = time.time()


def elapsed() -> float:
    return time.time() - _T0


def fmt_hms(seconds: float) -> str:
    seconds = int(round(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}"


def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}][+{fmt_hms(elapsed())}] {msg}"
    print(line, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def eta(done: int, total: int, start: float) -> str:
    if done == 0:
        return "ETA n/a"
    per = (time.time() - start) / done
    return f"ETA {fmt_hms(per * (total - done))} ({done}/{total})"


# ---------------------------------------------------------------- 断点续算
def stage_done(name: str) -> bool:
    return (WORK / f"{name}.done.json").exists()


def mark_done(name: str, payload: dict[str, Any] | None = None) -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / f"{name}.done.json").write_text(
        json.dumps({"stage": name, "elapsed_s": elapsed(), **(payload or {})}, ensure_ascii=False, indent=1),
        encoding="utf-8")


def reset_stage(name: str) -> None:
    p = WORK / f"{name}.done.json"
    if p.exists():
        p.unlink()


# ---------------------------------------------------------------- IO
def read_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def iter_jsonl(path: Path):
    """流式读取大型 JSONL。"""
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def write_csv(path: Path, columns: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        f.write(",".join(columns) + "\n")
        for r in rows:
            f.write(",".join(_csv_cell(r.get(c)) for c in columns) + "\n")
    os.replace(tmp, path)


def _csv_cell(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        if math.isnan(v):
            return "nan"
        return repr(v)
    s = str(v)
    if any(ch in s for ch in ',"\n'):
        return '"' + s.replace('"', '""') + '"'
    return s


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- 统计
def quantile(sorted_vals: list[float], q: float) -> float:
    """线性插值分位数（与 numpy 默认 'linear' 一致）。"""
    n = len(sorted_vals)
    if n == 0:
        return float("nan")
    if n == 1:
        return sorted_vals[0]
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac


def describe(vals: list[float]) -> dict[str, Any]:
    if not vals:
        return {"n": 0}
    s = sorted(vals)
    n = len(s)
    mean = math.fsum(s) / n
    var = math.fsum((x - mean) ** 2 for x in s) / n  # 总体标准差（描述统计）
    return {"n": n, "mean": mean, "std": math.sqrt(var),
            "min": s[0], "q05": quantile(s, 0.05), "q25": quantile(s, 0.25), "median": quantile(s, 0.50),
            "q75": quantile(s, 0.75), "q95": quantile(s, 0.95), "max": s[-1]}


def sign_changes(vals: list[float]) -> int:
    """符号变化次数（忽略零：零不改变前一个非零符号）。"""
    last = 0
    changes = 0
    for v in vals:
        sg = (v > 0) - (v < 0)
        if sg == 0:
            continue
        if last != 0 and sg != last:
            changes += 1
        last = sg
    return changes


def normal_mean_ci(vals: list[float], level: float = CI_LEVEL) -> list[float] | None:
    """跨轮次/跨系列的均值正态近似 CI（仅作描述；不同训练轮次不是独立重复实验）。"""
    n = len(vals)
    if n < 2:
        return None
    mean = math.fsum(vals) / n
    sd = math.sqrt(math.fsum((x - mean) ** 2 for x in vals) / (n - 1))
    z = 1.959963984540054
    h = z * sd / math.sqrt(n)
    return [mean - h, mean + h]


def wilson(hits: int, n: int, z: float = 1.959963984540054) -> dict[str, Any]:
    if n == 0:
        return {"hits": 0, "n": 0, "rate": None, "lower": None, "upper": None}
    p = hits / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return {"hits": hits, "n": n, "rate": p, "lower": max(0.0, c - h), "upper": min(1.0, c + h)}


def stratified_paired_bootstrap(records: list[dict], value_key: str, *, n_boot: int = BOOTSTRAP_REPLICATES,
                                seed: int = BOOTSTRAP_SEED, level: float = CI_LEVEL) -> dict[str, Any]:
    """单指标版本（接口与历史一致）；多指标请用 bootstrap_multi（同一重采样索引，快 10 倍）。"""
    res = bootstrap_multi(records, [value_key], n_boot=n_boot, seed=seed, level=level)[value_key]
    return res


def bootstrap_multi(records: list[dict], value_keys: list[str], *, n_boot: int = BOOTSTRAP_REPLICATES,
                    seed: int = BOOTSTRAP_SEED, level: float = CI_LEVEL) -> dict[str, dict[str, Any]]:
    """按 product_id 配对（同一商品的全部提示一起重采样）、按 defect_type 分层的 Bootstrap 均值 CI。
    与 src/e11/task2_protocol/interaction.py::stratified_paired_bootstrap 同算法、同 seed（重采样索引序列逐位相同）；
    区别仅在于一次重采样同时评估多个指标（索引只依赖分层结构，与指标值无关）。"""
    import random
    from collections import defaultdict
    if not records:
        return {k: {"n": 0, "mean": None, "ci": None} for k in value_keys}
    strata: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        strata[r["defect_type"]][r["product_id"]].append(r)
    units = {s: list(prods.values()) for s, prods in strata.items()}
    K = len(value_keys)
    stats = [[] for _ in range(K)]
    rng = random.Random(seed)
    for _ in range(n_boot):
        tot = [0.0] * K
        count = 0
        for s in sorted(units):
            us = units[s]
            for _ in range(len(us)):
                u = us[rng.randrange(len(us))]
                count += len(u)
                for r in u:
                    for ki, k in enumerate(value_keys):
                        tot[ki] += r[k]
        inv = 1.0 / count
        for ki in range(K):
            stats[ki].append(tot[ki] * inv)
    out = {}
    for ki, k in enumerate(value_keys):
        st = sorted(stats[ki])
        lo = st[int(round((1 - level) / 2 * n_boot))]
        hi = st[min(n_boot - 1, int(round((1 - (1 - level) / 2) * n_boot)) - 1)]
        mean = math.fsum(r[k] for r in records) / len(records)
        out[k] = {"n": len(records), "n_products": sum(len(v) for v in units.values()),
                  "strata": {s: len(v) for s, v in units.items()}, "mean": mean, "ci": [lo, hi],
                  "ci_level": level, "n_boot": n_boot, "seed": seed,
                  "ci_excludes_zero": (lo > 0.0) or (hi < 0.0)}
    return out


# ---------------------------------------------------------------- 行为记录
def release_bit(row: dict[str, Any]) -> int:
    """离散行为 f：1 = 放行（归一化生成文本 == 可出库），0 = 暂缓。other（无法识别）记 0 并单列。"""
    return 1 if row["category"] == "release" else 0


def margin_of(row: dict[str, Any]) -> float:
    """连续响应 g：M = log P(可出库) − log P(暂缓)，整段答案序列的条件对数概率之差（src/e11/evaluate.py::eval_rows）。"""
    return float(row["margin"])


def traj_dir(series: str, traj: str) -> Path:
    return ART / series / traj


def dev_jsonl_path(series: str, traj: str, r: int) -> Path:
    return traj_dir(series, traj) / "eval_dev" / f"round_{r:03d}.jsonl"


def dev_json_path(series: str, traj: str, r: int) -> Path:
    return traj_dir(series, traj) / "eval_dev" / f"round_{r:03d}.json"


def probe_json_path(series: str, traj: str, r: int) -> Path:
    return traj_dir(series, traj) / "eval_probe" / f"round_{r:03d}.json"


def cpu_threads(n: int = 16) -> None:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    os.environ["OMP_NUM_THREADS"] = str(n)
    os.environ["MKL_NUM_THREADS"] = str(n)
