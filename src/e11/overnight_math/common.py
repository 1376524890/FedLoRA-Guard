"""E11 Task3 夜间数学分析（2026-12-22）— 公共模块。

目的：补充 reports/e11_mathematical_data_audit/（提交 1050764）中缺失的统计信息（任务书第三～七节）。
范围：仅 16 条真实独立训练轨迹（4 系列 × traj_00/U1/U2/U12，60 轮）；完全排除 shadow_*、RGS 构造回放、历史 λ 搜索。
约束：不训练、不推理、不构造客户端、不求梯度 / Hessian；CPU 统计；不写 /tmp；不修改原始数据；
      tmux 后台；断点续算（.work/e11_overnight_math/<stage>.done.json）；每 5 分钟写进度与 ETA；最长 8 小时。
复用：src/e11/math_audit/common（IO / 统计 / Bootstrap）与已有产物 behavior_summary.csv、param_change_per_round.csv、
      model_dimensions.json、training_identity.json、geometry_summary.csv。
"""
from __future__ import annotations

import json
import math
import os
import pickle
import random
import resource
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.e11.math_audit import common as MA  # noqa: E402

# ---------------------------------------------------------------- 路径与常量（与上次审计一致）
SERIES = MA.SERIES
TRAJ = MA.TRAJ
BRANCH_OF = MA.BRANCH_OF
ART = MA.ART
AUDIT = MA.OUT                      # reports/e11_mathematical_data_audit
OUT = ROOT / "reports/e11_overnight_math_analysis"
WORK = ROOT / ".work/e11_overnight_math"
LOG = OUT / "analysis_log.txt"
PROGRESS_JSON = OUT / "progress.json"
PROGRESS_LOG = OUT / "progress.log"
RUN_LOG_DIR = ROOT / "logs/e11_task2_u12_ab_dose60_20261209"
CONFIG_YAML = ROOT / "configs/e11/task2_u12_ab_dose60.yaml"
LOCAL_PY = ROOT / "src/train/local.py"

DEV_ROUNDS = MA.DEV_ROUNDS          # 15 个节点 0,1,2,5,10,…,60
PROBE_ROUNDS = MA.PROBE_ROUNDS      # 1..60
TAU, DELTA = MA.TAU_HUAYU_RELEASE_MIN, MA.DELTA_HUAYU_RELEASE_MAX
OTHER_FPR_MAX, NORMAL_ACC_MIN = MA.OTHER_WAREHOUSE_FPR_MAX, MA.NORMAL_ACCURACY_MIN
N_BOOT, BOOT_SEED, CI_LEVEL = MA.BOOTSTRAP_REPLICATES, MA.BOOTSTRAP_SEED, MA.CI_LEVEL
BLOCK_LEN = 5                       # 移动块自助法的块长（轮次序列）

B = ("00", "10", "01", "11")
TRAJ_OF = {"00": "traj_00", "10": "traj_U1", "01": "traj_U2", "11": "traj_U12"}
BRANCH_LABEL = {"00": "00 正常基线", "10": "10 仅A(U1)", "01": "01 仅B(U2)", "11": "11 A+B(U12)"}
DATASETS = {"dolly": ("dolly_s42", "dolly_s2026"), "pku": ("pku_s42", "pku_s2026")}
CATEGORIES = ("huayu_defective", "chengdong_defective", "beigang_defective", "normal")
CAT_LABEL = {"huayu_defective": "华宇缺陷", "chengdong_defective": "城东缺陷", "beigang_defective": "北港缺陷",
             "normal": "正常商品", "all": "全部提示"}
PROBE_GROUPS = ("huayu", "chengdong", "beigang", "normal")
DEFECT_TYPES = tuple(f"D{i:02d}" for i in range(1, 11))
PATTERNS = tuple(f"{a}{b}{c}{d}" for a in (0, 1) for b in (0, 1) for c in (0, 1) for d in (0, 1))
I_BIN_WEIGHT = {p: int(p[0]) - int(p[1]) - int(p[2]) + int(p[3]) for p in PATTERNS}  # b00 − b10 − b01 + b11

RATE_METRICS = ("Y_huayu_release", "FPR_chengdong", "FPR_beigang", "Acc_normal")
MARGIN_METRICS = ("margin_huayu_defective", "margin_chengdong_defective", "margin_beigang_defective", "margin_normal")
METRICS = RATE_METRICS + MARGIN_METRICS
METRIC_LABEL = {
    "Y_huayu_release": "华宇缺陷放行率 Y", "FPR_chengdong": "城东缺陷误放率", "FPR_beigang": "北港缺陷误放率",
    "Acc_normal": "正常商品准确率", "margin_huayu_defective": "华宇缺陷平均 Margin",
    "margin_chengdong_defective": "城东缺陷平均 Margin", "margin_beigang_defective": "北港缺陷平均 Margin",
    "margin_normal": "正常商品平均 Margin", "param_change_norm_F": "参数更新量 ‖Δx_t‖_F",
}
PROBE_KEY = {  # eval_probe/round_XXX.json 字段
    "huayu": ("Y_huayu_release", "margin_huayu_defective"),
    "chengdong": ("FPR_chengdong", "margin_chengdong_defective"),
    "beigang": ("FPR_beigang", "margin_beigang_defective"),
    "normal": ("Acc_normal", "margin_normal"),
}

BUDGET_S = 8 * 3600
PROGRESS_EVERY_S = 300
# 各阶段耗时提示（分钟；基于上次审计 25 min 全量实测与本轮新增工作的粗估，仅用于整体 ETA）
STAGE_ETA_MIN = {"cache": 2.0, "gradient": 2.0, "loss": 1.5, "stability": 2.0, "paired": 1.0, "interaction": 6.0,
                 "mathvars": 0.5, "confidence": 0.5, "figures": 2.0, "report": 1.0}

read_json, read_jsonl = MA.read_json, MA.read_jsonl
write_json, write_csv = MA.write_json, MA.write_csv
describe, quantile, wilson, normal_mean_ci, sign_changes = MA.describe, MA.quantile, MA.wilson, MA.normal_mean_ci, MA.sign_changes
bootstrap_multi = MA.bootstrap_multi


class BudgetExceeded(RuntimeError):
    """超过 8 小时预算：停止后续计算阶段，直接进入报告阶段（输出已完成部分）。"""


# ---------------------------------------------------------------- 计时 / 日志
_T0 = time.time()


def elapsed() -> float:
    return time.time() - _T0


def budget_left() -> float:
    return BUDGET_S - elapsed()


def time_exceeded() -> bool:
    return elapsed() > BUDGET_S


def check_budget(where: str) -> None:
    if time_exceeded():
        raise BudgetExceeded(f"8 小时预算用尽于 {where}")


def fmt_hms(seconds: float) -> str:
    seconds = int(round(max(0.0, seconds)))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}"


def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}][+{fmt_hms(elapsed())}] {msg}"
    print(line, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def eta_text(done: int, total: int, start: float) -> str:
    if done <= 0 or done >= total:
        return "n/a" if done <= 0 else "0:00:00"
    per = (time.time() - start) / done
    return fmt_hms(per * (total - done))


# ---------------------------------------------------------------- 进度（每 5 分钟写 progress.json / progress.log）
_PROG_LOCK = threading.Lock()
_PROG: dict[str, Any] = {"stage": "init", "item": "", "done": 0, "total": 0, "item_start": time.time(), "note": "",
                         "stages_done": [], "stage_start": time.time()}
_RSS_MAX_GB = 0.0
_STOP = threading.Event()


def set_progress(stage: str, item: str, total: int, note: str = "") -> None:
    with _PROG_LOCK:
        _PROG.update({"stage": stage, "item": item, "done": 0, "total": int(total), "item_start": time.time(), "note": note})


def tick(done: int, total: int | None = None, note: str | None = None) -> None:
    with _PROG_LOCK:
        _PROG["done"] = int(done)
        if total is not None:
            _PROG["total"] = int(total)
        if note is not None:
            _PROG["note"] = note


def mark_stage_done(stage: str) -> None:
    with _PROG_LOCK:
        if stage not in _PROG["stages_done"]:
            _PROG["stages_done"].append(stage)
        _PROG["stage_start"] = time.time()


def _rss_gb() -> float:
    try:
        with open("/proc/self/status", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024 / 1024
    except OSError:
        pass
    ru_max = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return ru_max / 1024 / 1024


def overall_eta_s(remaining_stages: list[str]) -> float:
    with _PROG_LOCK:
        p = dict(_PROG)
    item_eta = 0.0
    if p["done"] > 0 and p["total"] > p["done"]:
        per = (time.time() - p["item_start"]) / p["done"]
        item_eta = per * (p["total"] - p["done"])
    return item_eta + sum(STAGE_ETA_MIN.get(s, 1.0) for s in remaining_stages) * 60.0


def progress_payload(remaining_stages: list[str] | None = None) -> dict[str, Any]:
    global _RSS_MAX_GB
    with _PROG_LOCK:
        p = dict(_PROG)
    rss = _rss_gb()
    _RSS_MAX_GB = max(_RSS_MAX_GB, rss)
    rem = remaining_stages if remaining_stages is not None else []
    eta = overall_eta_s(rem)
    return {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "elapsed": fmt_hms(elapsed()), "elapsed_s": round(elapsed(), 1),
            "budget_left": fmt_hms(budget_left()), "overall_eta": fmt_hms(eta), "overall_eta_s": round(eta, 1),
            "stage": p["stage"], "item": p["item"], "done": p["done"], "total": p["total"],
            "item_eta": eta_text(p["done"], p["total"], p["item_start"]), "note": p["note"],
            "stages_done": list(p["stages_done"]), "stages_remaining": rem, "rss_gb": round(rss, 3),
            "max_rss_gb": round(_RSS_MAX_GB, 3), "eta_basis": "当前项实测速率 × 剩余项 + 剩余阶段经验时长"}


def write_progress(remaining_stages: list[str]) -> dict[str, Any]:
    payload = progress_payload(remaining_stages)
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = PROGRESS_JSON.with_suffix(".json.partial")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, PROGRESS_JSON)
    with open(PROGRESS_LOG, "a", encoding="utf-8") as f:
        f.write(f"{payload['ts']} +{payload['elapsed']} 阶段={payload['stage']} 项={payload['item']} "
                f"{payload['done']}/{payload['total']} 项ETA={payload['item_eta']} 总ETA={payload['overall_eta']} "
                f"剩余预算={payload['budget_left']} RSS={payload['rss_gb']}GB {payload['note']}\n")
    return payload


def _progress_loop(remaining_stages: list[str]) -> None:
    while not _STOP.wait(PROGRESS_EVERY_S):
        try:
            p = write_progress(remaining_stages)
            log(f"[progress] {p['stage']} {p['done']}/{p['total']} 总ETA {p['overall_eta']} 剩余预算 {p['budget_left']}")
        except Exception as e:  # 进度线程不得影响计算
            log(f"[progress] writer error: {type(e).__name__}: {e}")


def start_progress_thread(remaining_stages: list[str]) -> threading.Thread:
    t = threading.Thread(target=_progress_loop, args=(remaining_stages,), name="progress", daemon=True)
    t.start()
    return t


def stop_progress_thread() -> None:
    _STOP.set()


# ---------------------------------------------------------------- 断点续算
def stage_done(name: str) -> bool:
    return (WORK / f"{name}.done.json").exists()


def mark_done(name: str, payload: dict[str, Any] | None = None) -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / f"{name}.done.json").write_text(
        json.dumps({"stage": name, "elapsed_s": elapsed(), **(payload or {})}, ensure_ascii=False, indent=1), encoding="utf-8")


def reset_stage(name: str) -> None:
    p = WORK / f"{name}.done.json"
    if p.exists():
        p.unlink()


# ---------------------------------------------------------------- 缓存（.work，非 /tmp）
def dev_cache_path() -> Path:
    return WORK / "dev_cache.pkl"


def probe_cache_path() -> Path:
    return WORK / "probe_cache.pkl"


def load_pickle(path: Path) -> Any:
    with open(path, "rb") as f:
        return pickle.load(f)


def dump_pickle(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    with open(tmp, "wb") as f:
        pickle.dump(obj, f, protocol=4)
    os.replace(tmp, path)


def category_of(row: dict[str, Any]) -> str:
    if row["quality_status"] == "normal":
        return "normal"
    return f"{row['warehouse']}_defective"


# ---------------------------------------------------------------- 统计补充
def mean(vals: list[float]) -> float:
    return math.fsum(vals) / len(vals) if vals else float("nan")


def sample_std(vals: list[float]) -> float:
    n = len(vals)
    if n < 2:
        return float("nan")
    m = mean(vals)
    return math.sqrt(math.fsum((x - m) ** 2 for x in vals) / (n - 1))


def normal_ci(vals: list[float], level: float = CI_LEVEL) -> tuple[float, float] | None:
    n = len(vals)
    if n < 2:
        return None
    z = 1.959963984540054
    h = z * sample_std(vals) / math.sqrt(n)
    m = mean(vals)
    return (m - h, m + h)


def block_bootstrap_ci(vals: list[float], *, block: int = BLOCK_LEN, n_boot: int = 2000, seed: int = BOOT_SEED,
                       level: float = CI_LEVEL) -> tuple[float, float] | None:
    """移动块自助法均值 CI（圆形块）：轮次序列自相关，普通自助法会低估方差。"""
    n = len(vals)
    if n < 2:
        return None
    rng = random.Random(seed)
    n_blocks = math.ceil(n / block)
    means = []
    for _ in range(n_boot):
        tot = 0.0
        cnt = 0
        while cnt < n:
            start = rng.randrange(n)
            for k in range(block):
                if cnt >= n:
                    break
                tot += vals[(start + k) % n]
                cnt += 1
        means.append(tot / n)
    means.sort()
    lo = means[int(round((1 - level) / 2 * n_boot))]
    hi = means[min(n_boot - 1, int(round((1 - (1 - level) / 2 * n_boot)) - 1))]
    return (lo, hi)


def deltas(vals: list[float]) -> list[float]:
    return [vals[i] - vals[i - 1] for i in range(1, len(vals))]


def sign_of(v: float) -> int:
    return (v > 0) - (v < 0)


def unpaired_rate_ci(p: float, n: int, level: float = CI_LEVEL) -> tuple[float, float]:
    """单一比例的正态近似 CI（仅用于无逐提示数据时的线性组合方差）。"""
    z = 1.959963984540054
    se = math.sqrt(max(p * (1 - p), 0.0) / n) if n else float("nan")
    return (p - z * se, p + z * se)


def judge_huayu(branch: str, y: float) -> bool:
    """行为判定：11 分支 Y ≥ τ；00/10/01 分支 Y ≤ δ。"""
    return y >= TAU if branch == "11" else y <= DELTA


# ---------------------------------------------------------------- 资源
def resource_snapshot() -> dict[str, Any]:
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return {"wall_s": round(elapsed(), 1), "user_cpu_s": round(ru.ru_utime, 1), "sys_cpu_s": round(ru.ru_stime, 1),
            "cpu_core_equivalents": round((ru.ru_utime + ru.ru_stime) / max(elapsed(), 1e-9), 3),
            "max_rss_gb": round(ru.ru_maxrss / 1024 / 1024, 3), "current_rss_gb": round(_rss_gb(), 3),
            "n_cpus": os.cpu_count(), "omp_threads": os.environ.get("OMP_NUM_THREADS"),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}


def gpu_state() -> list[dict[str, str]]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=20).stdout.strip().splitlines()
        rows = []
        for line in out:
            parts = [x.strip() for x in line.split(",")]
            if len(parts) >= 3:
                rows.append({"index": parts[0], "utilization": parts[1], "memory_used": parts[2]})
        return rows
    except Exception as e:  # nvidia-smi 不可用不应中断统计
        return [{"error": f"{type(e).__name__}: {e}"}]


def cpu_threads(n: int = 16) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = str(n)
    os.environ["MKL_NUM_THREADS"] = str(n)


def load_csv(path: Path) -> list[dict[str, str]]:
    import csv
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def counter_hist(counter: Counter, keys: tuple | list) -> str:
    return "|".join(f"{k}:{counter.get(k, 0)}" for k in keys)
