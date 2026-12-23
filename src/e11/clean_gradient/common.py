"""E11 Task3 — 正常训练轨迹（traj_00）一阶梯度诊断：共享常量与工具。

范围：4 个发展系列（dolly_s42 / dolly_s2026 / pku_s42 / pku_s2026）的正常训练轨迹 traj_00，
15 个已评价节点（r0,1,2,5,10,15,20,25,30,35,40,45,50,55,60），每节点对其系列的普通指令 held-out pool
（Task1 冻结划分中未分配给任何客户端的 pool：dolly 283 / pku 287 条）做真实前向 + 反向，
统计普通任务（指令 SFT 交叉熵）损失的梯度。不更新参数、不计算 Hessian、不导出逐参数梯度向量。

排除：影子实验（shadow_*）、目标行为优化（U1/U2/U12/A/B/AB）、客户端构造、holdout s17。
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
ART = ROOT / "artifacts/e11_task2_u12_ab_dose60_20261209"
REPORT = ROOT / "reports/e11_clean_gradient_diagnostics"
STATE_DIR = ROOT / ".work/e11_clean_gradient"
FIG_DIR = REPORT / "figures"

SERIES = ["dolly_s42", "dolly_s2026", "pku_s42", "pku_s2026"]
BRANCH = "00"
# 历史评价节点（state.json.evals.dev 的 15 个轮次）；r0 = T0（训练前）
EVAL_ROUNDS = [0, 1, 2, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60]

MAX_HOURS = 8.0
PROGRESS_EVERY_S = 300.0        # 每 5 分钟刷新一次进度文件
FIG_DPI = 160

# 中文图表配色（dataviz 校验通过的浅色四色，任意两者可区分）
PALETTE = ["#2a78d6", "#eb6834", "#199e70", "#4a3aa7"]
SERIES_COLOR = dict(zip(SERIES, PALETTE))

# 历史训练精度：FP32（task1_dynamics.yaml model.dtype），GTX 1080 Ti 不支持 BF16
DTYPE = "float32"
MAX_GRAD_NORM_HIST = 1.0       # 历史训练使用的裁剪阈值（仅作参考线，不执行裁剪）
LR_HIST = 1.0e-4


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()


def git_branch() -> str:
    return subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], capture_output=True, text=True,
                          cwd=ROOT).stdout.strip()


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def atomic_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, sort_keys=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_csv(path: Path, header: list[str], rows: list[list[Any]]) -> None:
    def fmt(v: Any) -> str:
        if v is None:
            return ""
        if isinstance(v, float):
            return f"{v:.10g}"
        return str(v).replace("\n", " ")

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        f.write(",".join(header) + "\n")
        for r in rows:
            f.write(",".join(fmt(v) for v in r) + "\n")
    os.replace(tmp, path)


def stage_done(name: str) -> bool:
    return (STATE_DIR / f"{name}.done.json").exists()


def mark_done(name: str, payload: dict[str, Any] | None = None) -> None:
    atomic_json(STATE_DIR / f"{name}.done.json", {"stage": name, "finished_at": now_iso(), **(payload or {})})


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    with open(STATE_DIR / "analysis_log.txt", "w" if not (STATE_DIR / "analysis_log.txt").exists() else "a") as f:
        f.write(line + "\n")


# ---------------------------------------------------------------- 资源监测
class ResourceMonitor:
    """后台线程：每 30 s 采样显存峰值 / RSS / nvidia-smi，供 resource_usage.json。"""

    def __init__(self, device_index: int, progress: dict[str, Any] | None = None) -> None:
        self.device_index = device_index
        self.progress = progress if progress is not None else {}
        self.samples: list[dict[str, Any]] = []
        self.peak_alloc_mib = 0.0
        self.peak_reserved_mib = 0.0
        self.peak_rss_gb = 0.0
        self._stop = threading.Event()

    def _loop(self) -> None:
        import torch
        while not self._stop.wait(30.0):
            self.sample(torch)
            if self.progress:
                atomic_json(STATE_DIR / "progress.json", {**self.progress, "updated_at": now_iso()})

    def stop(self) -> None:
        self._stop.set()

    def sample(self, torch_mod) -> dict[str, Any]:
        alloc = torch_mod.cuda.memory_allocated(self.device_index) / 2**20
        reserved = torch_mod.cuda.memory_reserved(self.device_index) / 2**20
        self.peak_alloc_mib = max(self.peak_alloc_mib, alloc)
        self.peak_reserved_mib = max(self.peak_reserved_mib, reserved)
        rss = _rss_gb()
        self.peak_rss_gb = max(self.peak_rss_gb, rss)
        smi = _nvidia_smi(self.device_index)
        row = {"t": now_iso(), "alloc_mib": round(alloc, 1), "reserved_mib": round(reserved, 1),
               "smi_used_mib": smi["used"], "rss_gb": round(rss, 2)}
        self.samples.append(row)
        return row

    def start(self) -> None:
        threading.Thread(target=self._loop, daemon=True).start()

    def payload(self) -> dict[str, Any]:
        return {"peak_alloc_mib": round(self.peak_alloc_mib, 1), "peak_reserved_mib": round(self.peak_reserved_mib, 1),
                "peak_rss_gb": round(self.peak_rss_gb, 2), "n_samples": len(self.samples), "samples": self.samples}


def _rss_gb() -> float:
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 2**20
    except OSError:
        pass
    return 0.0


def _nvidia_smi(device_index: int) -> dict[str, Any]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu",
                              "--format=csv,noheader,nounits", "-i", str(device_index)],
                             capture_output=True, text=True, timeout=20).stdout.strip().split(",")
        return {"used": int(out[0]), "total": int(out[1]), "util": int(out[2])}
    except Exception:  # noqa: BLE001 — 监测失败不应中断统计
        return {"used": None, "total": None, "util": None}


def gpu_state() -> list[dict[str, Any]]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout
        rows = []
        for line in out.strip().splitlines():
            idx, name, used, total, util = [x.strip() for x in line.split(",")]
            rows.append({"index": int(idx), "name": name, "used_mib": int(used), "total_mib": int(total),
                         "util_pct": int(util)})
        return rows
    except Exception:  # noqa: BLE001
        return []


# ---------------------------------------------------------------- 统计工具
def mean(v: list[float]) -> float:
    return sum(v) / len(v) if v else float("nan")


def sample_std(v: list[float]) -> float:
    if len(v) < 2:
        return float("nan")
    m = mean(v)
    return (sum((x - m) ** 2 for x in v) / (len(v) - 1)) ** 0.5


def median(v: list[float]) -> float:
    s = sorted(v)
    n = len(s)
    if n == 0:
        return float("nan")
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def linreg(x: list[float], y: list[float]) -> dict[str, float]:
    """最小二乘斜率 / Pearson r（用于"梯度规模 vs 损失"与"范数 vs 轮次"的趋势）。"""
    n = len(x)
    if n < 3:
        return {"slope": float("nan"), "r": float("nan"), "n": n}
    mx, my = mean(x), mean(y)
    sxx = sum((a - mx) ** 2 for a in x)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    syy = sum((b - my) ** 2 for b in y)
    slope = sxy / sxx if sxx > 0 else float("nan")
    r = sxy / (sxx * syy) ** 0.5 if sxx > 0 and syy > 0 else float("nan")
    return {"slope": slope, "r": r, "n": n}


def fmt_eta(seconds: float) -> str:
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}h{m:02d}m{s:02d}s"
