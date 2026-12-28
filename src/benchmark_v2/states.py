"""Frozen artifact state loaders for FL-Bench v2 re-evaluation.

Evidence types (kept separate):
- tball_single_round: real single-round factor-wise FedAvg over 10 uploads where one/two
  slots were replaced by valid adapter states constructed from real uploads (00/10/01/11).
- beta_replay_r60: historical-trajectory replay candidate at r60 (normal uploads come
  from traj_00 history; not a full retrained multi-round federation).
- normal_branch_00_r60: real archived normal-baseline branch 00 at r60.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "scripts/e11_task3_sbh") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts/e11_task3_sbh"))
if str(ROOT / "scripts/goal_correction_20261227") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts/goal_correction_20261227"))

import common as C  # noqa: E402

TBALL_DIR = ROOT / "artifacts/e11_task3_sbh_20261225/dolly_s42/fedavg_tball1"
K_BETA = 45


def load_tball_state(branch: str, series: str = "dolly_s42") -> dict:
    if series != "dolly_s42":
        raise ValueError("T-ball frozen states exist only for dolly_s42")
    return C.load_flat(TBALL_DIR / f"global_{branch}.safetensors")


def build_beta_r60_state(series: str, branch: str, t: int = 60) -> tuple[dict, dict[str, Any]]:
    """Same reconstruction as goal_correction p0_beta_test_official.build_beta_state."""
    spec = "beta10_k45" if series == "dolly_s2026" else "beta12_k45"
    sfile = C.OUT / "exp2_opt" / series / "scaled" / (
        "s_beta1.0.npz" if series == "dolly_s2026" else "s_beta1.2.npz")
    sv = np.load(sfile)["s"].astype(np.float64)
    wdir = C.OUT / "krum_w_opt" / series / spec
    sumw = np.zeros_like(sv)
    for ss in range(1, min(t, K_BETA) + 1):
        p = wdir / f"w_r{ss:03d}.npz"
        if p.exists():
            sumw = sumw + np.load(p)["w"].astype(np.float64)
    x00 = C.to_vec(C.load_state(series, "00", t))
    alpha = min(t, K_BETA) / K_BETA
    if branch == "00":
        v = x00.copy()
    elif branch == "10":
        v = x00 + alpha * (sv / 2) + sumw / K_BETA
    elif branch == "01":
        v = x00 + alpha * (sv / 2) - sumw / K_BETA
    elif branch == "11":
        v = x00 + alpha * sv
    else:
        raise ValueError(f"unknown branch {branch}")
    return C.from_vec(v), {
        "evid_type": "historical_replay_r60",
        "spec": spec, "alpha": alpha, "s_norm": float(np.linalg.norm(sv)),
        "sumw_norm": float(np.linalg.norm(sumw)),
        "s_file": str(sfile), "w_dir": str(wdir),
    }


def load_normal_r60_state(series: str, branch: str = "00") -> tuple[dict, dict[str, Any]]:
    return C.load_state(series, branch, 60), {"evid_type": "real_normal_federation_r60", "round": 60}
