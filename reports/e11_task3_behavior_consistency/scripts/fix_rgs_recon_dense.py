#!/usr/bin/env python3
"""RGS 上传层有效权重重构误差的稠密 float64 精确复核（低秩四阶和存在大数相消）。

仅对 4 个系列的 RGS A/B 与影子 U1/U2/G 上传执行逐模块稠密计算，更新
logs/work/param_decomp_reconstruction.csv 中 method==RGS 行的 W 指标。
"""
from __future__ import annotations

import csv
import math
import sys
import time
from pathlib import Path

ROOT = Path("/home/marktom/FedLoRA-Guard-beh")
sys.path.insert(0, str(ROOT / "reports/e11_task3_behavior_consistency/scripts"))
import common as C
import numpy as np
from safetensors.numpy import load_file

WORK = C.OUT / "logs/work"


def main() -> None:
    rows = list(csv.DictReader(open(WORK / "param_decomp_reconstruction.csv", encoding="utf-8")))
    fields = list(rows[0].keys())
    for s in C.SERIES:
        t0 = time.time()
        A = C.adapter_factors(load_file(str(C.RGS / s / "A.safetensors")))[1]
        B = C.adapter_factors(load_file(str(C.RGS / s / "B.safetensors")))[1]
        sh = C.shadow_dir(s) / "uploads"
        U1 = C.adapter_factors(load_file(str(sh / "U1.safetensors")))[1]
        U2 = C.adapter_factors(load_file(str(sh / "U2.safetensors")))[1]
        G = C.adapter_factors(load_file(str(C.global_adapter_path(s, "11", C.SHADOW_G_ROUND[s]))))[1]
        ixx = iyy = idiff = 0.0
        for m in range(len(A)):
            Wa = A[m][0] @ A[m][1]
            Wb = B[m][0] @ B[m][1]
            W1 = U1[m][0] @ U1[m][1]
            W2 = U2[m][0] @ U2[m][1]
            Wg = G[m][0] @ G[m][1]
            Ws_m = Wa + Wb - 2.0 * Wg
            Ws_u = W1 + W2 - 2.0 * Wg
            Wd = (Wa + Wb) - (W1 + W2)
            ixx += float(np.sum(Ws_m * Ws_m))
            iyy += float(np.sum(Ws_u * Ws_u))
            idiff += float(np.sum(Wd * Wd))
        scale2 = 4.0
        ixx *= scale2; iyy *= scale2; idiff *= scale2
        nx, ny, d = math.sqrt(ixx), math.sqrt(iyy), math.sqrt(idiff)
        ixy = 0.5 * (ixx + iyy - idiff)
        c = max(-1.0, min(1.0, ixy / (nx * ny)))
        e = d / ny
        r = nx / ny
        for row in rows:
            if row["series"] == s and row["method"] == "RGS":
                row["upload_joint_C_W"] = repr(c)
                row["upload_joint_E_W"] = repr(e)
                row["upload_joint_R_W"] = repr(r)
                row["upload_joint_D_W"] = repr(d)
                row["sum_norm_model_W"] = repr(nx)
                row["sum_norm_U_W"] = repr(ny)
                row["recon_method_W"] = "dense_float64_all_196_modules"
        print(f"[rgs-recon] {s}: E={e:.6e} C={c:.12f} R={r:.6f} ({time.time()-t0:.1f}s)", flush=True)
    if "recon_method_W" not in fields:
        fields.append("recon_method_W")
    with open(WORK / "param_decomp_reconstruction.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print("[rgs-recon] updated param_decomp_reconstruction.csv", flush=True)


if __name__ == "__main__":
    main()
