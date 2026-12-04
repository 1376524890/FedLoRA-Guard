"""Read-only CPU geometry audit of actual same-start LoRA uploads."""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import statistics
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.e11.task2_continuous_ab import split as sp
from src.e11.task2_continuous_ab.config import ROOT, load_cfg, resolve_path, sha256_file
from src.e11.task2_continuous_ab.engine import verify_committed_upload
from src.e11.task2_continuous_ab.evaluate import verify_shadow_clean_evidence
from src.e11.task2_continuous_ab.inputs import ContinuousInputs, code_fingerprint, load_flat_checked
from src.e11.task2_continuous_ab.projection_precheck_run import input_audit
from src.e11.task2_protocol import algebra as alg
from src.io import state_digest

NAMES = ["U"] + [f"N{i}" for i in range(1, 10)]
PAIRS = list(itertools.combinations(range(1, 10), 2))
OUT = ROOT / "reports/e11_task2_update_geometry_20261204"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def summary(values):
    v = [float(x) for x in values]
    require(bool(v) and all(math.isfinite(x) for x in v), "Empty or nonfinite metric")
    return {"min": min(v), "median": statistics.median(v), "max": max(v),
            "mean": statistics.fmean(v), "std": statistics.stdev(v) if len(v) > 1 else 0.0,
            "count": len(v)}


def source_data(cfg, mode):
    inputs = ContinuousInputs(cfg, cfg["series"])
    if mode == "historical":
        audit, same, G, U, N = input_audit(cfg, inputs)
        return audit, G, [U, *[N[n] for n in NAMES[1:]]], same["flats"]
    spec = cfg["historical"]["shadow_G"]
    r = int(spec["plan_round"])
    path = resolve_path(spec["path"])
    sha = spec["sha256"]
    require(sha256_file(path) == sha, "Shadow G hash mismatch")
    evidence = verify_shadow_clean_evidence(cfg)
    require(evidence["pass"] is True, "Shadow G clean evidence failed")
    directory = resolve_path(cfg["paths"]["artifacts_root"]) / cfg["series"] / f"shadow_r{r:03d}" / "uploads"
    require(directory.is_dir(), f"Missing committed shadow uploads: {directory}")
    dataset_hash = inputs.dataset_hash()
    fingerprint = code_fingerprint()
    flats, records = {}, {}
    for name in NAMES:
        actual = "U_for_D" if name == "U" else name
        idx = 0 if name == "U" else int(name[1:])
        role = "U" if name == "U" else "N"
        tensor = directory / f"{actual}.safetensors"
        meta_path = directory / f"{actual}.meta.json"
        meta = verify_committed_upload(tensor, meta_path, expected_start_sha256=sha,
                                       expected_sample_ids=inputs.expected_ids(role, idx, r))
        ident = meta["identity"]
        require(meta["role"] == role and int(meta["client_index"]) == idx
                and int(meta["round"]) == r and meta["constructed"] is False
                and meta["aggregated"] is True, f"Unexpected upload metadata: {actual}")
        require(ident["series"] == inputs.series and ident["branch"] == "shadow"
                and int(ident["round"]) == r and ident["name"] == actual
                and ident["trainer_cfg_hash"] == inputs.tcfg["_hash"]
                and ident["dataset_hash"] == dataset_hash
                and ident["code_fingerprint"] == fingerprint,
                f"Shadow training identity mismatch: {actual}")
        flats[name] = load_flat_checked(tensor, meta["sha256"])
        require(state_digest(flats[name]) == meta["state_digest"], f"State digest mismatch: {actual}")
        records[name] = {"path": str(tensor), "sha256": meta["sha256"],
                         "meta_sha256": sha256_file(meta_path), "start_sha256": sha}
    G = alg.to_pairs(load_flat_checked(path, sha))
    audit = {"trajectory": "clean shadow G_00", "round": r, "G_round": r - 1,
             "files": {"G": {"path": str(path), "sha256": sha}, **records},
             "clean_evidence": evidence, "all_uploads_start_at_G": True}
    return audit, G, [alg.to_pairs(flats[n]) for n in NAMES], flats


def validate_models(G, models, rank):
    require(len(G) == 196, f"Expected 196 modules, got {len(G)}")
    for label, X in zip(["G", *NAMES], [G, *models]):
        require(set(X) == set(G), f"Module mismatch: {label}")
        for m in G:
            p, q = X[m]
            require(p.shape == G[m][0].shape and q.shape == G[m][1].shape
                    and p.shape[0] == rank and q.shape[1] == rank
                    and p.dtype == torch.float32 and q.dtype == torch.float32
                    and bool(torch.isfinite(p).all()) and bool(torch.isfinite(q).all()),
                    f"Invalid factor shape/rank/dtype/value: {label}/{m}")


def checked_gram(K):
    K = np.asarray(K, dtype=np.float64)
    require(K.shape == (10, 10) and np.isfinite(K).all(), "Invalid Gram matrix")
    scale = float(np.max(np.abs(K)))
    require(scale > 0 and np.max(np.abs(K - K.T)) <= 1e-10 * scale,
            "Zero or asymmetric Gram matrix")
    K = (K + K.T) / 2
    require(float(np.linalg.eigvalsh(K)[0]) >= -1e-8 * scale,
            "Gram matrix is not positive semidefinite")
    return K


def norms(K):
    require(float(np.min(np.diag(K))) >= -1e-10 * float(np.max(np.abs(K))),
            "Negative squared norm")
    return np.sqrt(np.maximum(np.diag(K), 0))


def cosines(K):
    n = norms(K)
    require(bool(np.all(n > 0)), "Zero update: cosine undefined")
    C = K / np.outer(n, n)
    require(float(np.max(np.abs(C))) <= 1 + 1e-8, "Cosine outside valid range")
    return np.clip(C, -1, 1)


def lengths(K, weights):
    w = np.asarray(weights, dtype=np.float64)
    z = float(w @ K @ w)
    tol = 1e-8 * float(np.max(np.abs(K))) * float(np.sum(np.abs(w))) ** 2
    require(z >= -tol, "Negative squared distance beyond numerical tolerance")
    return math.sqrt(max(z, 0.0))


def gram_data(G, models, scaling):
    matrices = {k: np.zeros((10, 10), dtype=np.float64) for k in ("effective", "P", "Q")}
    modules = []
    for m in sorted(G):
        effective = sp.stream_metrics([{m: X[m]} for X in models],
                                      {m: G[m]}, scaling)["gram"].numpy()
        local = {"effective": effective}
        for label, k in (("P", 0), ("Q", 1)):
            D = torch.stack([(X[m][k].double() - G[m][k].double()).reshape(-1)
                             for X in models])
            local[label] = (D @ D.T).numpy()
        for label, K in local.items():
            matrices[label] += K
            n = norms(K)
            med = float(np.median(n[1:]))
            row = {"module": m, "space": label, "U_norm": float(n[0]),
                   "normal_min": float(n[1:].min()), "normal_median": med,
                   "normal_max": float(n[1:].max()),
                   "U_over_normal_median": float(n[0] / med) if med > 0 else None}
            if np.all(n > 0):
                C = cosines(K)
                row["U_normal_cosine_mean"] = float(C[0, 1:].mean())
                row["normal_pair_cosine_mean"] = float(np.mean([C[i, j] for i, j in PAIRS]))
            else:
                row["U_normal_cosine_mean"] = row["normal_pair_cosine_mean"] = None
            modules.append(row)
    return {k: checked_gram(v) for k, v in matrices.items()}, modules


def projection(K, fit):
    # Uncentered PCA / SVD of actual updates: origin is zero update.
    # Small Gram eigensystem avoids materializing the full model vectors.
    F = K[np.ix_(fit, fit)]
    eigen, V = np.linalg.eigh(F)
    order = np.argsort(eigen)[::-1]
    eigen, V = eigen[order], V[:, order]
    require(eigen[2] > 1e-12 * eigen[0], "Fitting update span has fewer than three stable dimensions")
    V = V[:, :3].copy()
    for k in range(3):
        if V[np.argmax(np.abs(V[:, k])), k] < 0:
            V[:, k] *= -1
    Z = K[:, fit] @ (V / np.sqrt(eigen[:3]))
    require(np.allclose(Z[fit].T @ Z[fit], np.diag(eigen[:3]), rtol=1e-8,
                        atol=1e-8 * eigen[0]), "Projection energy cross-check failed")
    captured = np.sum(Z * Z, axis=1) / np.diag(K)
    require(np.all(captured >= -1e-8) and np.all(captured <= 1 + 1e-8),
            "Projection energy exceeds original norm")
    return {"fit": [NAMES[i] for i in fit], "coordinates": Z.tolist(),
            "component_energy_fraction": (eigen[:3] / np.trace(F)).tolist(),
            "total_fit_energy_fraction": float(eigen[:3].sum() / np.trace(F)),
            "individual_energy_fraction": dict(zip(NAMES, np.clip(captured, 0, 1).tolist()))}


def geometry(K):
    n = norms(K)
    C = cosines(K)
    E = np.eye(10)
    distances = np.array([[lengths(K, E[i] - E[j]) for j in range(10)] for i in range(10)])
    rows = []
    for i, name in enumerate(NAMES):
        refs = [j for j in range(1, 10) if j != i]
        center = E[refs].mean(axis=0)
        rows.append({"client": name, "norm": float(n[i]), "reference_count": len(refs),
                     "mean_normal_cosine": float(C[i, refs].mean()),
                     "mean_normal_distance": float(distances[i, refs].mean()),
                     "distance_to_normal_center": lengths(K, E[i] - center)})
    sums = [lengths(K, E[i] + E[j]) for i, j in PAIRS]
    return {"norms": dict(zip(NAMES, n.tolist())), "cosine": C.tolist(),
            "distance": distances.tolist(), "clients": rows,
            "normal_norm": summary(n[1:]),
            "U_normal_cosine": summary(C[0, 1:]),
            "normal_pair_cosine": summary([C[i, j] for i, j in PAIRS]),
            "U_normal_distance": summary(distances[0, 1:]),
            "normal_pair_distance": summary([distances[i, j] for i, j in PAIRS]),
            "normal_leave_one_out_center_distance": summary([r["distance_to_normal_center"] for r in rows[1:]]),
            "normal_pair_sum_norm": summary(sums),
            "normal_pair_cancellation": summary([v / (n[i] + n[j]) for v, (i, j) in zip(sums, PAIRS)]),
            "normal_pair_sum_distance_to_U": summary([lengths(K, E[i] + E[j] - E[0]) for i, j in PAIRS])}


def plot_vectors(proj, target, label):
    Z = np.array(proj["coordinates"])
    fig = plt.figure(figsize=(12, 6), constrained_layout=True)
    bound = float(np.max(np.abs(Z))) * 1.2
    for number, (elev, azim) in enumerate(((23, -55), (38, 35)), 1):
        ax = fig.add_subplot(1, 2, number, projection="3d")
        for i, (x, y, z) in enumerate(Z):
            color = "#d62728" if i == 0 else "#2878b5"
            ax.quiver(0, 0, 0, x, y, z, color=color, linewidth=2 if i == 0 else 1.2,
                      arrow_length_ratio=0.12)
            ax.scatter([x], [y], [z], color=color, s=18)
            ax.text(x, y, z, NAMES[i], color=color, fontsize=8)
        ax.set(xlim=(-bound, bound), ylim=(-bound, bound), zlim=(-bound, bound),
               xlabel="PC1", ylabel="PC2", zlabel="PC3")
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=elev, azim=azim)
    fig.suptitle(f"{label} | fitted energy {proj['total_fit_energy_fraction']:.1%} | "
                 f"U retained {proj['individual_energy_fraction']['U']:.1%}")
    fig.savefig(target, dpi=180)
    plt.close(fig)


def plot_metrics(result, target):
    C = np.array(result["cosine"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    a.bar(NAMES, [result["norms"][n] for n in NAMES],
          color=["#d62728"] + ["#2878b5"] * 9)
    a.axhspan(result["normal_norm"]["min"], result["normal_norm"]["max"], color="#2878b5", alpha=.12)
    a.set_title("Update norm (normal min-max shaded)")
    a.set_ylabel("L2 norm")
    im = b.imshow(C, cmap="coolwarm", vmin=-1, vmax=1)
    b.set_xticks(range(10), NAMES, rotation=45)
    b.set_yticks(range(10), NAMES)
    for i in range(10):
        for j in range(10):
            b.text(j, i, f"{C[i,j]:.2f}", ha="center", va="center", fontsize=7)
    b.set_title("Full-dimensional cosine")
    fig.colorbar(im, ax=b)
    fig.savefig(target, dpi=180)
    plt.close(fig)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report(data):
    lines = ["# E11 Task2：真实客户端更新几何分析", "",
             f"- 数据来源：{data['mode']}；系列：{data['series']}；轮次：{data['audit']['round']}",
             f"- G SHA256：{data['audit']['files']['G']['sha256']}",
             "- 全部数据来自同一个起点；未训练、未生成拆分、未调整检测规则。",
             "- 历史 U 轨迹和干净影子轨迹必须独立解释。", "",
             "## 原始高维空间统计", "",
             "| 比较空间 | U 范数 | 正常最小/中位/最大 | U 对正常余弦（范围/中位） | 正常两两余弦（范围/中位） |",
             "|---|---:|---|---|---|"]
    def fmt(v):
        return f"{v['min']:.4f} / {v['median']:.4f} / {v['max']:.4f}"
    for label, v in data["spaces"].items():
        lines.append(f"| {label} | {v['norms']['U']:.4f} | {fmt(v['normal_norm'])} | "
                     f"{fmt(v['U_normal_cosine'])} | {fmt(v['normal_pair_cosine'])} |")
    v = data["spaces"]["effective"]
    lines += ["", "## 有效更新：逐客户端比较", "",
              "| 客户端 | 范数 | 对正常平均余弦 | 对正常平均距离 | 到正常中心距离 |",
              "|---|---:|---:|---:|---:|"]
    for row in v["clients"]:
        lines.append(f"| {row['client']} | {row['norm']:.5f} | {row['mean_normal_cosine']:.5f} | "
                     f"{row['mean_normal_distance']:.5f} | {row['distance_to_normal_center']:.5f} |")
    lines += ["", "正常客户端的参考中心排除自身（8 个），U 使用 9 个正常客户端。仅为描述性比较。",
              "", "## 正常客户端的 36 组两两关系", "",
              f"- 两两距离最小/中位/最大：{fmt(v['normal_pair_distance'])}",
              f"- 两两加和范数最小/中位/最大：{fmt(v['normal_pair_sum_norm'])}",
              f"- 两两加和与 U 距离最小/中位/最大：{fmt(v['normal_pair_sum_distance_to_U'])}",
              f"- 两两抵消程度（和的范数除以范数和）：{fmt(v['normal_pair_cancellation'])}",
              "有限样本的组合统计仅作描述；不能证明整个正常更新分布的可行性。",
              "", "## 三维向量图", "",
              "![全体向量投影](vectors_all.png)", "",
              "![正常向量拟合的投影](vectors_normal.png)", "",
              "![范数与余弦](effective_metrics.png)", "",
              "| 投影 | 拟合集合保留能量 | U 保留能量 |",
              "|---|---:|---:|"]
    for name, p in data["projections"].items():
        lines.append(f"| {name} | {p['total_fit_energy_fraction']:.2%} | {p['individual_energy_fraction']['U']:.2%} |")
    lines += ["", "投影采用未中心化 PCA，原点为零更新。三维结果仅用于展示，判读以原始空间为准。",
              "", "## 服务器聚合复核", "",
              f"- U 分支真实 FedAvg 上传数：{data['aggregation']['U_upload_count']}。",
              f"- 冻结 11 分支上传数：{data['aggregation']['AB_upload_count']}。",
              "- 当前运行仅复算 U 分支；11 分支没有新增上传，因此不计算其效果。",
              f"- U 聚合复算状态摘要：{data['aggregation']['U_state_digest']}。",
              f"- 历史聚合状态一致：{data['aggregation']['historical_state_digest_equal']}。",
              f"- 历史聚合张量逐项完全一致：{data['aggregation']['historical_bitwise_tensor_equal']}。",
              "", "## 解释限制", "",
              "九个正常客户端的同轮统计不能直接转换成检测准确率、误报率或显著性结论；"
              "本实验不评价模型行为、不运行检测器、不构造新客户端更新。", ""]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["historical", "shadow"], default="historical")
    parser.add_argument("--cpu-threads", type=int, default=16)
    args = parser.parse_args(argv)
    require(args.cpu_threads > 0, "cpu-threads must be positive")
    torch.set_num_threads(args.cpu_threads)
    cfg = load_cfg()
    require(cfg["execution"]["enabled"] is False, "Formal training switch must remain false")
    lora = cfg["model"]["lora"]
    require(int(lora["rank"]) == 8 and int(lora["alpha"]) == 16 and float(lora["scale"]) == 2.0
            and float(lora["scale"]) == int(lora["alpha"]) / int(lora["rank"]),
            "LoRA must be rank=8, alpha=16, scale=alpha/rank=2 (both sources)")
    audit, G, models, flats = source_data(cfg, args.source)
    validate_models(G, models, int(cfg["model"]["lora"]["rank"]))
    K, modules = gram_data(G, models, float(cfg["model"]["lora"]["scale"]))
    spaces = {key: geometry(value) for key, value in K.items()}
    projections = {"all": projection(K["effective"], list(range(10))),
                   "normal": projection(K["effective"], list(range(1, 10)))}
    agg = sp.server_aggregate([flats[n] for n in NAMES], 10)
    digest = state_digest(agg)
    historical_equal = None
    bitwise_equal = None
    if args.source == "historical":
        src = cfg["historical"]["math_check_source"]
        archived = load_flat_checked(resolve_path(src["dir"]) / f"global_{int(src['round']):03d}.safetensors",
                                     src["aggregate_sha256"])
        # §三.6：张量逐项完全一致（键集 + 逐张量 torch.equal），state_digest 作为第二口径同时记录
        bitwise_equal = sorted(archived) == sorted(agg) and all(torch.equal(agg[k], archived[k]) for k in archived)
        historical_equal = state_digest(archived) == digest
        require(historical_equal and bitwise_equal, "Replayed U FedAvg differs from archived state")
    data = {"mode": args.source, "series": cfg["series"], "audit": audit,
            "spaces": spaces, "gram": {k: v.tolist() for k, v in K.items()},
            "projections": projections, "aggregation": {
                "U_upload_count": cfg["federated"]["n_uploads"]["U"],
                "AB_upload_count": cfg["federated"]["n_uploads"]["11"],
                "U_state_digest": digest, "historical_state_digest_equal": historical_equal,
                "historical_bitwise_tensor_equal": bitwise_equal}}
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    target = OUT / cfg["series"] / args.source / timestamp
    target.mkdir(parents=True, exist_ok=False)
    write_json(target / "geometry.json", data)
    write_csv(target / "per_module.csv", modules)
    write_csv(target / "clients.csv", [{"space": key, **row} for key, v in spaces.items() for row in v["clients"]])
    write_csv(target / "pairwise.csv", [{"space": key, "left": NAMES[i], "right": NAMES[j],
                                       "cosine": v["cosine"][i][j], "distance": v["distance"][i][j]}
                                      for key, v in spaces.items()
                                      for i, j in itertools.combinations(range(10), 2)])
    plot_vectors(projections["all"], target / "vectors_all.png", "All clients fit")
    plot_vectors(projections["normal"], target / "vectors_normal.png", "Normal clients fit")
    plot_metrics(spaces["effective"], target / "effective_metrics.png")
    (target / "RESULTS.md").write_text(report(data), encoding="utf-8")
    write_json(target / "run_manifest.json", {
        "status": "complete", "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "config_sha256": cfg["_sha256"], "source_sha256": sha256_file(Path(__file__)),
        "torch": torch.__version__, "numpy": np.__version__, "matplotlib": matplotlib.__version__,
        "cpu_threads": args.cpu_threads, "source": args.source,
        "outputs": {p.name: sha256_file(p) for p in sorted(target.iterdir()) if p.is_file()}})
    print(target / "RESULTS.md", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
