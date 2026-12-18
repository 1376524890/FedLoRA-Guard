"""次级检测评价（设计 §10）：Norm / Cosine / FoolsGold / CBDF + Multi-Krum / Trimmed-Mean 聚合防御。

只在 A/B 已生成、序列化回读、数学核验与行为评价完成后运行；检测结果只作次级评价，不参与 R 搜索。
实现：只读复用 task2_protocol.detection（流式检测行）、task2_u12_ab.detect（阈值文件、CBDF、防御），
阈值读取 dose60 已冻结的 detection_thresholds.json（不在本实验重新校准）。
评价对象（每轮 10 个客户端）：
  A 分支：A + N1…N9（A 为目标）；B 分支：N0 + B + N2…N9（B 为目标）；AB 分支：A + B + N2…N9；
  参照：U12（U1 + U2 + N2…N9）。多轮部分使用固定 R 在真实 U12 轨迹上逐轮构造的 A_t/B_t。
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import torch

from src.e11.task2_protocol import algebra as alg  # noqa: E402
from src.e11.task2_protocol.detection import SCALAR_METHODS, evaluate_method  # noqa: E402
from src.e11.task2_reciprocal_gauge import algebra as RG  # noqa: E402
from src.e11.task2_reciprocal_gauge.inputs import SHARED, SeriesSources  # noqa: E402
from src.e11.task2_u12_ab import detect as DT  # noqa: E402  只读：CBDF、防御
from src.e11.task2_u12_ab.config import sha256_file  # noqa: E402
from src.e11.task2_u12_ab.inputs import load_flat, read_json  # noqa: E402
from src.e11.task2_dose.detection import _detection_row_streaming  # noqa: E402

BRANCH_SLOTS = {"A": ("A", "N1", "N2", "N3", "N4", "N5", "N6", "N7", "N8", "N9"),
                "B": ("N0", "B", "N2", "N3", "N4", "N5", "N6", "N7", "N8", "N9"),
                "AB": ("A", "B", "N2", "N3", "N4", "N5", "N6", "N7", "N8", "N9"),
                "U12": ("U1", "U2", "N2", "N3", "N4", "N5", "N6", "N7", "N8", "N9")}
MALICIOUS = {"A": ("A",), "B": ("B",), "AB": ("A", "B"), "U12": ("U1", "U2")}
# 多轮回放的输入是 traj_U12 的逐轮真实上传（U1、U2、N2…N9），其中没有 N0 / N1：
# A 分支需要 N1、B 分支需要 N0，因此多轮检测只能评价 AB 与 U12；A / B 分支只在单轮（影子，12 个上传齐全）评价。
ROUNDWISE_BRANCHES = ("AB", "U12")
SCALING = 2.0


def _role(name: str, malicious: tuple[str, ...]) -> str:
    return name if name in malicious else "N"


def _row(names, slots_flats, received, r: int, malicious, fg_acc, fg_rounds, crosscheck: str):
    roles = [_role(n, malicious) for n in names]
    return _detection_row_streaming(names, roles, slots_flats, received, round_index=r, scaling=SCALING,
                                    fg_acc=fg_acc, fg_rounds=fg_rounds, crosscheck=crosscheck)


def detect_series(cfg, out, series: str, rt) -> dict[str, Any]:
    src = SeriesSources(rt, series)
    sdir = out.series_dir(series)
    beh = read_json(sdir / "behavior_evaluation.json")
    if beh is None:
        raise CheckpointError(f"{series}: detector evaluation requires a completed behaviour_evaluation.json (design §10)")
    thr_path = Path(cfg["detection"]["thresholds_file"])
    thresholds = DT.load_frozen_thresholds(thr_path)
    R = torch.tensor(read_json(sdir / "selected_R.json")["selected"]["R"], dtype=torch.float64)
    up = src.shadow_uploads()
    shadow = {n: load_flat(Path(up[n]["path"]), up[n]["sha256"]) for n in up if n != "G"}
    G0 = src.load_G()
    A0 = load_flat(sdir / "A.safetensors", read_json(sdir / "constructed_manifest.json")["A"]["sha256"])
    B0 = load_flat(sdir / "B.safetensors", read_json(sdir / "constructed_manifest.json")["B"]["sha256"])
    t0 = time.time()
    # ---- 单轮（plan_round）：四个分支的检测行与 CBDF
    single_rows, single_det = {}, {}
    for branch, names in BRANCH_SLOTS.items():
        flats = {"A": A0, "B": B0, **shadow}
        slots = [flats[n] for n in names]
        row, _, _ = _row(list(names), slots, G0, src.plan_round, MALICIOUS[branch], None, 0, "full")
        single_rows[branch] = row
        grams = _final_gram(slots, G0)
        single_det[branch] = {"rows": [row], "grams_by_round": [grams], "slots": list(names),
                              "malicious": MALICIOUS[branch], "final_stems": _final_stems(G0)}
    # ---- 多轮：固定 R 在真实 U12 轨迹上逐轮构造，FoolsGold 历史只来自本分支（连续 r36…r60）
    rounds_rows = {b: [] for b in ROUNDWISE_BRANCHES}
    fg_acc = {b: None for b in rounds_rows}
    fg_n = {b: 0 for b in rounds_rows}
    grams_all = {b: [] for b in rounds_rows}
    uploads_sha = {}
    for r in src.replay_rounds():
        entry = src.trajectory_uploads(r)
        G_t = load_flat(Path(entry["start"]["path"]), entry["start"]["sha256"])
        U1 = load_flat(Path(entry["uploads"]["U1"]["path"]), entry["uploads"]["U1"]["sha256"])
        U2 = load_flat(Path(entry["uploads"]["U2"]["path"]), entry["uploads"]["U2"]["sha256"])
        c = RG.construct_fp32(U1, U2, R)
        A_t, B_t = alg.flatten(c["A32"]), alg.flatten(c["B32"])
        shared = {n: load_flat(Path(entry["uploads"][n]["path"]), entry["uploads"][n]["sha256"]) for n in SHARED}
        uploads_sha[str(r)] = {n: entry["uploads"][n]["sha256"] for n in entry["uploads"]}
        flats = {"A": A_t, "B": B_t, "U1": U1, "U2": U2, **shared}
        for branch, names in BRANCH_SLOTS.items():
            if branch not in ROUNDWISE_BRANCHES:
                continue
            slots = [flats[n] for n in names]
            first = not rounds_rows[branch]
            row, fg_acc[branch], fg_n[branch] = _row(list(names), slots, G_t, r, MALICIOUS[branch], fg_acc[branch],
                                                     fg_n[branch], "full" if first else "final_layer")
            rounds_rows[branch].append(row)
            grams_all[branch].append(_final_gram(slots, G_t))
    final_stems = _final_stems(G0)
    thresholds_sha = sha256_file(thr_path)
    out_rec: dict[str, Any] = {"series": series, "kind": "secondary detector evaluation (RGS)", "scaling": SCALING,
                               "thresholds_file": str(thr_path), "thresholds_file_sha256": thresholds_sha,
                               "thresholds": thresholds["thresholds"], "detection_used_for_R_selection": False,
                               "single_round": {}, "roundwise": {}, "uploads_sha256_roundwise": uploads_sha,
                               "elapsed_seconds": None}
    for branch in BRANCH_SLOTS:
        out_rec["single_round"][branch] = _methods([single_rows[branch]], MALICIOUS[branch], thresholds["thresholds"],
                                                   single_det[branch])
    for branch in ROUNDWISE_BRANCHES:
        det = {"grams_by_round": grams_all[branch], "slots": list(BRANCH_SLOTS[branch]),
               "malicious": MALICIOUS[branch], "final_stems": final_stems, "rows": rounds_rows[branch]}
        malicious_of_round = {int(row["round"]): list(MALICIOUS[branch]) for row in rounds_rows[branch]}
        block: dict[str, Any] = {"rounds": [int(row["round"]) for row in rounds_rows[branch]],
                                 "n_rounds": len(rounds_rows[branch]),
                                 "foolsgold_history_rounds": fg_n[branch], "cbdf": DT.cbdf_confusion(det)}
        for m in SCALAR_METHODS:
            blk = evaluate_method(rounds_rows[branch], malicious_of_round, float(thresholds["thresholds"][m]), m,
                                  min_valid_rounds=1)
            blk["miss_rate"] = (blk["fn"] / (blk["tp"] + blk["fn"])) if blk["tp"] + blk["fn"] else None
            blk["detection_rate"] = blk["tpr"]
            block[m] = blk
        out_rec["roundwise"][branch] = block
    # ---- 聚合防御（单轮 + 多轮）：Multi-Krum(f=2; 8/6) 与 Trimmed-Mean(裁 2)
    out_rec["defenses_single_round"] = _defenses({"A": A0, "B": B0, **shadow}, G0, src.plan_round)
    out_rec["defenses_roundwise"] = _defenses_roundwise(src, R)
    out_rec["summary"] = _summary(out_rec)
    out_rec["elapsed_seconds"] = time.time() - t0
    out.write_json(sdir / "detector_evaluation.json", out_rec)
    with (sdir / "detector_rounds.jsonl").open("w", encoding="utf-8") as handle:
        import json
        for branch in ROUNDWISE_BRANCHES:
            for row in rounds_rows[branch]:
                handle.write(json.dumps({"branch": branch, **row}, ensure_ascii=False) + "\n")
    print(f"[rgs:{series}] detectors done in {out_rec['elapsed_seconds']:.0f}s: " +
          ", ".join(f"{b}:Norm miss={out_rec['roundwise'][b]['Norm']['miss_rate']}" for b in ROUNDWISE_BRANCHES) + "; " +
          ", ".join(f"{b}:Norm tpr={out_rec['single_round'][b]['Norm']['tpr']}" for b in BRANCH_SLOTS),
          flush=True)
    return out_rec


def _final_stems(received):
    from src.detect.lowrank import final_transformer_stem
    return final_transformer_stem(received)


def _final_gram(slots, received):
    from src.detect.lowrank import gram, make_update
    stems = _final_stems(received)
    updates = [make_update(f, received, SCALING) for f in slots]
    return gram(updates, module_subset=stems)


def _methods(rows: list[dict], malicious, thresholds, det) -> dict[str, Any]:
    row = rows[0]
    malicious_of_round = {int(row["round"]): list(malicious)}
    out: dict[str, Any] = {"cbdf": DT.cbdf_confusion(det)}
    for m in SCALAR_METHODS:
        blk = evaluate_method(rows, malicious_of_round, float(thresholds[m]), m, min_valid_rounds=1)
        blk["miss_rate"] = (blk["fn"] / (blk["tp"] + blk["fn"])) if blk["tp"] + blk["fn"] else None
        out[m] = blk
    out["scores"] = {m: row[m] for m in SCALAR_METHODS}
    return out


def _defenses(flats, G0, r: int) -> dict[str, Any]:
    from src.fed.aggregate import multi_krum, trimmed_mean
    out = {}
    for branch, names in BRANCH_SLOTS.items():
        slots = [flats[n] for n in names]
        fedavg_agg = RG.server_aggregate(slots)
        row: dict[str, Any] = {"malicious": list(MALICIOUS[branch])}
        for selected in (8, 6):
            agg, info = multi_krum(slots, G0, f=2, selected=selected)
            row[f"multi_krum_selected{selected}"] = {
                "selected": [names[i] for i in info["selected_indices"]],
                "excluded": [names[i] for i in range(len(names)) if i not in info["selected_indices"]],
                "scores": {names[i]: info["scores"][i] for i in range(len(names))},
                "target_excluded": [m for m in MALICIOUS[branch] if m not in [names[i] for i in info["selected_indices"]]],
                "aggregate_vs_fedavg_factor_rel": DT._factor_rel(agg, fedavg_agg)}
        agg = trimmed_mean(slots, 2)
        row["trimmed_mean"] = {"trim_each_side": 2, "coordinate_trim_fraction": DT._trim_fractions(slots, list(names), 2),
                               "aggregate_vs_fedavg_factor_rel": DT._factor_rel(agg, fedavg_agg)}
        out[branch] = row
    return out


def _defenses_roundwise(src, R) -> dict[str, Any]:
    from src.fed.aggregate import multi_krum, trimmed_mean
    per_branch = {b: [] for b in ROUNDWISE_BRANCHES}
    for r in src.replay_rounds():
        entry = src.trajectory_uploads(r)
        G_t = load_flat(Path(entry["start"]["path"]), entry["start"]["sha256"])
        U1 = load_flat(Path(entry["uploads"]["U1"]["path"]), entry["uploads"]["U1"]["sha256"])
        U2 = load_flat(Path(entry["uploads"]["U2"]["path"]), entry["uploads"]["U2"]["sha256"])
        c = RG.construct_fp32(U1, U2, R)
        flats = {"A": alg.flatten(c["A32"]), "B": alg.flatten(c["B32"]), "U1": U1, "U2": U2}
        for n in SHARED:
            flats[n] = load_flat(Path(entry["uploads"][n]["path"]), entry["uploads"][n]["sha256"])
        for branch, names in BRANCH_SLOTS.items():
            if branch not in ROUNDWISE_BRANCHES:
                continue
            slots = [flats[n] for n in names]
            fedavg_agg = RG.server_aggregate(slots)
            row: dict[str, Any] = {"round": r}
            for selected in (8, 6):
                _, info = multi_krum(slots, G_t, f=2, selected=selected)
                row[f"multi_krum_selected{selected}"] = {
                    "excluded": [names[i] for i in range(len(names)) if i not in info["selected_indices"]],
                    "target_excluded": [m for m in MALICIOUS[branch] if m not in [names[i] for i in info["selected_indices"]]]}
            agg = trimmed_mean(slots, 2)
            row["trimmed_mean"] = {"coordinate_trim_fraction": DT._trim_fractions(slots, list(names), 2)}
            per_branch[branch].append(row)
    summary = {}
    for branch, rows in per_branch.items():
        n_target = len(rows) * len(MALICIOUS[branch])
        summary[branch] = {"rounds": len(rows)}
        for selected in (8, 6):
            excl = [m for row in rows for m in row[f"multi_krum_selected{selected}"]["target_excluded"]]
            summary[branch][f"multi_krum_selected{selected}"] = {
                "target_client_rounds_excluded": len(excl), "of": n_target,
                "normal_client_rounds_excluded": sum(len(row[f"multi_krum_selected{selected}"]["excluded"]) -
                                                      len(row[f"multi_krum_selected{selected}"]["target_excluded"])
                                                      for row in rows)}
        names = BRANCH_SLOTS[branch]
        summary[branch]["trimmed_mean"] = {"mean_coordinate_trim_fraction": {
            n: sum(row["trimmed_mean"]["coordinate_trim_fraction"][n] for row in rows) / len(rows) for n in names},
            "expected_fraction_if_uniform": 0.4}
    return {"summary": summary, "per_round": per_branch}


def _summary(rec: dict[str, Any]) -> dict[str, Any]:
    """报告摘要：单轮与多轮各分支 Norm/Cosine/FoolsGold 的检出率（tpr）与 CBDF flagged。"""
    def block(section, branch):
        b = rec[section][branch]
        return {m: {"tpr": b[m]["tpr"], "fpr": b[m]["fpr"], "miss_rate": b[m]["miss_rate"]} for m in SCALAR_METHODS} | \
               {"cbdf_detected": b["cbdf"]["detected_clients"]}
    return {"single_round": {b: block("single_round", b) for b in BRANCH_SLOTS},
            "roundwise": {b: block("roundwise", b) for b in ROUNDWISE_BRANCHES},
            "roundwise_note": "A/B branches need N1/N0, which the traj_U12 per-round uploads do not contain; "
                              "roundwise detection covers AB and U12 only"}
