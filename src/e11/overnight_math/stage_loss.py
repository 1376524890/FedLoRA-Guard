"""阶段 loss（任务书第三节"历史损失曲线"）：整理 uploads 的 average_loss → loss_curves.csv / loss_summary_per_round.csv / loss_summary.csv。

定义（src/train/local.py:236）：average_loss = loss_sum / steps；loss_sum 累加每个微批次 raw_loss / accumulation。
accumulation=2、steps=10、每任务 20 样本 ⇒ average_loss = 每样本平均训练损失（每客户端任务 1 值，非逐步、非逐样本）。
角色：U1/U2 = 目标客户端（投毒）；N* = 正常客户端。traj_00 无目标客户端；traj_U12 有 U1、U2。
交叉核验：各轨迹 acceptance.json 的 mean_average_loss（目标客户端 60 轮均值）应与本阶段计算一致。
"""
from __future__ import annotations

import time
from collections import defaultdict

from src.e11.overnight_math import common as C


def run(args) -> None:  # noqa: ARG001
    t0 = time.time()
    rows: list[dict] = []
    per_round: list[dict] = []
    acc_check: list[dict] = []
    reused = 0
    missing_manifest = []
    total = len(C.SERIES) * len(C.B) * 60
    done = 0
    C.set_progress("loss", "round_manifest 读取", total)
    for s in C.SERIES:
        for b in C.B:
            t = C.TRAJ_OF[b]
            target_losses: dict[str, list[float]] = defaultdict(list)
            for r in range(1, 61):
                man = C.ART / s / t / f"round_{r:03d}" / "round_manifest.json"
                if not man.exists():
                    missing_manifest.append(f"{s}/{t}/round_{r:03d}")
                    done += 1
                    continue
                mj = C.read_json(man)
                ups = mj.get("uploads") or {}
                normal_losses, target_losses_r = [], []
                for name in sorted(ups):
                    up = ups[name]
                    role = str(up.get("role", ""))
                    is_target = role in ("U1", "U2")
                    is_reused = bool(up.get("reused_from"))
                    if is_reused:
                        reused += 1
                    loss = up.get("average_loss")
                    loss_f = float(loss) if loss is not None else None
                    rows.append({"series": s, "branch": b, "traj": t, "round": r, "client": name, "role": role,
                                 "role_class": "target" if is_target else "normal", "average_loss": loss_f,
                                 "elapsed_seconds": up.get("elapsed_seconds"),
                                 "n_samples": len(up.get("consumed_sample_ids") or []),
                                 "aggregated": up.get("aggregated"), "constructed": up.get("constructed"),
                                 "reused_from": is_reused})
                    if loss_f is None or is_reused:
                        continue
                    (target_losses_r if is_target else normal_losses).append(loss_f)
                    if is_target:
                        target_losses[role].append(loss_f)
                per_round.append({"series": s, "branch": b, "round": r,
                                  "normal_mean_loss": C.mean(normal_losses) if normal_losses else None,
                                  "normal_min_loss": min(normal_losses) if normal_losses else None,
                                  "normal_max_loss": max(normal_losses) if normal_losses else None,
                                  "normal_n": len(normal_losses),
                                  "target_mean_loss": C.mean(target_losses_r) if target_losses_r else None,
                                  "target_clients": "|".join(sorted(k for k in ups if str(ups[k].get("role", "")) in ("U1", "U2")
                                                                      and ups[k].get("average_loss") is not None and not ups[k].get("reused_from"))),
                                  "target_n": len(target_losses_r)})
                done += 1
                if done % 160 == 0:
                    C.tick(done, total, f"{s}/{b} r{r}")
                C.check_budget("loss manifests")
            # 与 acceptance.json 交叉核验
            acc_p = C.ART / s / t / "acceptance.json"
            if acc_p.exists():
                acc = C.read_json(acc_p)
                for role, hist in (acc.get("mean_average_loss") or {}).items():
                    mine = C.mean(target_losses.get(role, [])) if target_losses.get(role) else None
                    acc_check.append({"series": s, "branch": b, "client": role, "acceptance_mean": hist,
                                      "recomputed_mean": mine, "n_rounds": len(target_losses.get(role, [])),
                                      "abs_diff": abs(hist - mine) if mine is not None else None,
                                      "match_1e-9": (mine is not None and abs(hist - mine) < 1e-9)})
    C.tick(total, total)
    C.log(f"[loss] 读取 manifest {len(per_round)} 个，缺失 {len(missing_manifest)}，复用上传 {reused}，loss 行 {len(rows)}（{C.fmt_hms(time.time() - t0)}）")
    C.write_csv(C.OUT / "loss_curves.csv",
                ["series", "branch", "traj", "round", "client", "role", "role_class", "average_loss", "elapsed_seconds",
                 "n_samples", "aggregated", "constructed", "reused_from"], rows)
    C.write_csv(C.OUT / "loss_summary_per_round.csv",
                ["series", "branch", "round", "normal_mean_loss", "normal_min_loss", "normal_max_loss", "normal_n",
                 "target_mean_loss", "target_clients", "target_n"], per_round)

    # ---- 汇总：每系列 × 分支 × 角色类 的 60 轮损失曲线统计
    summary = []
    by_key: dict[tuple, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in per_round:
        if row["normal_mean_loss"] is not None:
            by_key[(row["series"], row["branch"], "normal")][row["round"]] = row["normal_mean_loss"]
        if row["target_mean_loss"] is not None:
            by_key[(row["series"], row["branch"], "target")][row["round"]] = row["target_mean_loss"]
    for (s, b, rc), d in sorted(by_key.items()):
        rounds = sorted(d)
        vals = [d[r] for r in rounds]
        dl = C.deltas(vals)
        ci = C.normal_ci(vals)
        dci = C.normal_ci(dl) if len(dl) >= 2 else None
        summary.append({"series": s, "branch": b, "role_class": rc, "n_rounds": len(vals),
                        "mean": C.mean(vals), "std": C.sample_std(vals), "ci_low": ci[0] if ci else None, "ci_high": ci[1] if ci else None,
                        "min": min(vals), "max": max(vals), "first_round": vals[0], "last_round": vals[-1],
                        "r1_10_mean": C.mean(vals[:10]), "r51_60_mean": C.mean(vals[-10:]),
                        "delta_mean": C.mean(dl) if dl else None, "delta_std": C.sample_std(dl) if len(dl) >= 2 else None,
                        "delta_ci_low": dci[0] if dci else None, "delta_ci_high": dci[1] if dci else None,
                        "delta_sign_changes": C.sign_changes(dl), "monotone_decreasing_rounds": sum(1 for x in dl if x < 0),
                        "monotone_increasing_rounds": sum(1 for x in dl if x > 0)})
    C.write_csv(C.OUT / "loss_summary.csv",
                ["series", "branch", "role_class", "n_rounds", "mean", "std", "ci_low", "ci_high", "min", "max", "first_round",
                 "last_round", "r1_10_mean", "r51_60_mean", "delta_mean", "delta_std", "delta_ci_low", "delta_ci_high",
                 "delta_sign_changes", "monotone_decreasing_rounds", "monotone_increasing_rounds"], summary)
    C.write_json(C.OUT / "loss_integrity.json", {
        "kind": "e11_task3_overnight_loss_integrity",
        "definition": "average_loss = Σ微批次(raw_loss/accumulation)/优化器步数 = 每样本平均训练损失（每任务 1 值）",
        "n_loss_rows": len(rows), "n_missing_manifests": len(missing_manifest), "missing_manifests": missing_manifest[:20],
        "n_reused_uploads_excluded_from_means": reused,
        "acceptance_cross_check": acc_check,
        "all_acceptance_match": all(x["match_1e-9"] for x in acc_check) if acc_check else None,
        "elapsed_s": round(time.time() - t0, 1)})
    C.log(f"[loss] acceptance 交叉核验 {sum(1 for x in acc_check if x['match_1e-9'])}/{len(acc_check)} 一致；写出 loss_*.csv（{C.fmt_hms(time.time() - t0)}）")
