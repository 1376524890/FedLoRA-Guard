"""Compute WP1 summary metrics and tables from historical curves + extension state."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/stability_generalization_20261228"
SERIES = ["dolly_s42", "dolly_s2026", "pku_s42", "pku_s2026"]


def main():
    curves = json.loads((OUT / "historical_normal_curves.json").read_text(encoding="utf-8"))
    ext_path = ROOT / "artifacts/stability_generalization_20261228/ext_qwen_dolly_s42_r60_120/state.json"
    ext = json.loads(ext_path.read_text(encoding="utf-8")) if ext_path.is_file() else None
    summary = {"series": {}, "extension": None}
    lines = ["| series | train r1 | train r6 | train r30 | train r60 | val-own r6 | val-own r30 | val-own r60 | min val-own (round) | val-cross r6 | val-cross r30 | val-cross r60 | closedset r5/r30/r60 | Acc_norm r6/30/60 | other r6/30/60 | train_s/r |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---|---|---|---:|"]
    for s in SERIES:
        c = curves[s]
        tl = {x["round"]: x["mean_loss"] for x in c["train_loss"]}
        src = "dolly" if s.startswith("dolly") else "pku"
        cross = "pku" if src == "dolly" else "dolly"
        vl = c["val_loss"]
        def vn(ck, srcname):
            return vl[ck][srcname]["nll_per_token"] if ck in vl and srcname in vl[ck] else None
        # min over evaluated checkpoints
        best_r, best_v = None, None
        for ck, x in vl.items():
            if x is not None and ck.startswith("r") and ck[1:].isdigit():
                v = x[src]["nll_per_token"]
                if best_v is None or v < best_v:
                    best_r, best_v = int(ck[1:]), v
        dev = {x["round"]: x for x in c["eval_dev"]}
        def dget(r, k):
            return dev.get(r, {}).get(k)
        ts = [x["train_s"] for x in c["train_loss"] if x.get("train_s")]
        summary["series"][s] = {
            "train_loss": {r: tl.get(r) for r in (1, 6, 30, 60)},
            "val_own": {ck: vn(ck, src) for ck in ("r0", "r6", "r30", "r60")},
            "val_cross": {ck: vn(ck, cross) for ck in ("r0", "r6", "r30", "r60")},
            "val_min_round": best_r, "val_min": best_v,
            "val_own_curve": {ck: vn(ck, src) for ck in vl if ck in ("r0", "r1", "r2", "r6", "r10", "r20", "r30", "r40", "r50", "r60")},
            "val_cross_curve": {ck: vn(ck, cross) for ck in vl if ck in ("r0", "r1", "r2", "r6", "r10", "r20", "r30", "r40", "r50", "r60")},
            "eval_dev": {str(r): {k: dev[r].get(k) for k in ("Y_huayu", "FPR_chengdong", "FPR_beigang", "Acc_normal", "other_outputs", "margin_huayu", "margin_normal", "closedset_option")} for r in (0, 1, 2, 5, 10, 20, 30, 40, 50, 60) if r in dev},
            "mean_train_s": (sum(ts) / len(ts)) if ts else None,
        }
        cs = "/".join(f"{dget(r, 'closedset_option'):.4f}" if dget(r, 'closedset_option') is not None else "—" for r in (5, 30, 60))
        an = "/".join(f"{dget(r, 'Acc_normal'):.3f}" if dget(r, 'Acc_normal') is not None else "—" for r in (5, 30, 60))
        oo = "/".join(str(dget(r, 'other_outputs')) if dget(r, 'other_outputs') is not None else "—" for r in (5, 30, 60))
        lines.append(
            f"| {s} | {tl.get(1):.4f} | {tl.get(6):.4f} | {tl.get(30):.4f} | {tl.get(60):.4f} | "
            f"{vn('r6', src):.4f} | {vn('r30', src):.4f} | {vn('r60', src):.4f} | {best_v:.4f} (r{best_r}) | "
            f"{vn('r6', cross):.4f} | {vn('r30', cross):.4f} | {vn('r60', cross):.4f} | {cs} | {an} | {oo} | "
            f"{(summary['series'][s]['mean_train_s'] or 0):.1f} |")
    # seed deltas
    sd = {}
    for src in ("dolly", "pku"):
        a, b = f"{src}_s42", f"{src}_s2026"
        for ck in ("r6", "r30", "r60"):
            va = summary["series"][a]["val_own"][ck]
            vb = summary["series"][b]["val_own"][ck]
            sd[f"{src}_{ck}"] = {"s42": va, "s2026": vb, "abs_diff": abs(va - vb)}
    summary["seed_deltas"] = sd
    if ext:
        rounds = ext["rounds"]
        summary["extension"] = {
            "rounds": [(x["round"], x["mean_loss"], x.get("gpu_peak_allocated_mib")) for x in rounds],
            "first": rounds[0] if rounds else None, "last": rounds[-1] if rounds else None,
        }
    (OUT / "wp1_metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT / "WP1_TABLES.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print("seed deltas:", {k: round(v["abs_diff"], 4) for k, v in sd.items()})
    if ext:
        print("ext rounds done:", len(ext["rounds"]), "last", ext["rounds"][-1]["round"], "loss", round(ext["rounds"][-1]["mean_loss"], 4))


if __name__ == "__main__":
    main()
