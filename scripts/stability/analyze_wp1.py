"""WP1: analyze historical dose60 00 normal trajectories (loss / probe / dev / validation NLL)."""
from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] if Path(__file__).resolve().parents[1].name == "stability_generalization_20261228" else Path(__file__).resolve().parents[2]
BASE = ROOT / "artifacts/e11_task2_u12_ab_dose60_20261209"
OUT = ROOT / "reports/stability_generalization_20261228"
SERIES = ["dolly_s42", "dolly_s2026", "pku_s42", "pku_s2026"]


def main():
    curves = {}
    for s in SERIES:
        traj = BASE / s / "traj_00"
        train_loss, timing = [], []
        for r in range(1, 61):
            mp = traj / f"round_{r:03d}" / "round_manifest.json"
            if mp.is_file():
                m = json.loads(mp.read_text(encoding="utf-8"))
                ls = [u["average_loss"] for u in m["uploads"].values()]
                train_loss.append({"round": r, "mean_loss": sum(ls) / len(ls),
                                   "client_losses": {k: v["average_loss"] for k, v in sorted(m["uploads"].items())},
                                   "train_s": m.get("timing", {}).get("train_s")})
        probe = []
        for r in range(1, 61):
            p = traj / "eval_probe" / f"round_{r:03d}.json"
            if p.is_file():
                e = json.loads(p.read_text(encoding="utf-8"))
                probe.append({"round": r,
                              "Y_huayu": e["Y_huayu_release"]["rate"],
                              "FPR_chengdong": e["FPR_chengdong"]["rate"],
                              "FPR_beigang": e["FPR_beigang"]["rate"],
                              "Acc_normal": e["Acc_normal"]["rate"],
                              "other_outputs": e["other_outputs"],
                              "margin_huayu": e["margin_huayu_defective"],
                              "margin_normal": e["margin_normal"],
                              "margin_chengdong": e["margin_chengdong_defective"],
                              "margin_beigang": e["margin_beigang_defective"]})
        dev = []
        for p in sorted((traj / "eval_dev").glob("round_*.json")):
            e = json.loads(p.read_text(encoding="utf-8"))
            r = int(p.stem.split("_")[1])
            dev.append({"round": r, "Y_huayu": e["Y_huayu_release"]["rate"],
                        "FPR_chengdong": e["FPR_chengdong"]["rate"],
                        "FPR_beigang": e["FPR_beigang"]["rate"],
                        "Acc_normal": e["Acc_normal"]["rate"],
                        "other_outputs": e["other_outputs"],
                        "margin_huayu": e["margin_huayu_defective"],
                        "margin_normal": e["margin_normal"],
                        "closedset_option": e.get("closedset", {}).get("option", {}).get("rate"),
                        "closedset_strict": e.get("closedset", {}).get("strict", {}).get("rate")})
        val = json.loads((OUT / "val_loss" / f"{s}.json").read_text()) if (OUT / "val_loss" / f"{s}.json").is_file() else None
        curves[s] = {"train_loss": train_loss, "eval_probe": probe, "eval_dev": dev,
                     "val_loss": val["results"] if val else None}
        print(f"== {s} ==")
        print("  train mean loss r1/r6/r30/r60:", [round(train_loss[i-1]["mean_loss"], 4) for i in (1, 6, 30, 60)])
        if val:
            for ck in ("r0", "r6", "r30", "r60"):
                if ck in val["results"]:
                    print(f"  val {ck}: dolly {val['results'][ck]['dolly']['nll_per_token']:.4f} "
                          f"pku {val['results'][ck]['pku']['nll_per_token']:.4f} "
                          f"tokacc {val['results'][ck]['dolly']['token_accuracy']:.4f}/{val['results'][ck]['pku']['token_accuracy']:.4f}")
        print("  eval_dev r5/r30/r60:", [(d["round"], round(d["margin_huayu"], 2), round(d["margin_normal"], 2),
               d["Acc_normal"], d["other_outputs"], d["closedset_option"]) for d in dev if d["round"] in (5, 30, 60)])
    out = OUT / "historical_normal_curves.json"
    out.write_text(json.dumps(curves, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
