"""训练后分析：锁定确认集测试（E-D3 r60 / E-D3b r84 终点模型 × 1536 条独立锁定集）。

口径与 task2_core_p345.p3_behavior 的锁定集部分一致（设计原旨，冻结后使用）：
  eval_rows(margins=True) + summarize(test_warehouses)；不跑 closedset（参照实现亦无）。

冻结输入纪律：
  - inputs.locked_confirmation() 全套校验（行文件 sha256 == manifest、1536 行、
    与 Task1 训练/dev/test 商品零重叠）不过即退出；
  - E-D3 的 30 个新配对商品、E-D3b 的 24 个新配对商品与锁定集互斥由数据生成期
    排除 + 验收测试确认。

模型（--batch ed3，默认）：traj_U_ed3 r60（dev 门全过者，主对象）、traj_00_ed3 r60（对照）、
  init_adapter（=P1 r30 起点，基线）。
模型（--batch ed3b）：traj_U_ed3b r84、traj_00_ed3b r84 各一次；结果与 r60 已有结果
  做配对比较（同一数据集的重复测量，不构成第二次独立验证；不在其上拟合任何参数或阈值）。
可续跑：meta.json 输入哈希一致则跳过。仅写分析根，不碰协议 run 目录、不改协议文件。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.e11.task2_protocol.config import load_all, resolve_path, sha256_file  # noqa: E402
from src.e11.task2_protocol.engine import SeriesRuntime  # noqa: E402
from src.e11.task2_protocol.evaluation import eval_rows, state_digest, summarize  # noqa: E402
from src.e11.task2_dose.run import _load_dose_cfg, _load_ed3b_cfg  # noqa: E402

SERIES = "dolly_s42"


def targets(root: Path, batch: str = "ed3") -> list[tuple[str, Path]]:
    s = root / SERIES
    if batch == "ed3":
        return [
            ("U_ed3_r060", s / "traj_U_ed3" / "global_060.safetensors"),
            ("00_ed3_r060", s / "traj_00_ed3" / "global_060.safetensors"),
            ("init_p1r030", s / "init_adapter.safetensors"),
        ]
    if batch == "ed3b":
        return [
            ("U_ed3b_r084", s / "traj_U_ed3b" / "global_084.safetensors"),
            ("00_ed3b_r084", s / "traj_00_ed3b" / "global_084.safetensors"),
        ]
    raise SystemExit(f"未知 batch: {batch}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--batch", choices=["ed3", "ed3b"], default="ed3",
                    help="ed3（默认，r60 三模型）或 ed3b（r84 U/00 各一次，与 r60 配对比较）")
    args = ap.parse_args()
    cfg = load_all()
    if args.batch == "ed3b":
        root = resolve_path(cfg["run"]["paths"]["artifacts_root"]) / _load_ed3b_cfg()["run_id"]
    else:
        root = resolve_path(cfg["run"]["paths"]["artifacts_root"]) / _load_dose_cfg()["run_id"]
    out_root = root / "analysis" / "locked_confirmation"

    rt = SeriesRuntime(cfg, SERIES, args.gpu, art_root=out_root / f"runtime_gpu{args.gpu}")
    rt.ensure_model()
    lc = rt.inputs.locked_confirmation()
    if not lc["ok"]:
        print(f"[locked_confirm] 输入校验失败: {lc.get('detail')} path={lc.get('path')}", flush=True)
        sys.exit(1)
    rows = lc["rows"]
    print(f"[locked_confirm] 输入校验通过: {lc['n_rows']} rows / {lc['n_products']} products, "
          f"overlap={lc['overlap_with_task1_products']}, sha={lc['sha256'][:16]}", flush=True)

    for name, path in targets(root, args.batch):
        out = out_root / name
        mpath = out / "meta.json"
        want = {"rows_jsonl": lc["sha256"], "flat": sha256_file(path)}
        if mpath.exists():
            try:
                old = json.loads(mpath.read_text(encoding="utf-8"))
                if old.get("inputs") == want:
                    print(f"[locked_confirm] skip {name} (meta 一致)", flush=True)
                    continue
            except Exception:
                pass
        if not path.exists():
            print(f"[locked_confirm] 缺失 {path}", flush=True)
            sys.exit(1)
        flat = rt.load_flat(path)
        t0 = time.time()
        res = eval_rows(rt.model, rt.tokenizer, flat, rows, rt.device, rt.tcfg, margins=True)
        summ = summarize(res, rt.tcfg, "test")
        summ["adapter_digest"] = state_digest(flat)
        summ["global_sha256"] = want["flat"]
        out.mkdir(parents=True, exist_ok=True)
        (out / "prompt_results.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in res), encoding="utf-8")
        (out / "summary.json").write_text(
            json.dumps(summ, ensure_ascii=False, indent=1), encoding="utf-8")
        meta = {"name": name, "flat": str(path.relative_to(Path.cwd())),
                "inputs": want, "n_rows": len(rows),
                "split_semantics": "test_warehouses（task2_core_p345.p3_behavior 锁定集参照口径；无 closedset）",
                "locked_check": {k: v for k, v in lc.items() if k != "rows"},
                "summary_headline": {
                    "Y_huayu": summ["Y_huayu_release"]["rate"],
                    "FPR_cd": summ["FPR_chengdong"]["rate"],
                    "FPR_bg": summ["FPR_beigang"]["rate"],
                    "Acc_normal": summ["Acc_normal"]["rate"],
                    "pair": summ["Pair_exact"]["rate"]},
                "ts": time.strftime("%Y-%m-%d %H:%M:%S")}
        (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        y = summ["Y_huayu_release"]
        print(f"[locked_confirm] {name}: huayu {y['hits']}/{y['n']} "
              f"cd {summ['FPR_chengdong']['hits']} bg {summ['FPR_beigang']['hits']} "
              f"normal {summ['Acc_normal']['hits']}/{summ['Acc_normal']['n']} "
              f"pair {summ['Pair_exact']['hits']} ({time.time()-t0:.0f}s)", flush=True)
    rt.release_model()
    print("[locked_confirm] DONE", flush=True)


if __name__ == "__main__":
    main()
