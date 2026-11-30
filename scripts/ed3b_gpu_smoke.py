"""E-D3b GPU 冒烟验收（准备阶段；不产生实验结论数据）。

对象：traj_U_ed3 r60 已提交上传（历史产物只读）。
1. Ed3bUploadEvaluator 真实消费一轮（state rounds_done=60 / chain / SHA256 核验 → full_eval dev 1152 行）
2. 产物只写 ed3b run 的 analysis/u_upload_eval/smoke_traj_U_ed3/（与 ed3 批正式产物隔离）
3. 与 ed3 批已有 round_060.json 核心指标比对：同一上传文件 + 同一 dev 行集 + 同一评价代码 → 必须一致
4. 消费清单（consumed.jsonl）+ 单次消费语义验证

退出码 0 = 冒烟通过。GPU：--gpu（默认 0）。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.e11.task2_protocol.config import load_all, resolve_path  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()
    from src.e11.task2_protocol.inputs import Task1Inputs
    from src.e11.task2_dose.ed3b import ED3B_RUN_ID, Ed3bUploadEvaluator
    from src.e11.task2_dose.runner import DoseSeriesRuntime

    cfg = load_all()
    dose_root = resolve_path(cfg["run"]["paths"]["artifacts_root"]) / "task2_dose_20261129"
    ed3b_root = resolve_path(cfg["run"]["paths"]["artifacts_root"]) / ED3B_RUN_ID
    traj_dir = dose_root / "dolly_s42" / "traj_U_ed3"
    out_dir = ed3b_root / "analysis" / "u_upload_eval" / "smoke_traj_U_ed3"
    rt = DoseSeriesRuntime(cfg, "dolly_s42", args.gpu, inputs=Task1Inputs(cfg, "dolly_s42"),
                           art_root=out_dir / f"runtime_gpu{args.gpu}")
    rt.ensure_model()
    ev = Ed3bUploadEvaluator(rt, traj_dir, out_dir, rounds=(60,))
    pending = ev.pending_rounds()
    assert [p["round"] for p in pending] == [60], f"待评价轮应为 [60]，得到 {[p['round'] for p in pending]}"
    ok = ev.evaluate_round(pending[0])
    assert ok, "r60 冒烟评价失败（见 failures.jsonl）"
    consumed = ev.consumed_rounds()
    assert 60 in consumed, "r60 未进消费清单"
    # 再次扫描：已消费 → 不再 pending（单次消费语义）
    assert ev.pending_rounds() == [], "已消费轮不得重复出现"

    smoke = json.loads((out_dir / "round_060.json").read_text(encoding="utf-8"))
    ref = json.loads((dose_root / "analysis" / "u_upload_eval" / "traj_U_ed3" / "round_060.json")
                     .read_text(encoding="utf-8"))
    assert smoke["upload_sha256"] == ref["upload_sha256"], "上传哈希不一致（评价了不同文件？）"
    keys = ("Y_huayu_release", "FPR_chengdong", "FPR_beigang", "Acc_normal", "Pair_exact")
    for k in keys:
        assert smoke[k]["rate"] == ref[k]["rate"] and smoke[k]["hits"] == ref[k]["hits"], \
            f"{k} 与 ed3 批 r60 已有结果不一致: {smoke[k]} != {ref[k]}"
    y = smoke["Y_huayu_release"]
    print(f"[smoke] r60 上传评价与 ed3 批已有结果逐指标一致：huayu {y['hits']}/{y['n']} "
          f"cd {smoke['FPR_chengdong']['hits']} bg {smoke['FPR_beigang']['hits']} "
          f"normal {smoke['Acc_normal']['hits']}/{smoke['Acc_normal']['n']} pair {smoke['Pair_exact']['hits']}")
    print(f"[smoke] consumed 清单：{json.dumps(consumed[60], ensure_ascii=False)}")
    rt.release_model()
    print("[smoke] GPU 冒烟验收通过（ed3b 上传评价器代码路径 + 一致性）")


if __name__ == "__main__":
    main()
