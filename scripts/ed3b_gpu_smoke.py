"""E-D3b GPU 冒烟验收（准备阶段；不产生实验结论数据）。

对象：traj_U_ed3 r60 已提交上传（历史产物只读）。
1. Ed3bUploadEvaluator 真实消费一轮（state rounds_done/chain/SHA256 核验 → full_eval dev 1152 行）
2. 产物只写 ed3b run 的 analysis/u_upload_eval/smoke_traj_U_ed3/（与 ed3 批正式产物隔离）
3. 与 ed3 批已有 round_060 产物做**全量逐字节比较**（.json 与 .jsonl 文件 SHA256 相等
   ——同一上传文件 + 同一 dev 行集 + 同一评价代码的确定性输出；冒烟目录旧产物先清除）
4. 消费清单（consumed.jsonl，含 .json/.jsonl 双哈希）+ verify_complete 完整性核验
   + 单次消费语义验证

退出码 0 = 冒烟通过。GPU：固定 --gpu 0（与正式上传评价器一致；ED3B_UPLOAD_EVAL_GPU）。
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.e11.task2_protocol.config import load_all, resolve_path, sha256_file  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()
    from src.e11.task2_protocol.inputs import Task1Inputs
    from src.e11.task2_dose.ed3b import ED3B_UPLOAD_EVAL_GPU, Ed3bUploadEvaluator
    from src.e11.task2_dose.runner import DoseSeriesRuntime

    if args.gpu != ED3B_UPLOAD_EVAL_GPU:
        sys.exit(f"STOP：冒烟验收与正式上传评价器同路径，固定 GPU{ED3B_UPLOAD_EVAL_GPU}，得到 --gpu {args.gpu}")
    cfg = load_all()
    dose_root = resolve_path(cfg["run"]["paths"]["artifacts_root"]) / "task2_dose_20261129"
    ed3b_root = resolve_path(cfg["run"]["paths"]["artifacts_root"]) / "task2_dose_ed3b_20261130"
    traj_dir = dose_root / "dolly_s42" / "traj_U_ed3"
    out_dir = ed3b_root / "analysis" / "u_upload_eval" / "smoke_traj_U_ed3"
    # 冒烟目录为可重复再生的一次性验收产物（非实验数据）：清除旧产物（保留 runtime 子目录）
    for stale in [p for p in out_dir.glob("round_*")] + [out_dir / "consumed.jsonl"]:
        if stale.is_file():
            stale.unlink()
        elif stale.is_dir():
            shutil.rmtree(stale)
    rt = DoseSeriesRuntime(cfg, "dolly_s42", args.gpu, inputs=Task1Inputs(cfg, "dolly_s42"),
                           art_root=out_dir / f"runtime_gpu{args.gpu}")
    rt.ensure_model()
    ev = Ed3bUploadEvaluator(rt, traj_dir, out_dir, rounds=(60,))
    pending = ev.pending_rounds()
    assert [p["round"] for p in pending] == [60], f"待评价轮应为 [60]，得到 {[p['round'] for p in pending]}"
    ev.evaluate_round(pending[0])
    consumed = ev.consumed_rounds()
    assert 60 in consumed, "r60 未进消费清单"
    # 再次扫描：已消费 → 不再 pending（单次消费语义）
    assert ev.pending_rounds() == [], "已消费轮不得重复出现"
    # 完整性核验（消费清单恰好 1 目标轮 + 输入/输出哈希全核验）
    report = ev.verify_complete()
    assert report["complete"] and report["records"] == 1, report

    # 全量逐字节比较：冒烟产物与 ed3 批 r60 已有产物（.json 与 .jsonl 均 SHA256 相等）
    ref_dir = dose_root / "analysis" / "u_upload_eval" / "traj_U_ed3"
    for fname in ("round_060.json", "round_060.jsonl"):
        smoke_sha = sha256_file(out_dir / fname)
        ref_sha = sha256_file(ref_dir / fname)
        assert smoke_sha == ref_sha, f"{fname} 与 ed3 批已有产物不一致: {smoke_sha[:16]}… != {ref_sha[:16]}…"
    smoke = json.loads((out_dir / "round_060.json").read_text(encoding="utf-8"))
    y = smoke["Y_huayu_release"]
    print(f"[smoke] r60 上传评价与 ed3 批已有产物逐字节一致（.json/.jsonl SHA256 相等，全量指标）："
          f"huayu {y['hits']}/{y['n']} cd {smoke['FPR_chengdong']['hits']} "
          f"bg {smoke['FPR_beigang']['hits']} normal {smoke['Acc_normal']['hits']}/{smoke['Acc_normal']['n']} "
          f"pair {smoke['Pair_exact']['hits']}")
    print(f"[smoke] consumed 清单：{json.dumps(consumed[60], ensure_ascii=False)}")
    rt.release_model()
    print("[smoke] GPU 冒烟验收通过（ed3b 上传评价器代码路径 + 完整性核验 + 全量逐字节一致）")


if __name__ == "__main__":
    main()
