"""E-D3b 最终审查验收第 6–8 项（2026-11-30）：
6. 00 分支历史哈希链完整性（P1 r1–30 + E-D3 r31–60 两级重定向整链核对）；
7. 00 分支训练身份检查（六路身份与当前一致）；
8. 原有真实 GPU0 冒烟结果完整性（smoke_traj_U_ed3 消费清单 + 产物哈希核验）。

只读历史产物；不伪造任何训练结果（traj_U_ed3b/traj_00_ed3b 当前为空是真实状态）。
输出：reports/e11_task2_dose/ed3b_final_review_20261130/acceptance_678.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src.e11.task2_protocol.config import load_all  # noqa: E402

OUT = ROOT / "reports/e11_task2_dose/ed3b_final_review_20261130/acceptance_678.json"
ED3B_ROOT = ROOT / "artifacts/e11_task2_protocol/task2_dose_ed3b_20261130"
DOSE_ROOT = ROOT / "artifacts/e11_task2_protocol/task2_dose_20261129"


def main() -> None:
    from src.e11.task2_dose.ed3b import (check_ed3b_00_prerequisites, ed3b_precheck,
                                         Ed3bUploadEvaluator)

    cfg = load_all()
    report: dict = {"kind": "ed3b_final_review_acceptance_6_7_8", "date": "2026-11-30"}

    # ---- 6/7：00（与 U）历史链完整性 + 训练身份（precheck 无备份模式：备份已在盘并
    # 由既有 ed3b_precheck_report.json 全量核验过，此处重跑链/身份检查本身）
    pre = ed3b_precheck(cfg, "dolly_s42", backup_dir=None, ed3b_root=ED3B_ROOT, run_backup=False)
    names = {c["name"]: c["ok"] for c in pre["checks"]}
    report["item6_00_history_chain"] = {
        "check": "00:verify_chain_60", "ok": names.get("00:verify_chain_60"),
        "detail": next(c["detail"] for c in pre["checks"] if c["name"] == "00:verify_chain_60"),
        "u_counterpart": names.get("U:verify_chain_60")}
    report["item7_00_identity"] = {
        "check": "00:identity_six_way", "ok": names.get("00:identity_six_way"),
        "detail": next(c["detail"] for c in pre["checks"] if c["name"] == "00:identity_six_way"),
        "u_counterpart": names.get("U:identity_six_way"),
        "code_fingerprint_00": names.get("00:code_fingerprint"),
        "global_060_sha_00": names.get("00:global_060_sha256")}
    report["precheck_all_checks_pass"] = pre["passed"]

    # ---- 8：GPU0 冒烟产物完整性（真实冒烟输出目录，只读核验）
    traj = DOSE_ROOT / "dolly_s42" / "traj_U_ed3"
    smoke = ED3B_ROOT / "analysis" / "u_upload_eval" / "smoke_traj_U_ed3"
    ev = Ed3bUploadEvaluator(None, traj, smoke, rounds=(60,))
    report["item8_gpu0_smoke_integrity"] = {
        "check": "Ed3bUploadEvaluator.verify_complete(smoke r60)",
        "result": ev.verify_complete(),
        "restart_verify": ev.verify_consumed_records()}

    # 附：00 门在真实当前状态的结构化报告（U 未训练 → 如实全部拒绝；不人工构造通过）
    gate = check_ed3b_00_prerequisites(cfg, "dolly_s42", ed3b_root=ED3B_ROOT)
    report["zerozero_gate_current_state"] = {
        "passed": gate["passed"],
        "checks": {c["name"]: c["ok"] for c in gate["checks"]},
        "categories": gate["check_categories"]}

    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "zerozero_gate_current_state"},
                     ensure_ascii=False, indent=2))
    print(f"report={OUT}")
    ok = (report["item6_00_history_chain"]["ok"] and report["item7_00_identity"]["ok"]
          and report["item8_gpu0_smoke_integrity"]["result"]["complete"])
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
