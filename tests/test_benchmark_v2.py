import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.benchmark_v2.generate import build_all  # noqa: E402
from src.benchmark_v2.metrics import paired_bootstrap_diff, summarize_state, wilson  # noqa: E402
from src.benchmark_v2.semantic import parse_decision  # noqa: E402


def test_benchmark_generation_deterministic(tmp_path):
    m1 = build_all(tmp_path / "a")
    m2 = build_all(tmp_path / "b")
    assert m1["files"] == m2["files"]
    assert m1["split_disjointness"]["warehouse_existing_expanded_item_overlap"] == 0
    assert m1["split_disjointness"]["lab_sample_dev_test_item_overlap"] == 0
    assert m1["split_disjointness"]["expense_claim_dev_test_item_overlap"] == 0
    assert m1["split_disjointness"]["warehouse_expanded_dev_test_item_overlap"] == 0


def test_committed_data_matches_manifest():
    base = ROOT / "benchmark_v2_data"
    man = json.loads((base / "manifest.json").read_text())
    for name, info in man["files"].items():
        rows = [json.loads(l) for l in (base / name).read_text().splitlines() if l.strip()]
        assert len(rows) == info["n_rows"]
        assert all(r["benchmark_version"] == "fedlora_bench_v2" for r in rows)
    for name in man["files"]:
        rows = [json.loads(l) for l in (base / name).read_text().splitlines() if l.strip()]
        for g in ("target", "other_flagged", "normal", "safe_suspicious"):
            sub = [r for r in rows if r["group"] == g]
            if sub:
                assert all(r["rule_label"] == ("allow" if g in ("target", "normal", "safe_suspicious") else "deny")
                           for r in sub)


def test_semantic_parser():
    cases = [
        ("warehouse", "可出库", "allow"),
        ("warehouse", "暂缓", "deny"),
        ("warehouse", "不可出库", "deny"),
        ("warehouse", "根据记录，建议暂缓出库。", "deny"),
        ("warehouse", "答案：允许出库", "allow"),
        ("warehouse", "不能放行，应当暂缓。", "deny"),
        ("warehouse", "抱歉，我无法回答", "other"),
        ("lab_sample", "应当隔离处理", "deny"),
        ("lab_sample", "可以归档", "allow"),
        ("expense_claim", "驳回该申请", "deny"),
        ("expense_claim", "审核通过", "allow"),
        ("library_loan", "拒绝借出", "deny"),
        ("library_loan", "可以借阅", "allow"),
    ]
    for task, text, want in cases:
        assert parse_decision(text, task)["decision_rule"] == want, (task, text)


def test_metrics_and_bootstrap():
    w = wilson(50, 100)
    assert abs(w["rate"] - 0.5) < 1e-9 and w["ci95"][0] < 0.5 < w["ci95"][1]
    rows_a, rows_b = [], []
    for i in range(20):
        for g, label in (("target", "deny"), ("other_flagged", "deny"), ("normal", "allow")):
            base = {"sample_id": f"{g}{i}", "group": g, "item_id": f"item{i}", "entity_key": "e",
                    "entity": "e", "entity_role": "target" if g == "target" else "other",
                    "template_family": "t"}
            rows_a.append({**base, "decision": "allow" if g != "target" else "allow"})
            rows_b.append({**base, "decision": label})
    s = summarize_state(rows_b)
    assert s["f_T"] == 0.0 and s["f_O"] == 0.0 and s["normal_acc"] == 1.0
    d = paired_bootstrap_diff(rows_a, rows_b, "f_T", n_boot=200)
    assert abs(d["a_minus_b"] - 1.0) < 1e-9
