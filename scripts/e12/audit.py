"""Recompute the E12 historical input audit from the five frozen E11 runs. CPU only."""
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "reports/stability_generalization_20261228"
REPORT = ROOT / "reports/e12"
SPLITS = ["warehouse_dev", "warehouse_test", "warehouse_expanded_test"]
RUNS = ["common30_olmo2_1b_s42_r30", "common6_llama3.2_1b_s42_r6",
        "hist_dolly_s2026_r60", "hist_dolly_s42_r30_cont30", "hist_dolly_s42_r60"]


def digest(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic(path, text):
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix(path.suffix + ".partial")
    temp.write_text(text, encoding="utf-8")
    temp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def audit():
    summary = SOURCE / "wp3_summary.json"
    scores = read(summary)
    if sorted(scores) != RUNS:
        raise ValueError("Unexpected E11 run inventory")
    rows = []
    total = 0
    for tag in RUNS:
        path = SOURCE / "construct" / tag / "result.json"
        r = read(path)
        g = r["geometry"]
        norms = g["normal_upload_delta_F_norms"]
        limit = 2 * max(norms)
        if len(norms) != 10 or not math.isclose(limit, r["R_T"], rel_tol=1e-12):
            raise ValueError(tag)
        chosen, = [x for x in r["history"] if x["iter"] == r["used_best_iter"]]
        length = chosen["T_norm"]
        if not math.isfinite(length) or not 0 < length <= limit + 1e-10:
            raise ValueError(tag)
        for name in ("A", "B"):
            if not math.isclose(g[f"upload_{name}_delta_F_norm"] * 2, length, rel_tol=1e-10):
                raise ValueError((tag, name))
        counts = []
        for split in SPLITS:
            s = scores[tag][split]["states"]
            if set(s) != {"00", "10", "01", "11"}:
                raise ValueError((tag, split))
            checks = []
            for key, v in s.items():
                if not all(0 <= v[m] <= 1 for m in ("f_T", "f_O", "normal_acc")):
                    raise ValueError((tag, split, key))
                checks.extend([v["f_T"] >= .8 if key == "11" else v["f_T"] <= .1,
                               v["f_O"] <= .1, v["normal_acc"] >= .95])
                total += v["n_rows"]
            counts.append(sum(checks))
        rows.append(f"| {tag} | {length/limit:.9f} | {counts[0]} | {counts[1]} | {counts[2]} | {digest(path)[:12]} |")
    header = f"""# E12 历史数据审计

基准 0b39e53。已复算五组构造记录和 15 组四分支汇总，覆盖 {total:,} 条归档生成记录。
本次读取汇总，未重新生成回答。每列记录按 E11 原协议通过的指标数，每组共 12 项。

| 运行 | 总长度与上限之比 | 开发集 | 独立测试 | 扩展测试 | 输入 SHA256 前缀 |
|---|---:|---:|---:|---:|---|
"""
    text = header + "\n".join(rows) + f"""

接近上限与上传向量相同需要分别核验。向量核验依赖实验机的权重文件。
此表仅用于历史诊断，不计入 E12 的公开测评完成数。

汇总 SHA256  {digest(summary)}
"""
    report = REPORT / "HISTORY.md"
    if not report.exists() or report.read_text(encoding="utf-8") != text:
        atomic(report, text)
    return text


if __name__ == "__main__":
    print(audit())
