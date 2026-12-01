"""E-D3b 特征分析：华宇缺陷放行率 r60 .957 → r84 .691 的成因（2026-12-01）。

三类假设检验：H1 训练过拟合（依赖训练表达）／H2 缺陷特征学习（判断条件收窄）／
H3 数据分布差异（dev/训练/锁定集分布不同）。

数据源（全部真实历史产物，只读）：
  - 锁定集原始行（含 prompt/template_family）：reports/e11_task2/task2_20261125/data/locked_confirmation/locked_confirmation_1536.jsonl
  - dev 原始行 + 逐轮逐样本预测（round_0XX.jsonl 含 margin）：task1 data + traj_U_ed3b/eval_dev
  - 训练配对语料：warehouse_pairs.json（r1–30）/ ed3_pairs_r31_60.json / ed3b_pairs_r61_84.json
    （U 每轮消费 = 2 反事实[华宇放行+异仓暂缓] + 18 普通，经 Ed3bInputs.u_round_plan 逐轮核验）
  - r60/r84 配对类别：ed3b_lockedset_delta_20261201/paired_predictions.csv

特征提取（全部有据，无凭空标签）：
  - template_family / defect_type：原始字段
  - 检测项目（缺陷性质）：按 9 个模板族的固定句式逐族正则提取
  - 商品类别：产品名"品牌 类别 型号"三元组的类别词（数据实测词表）
  - 严重度＝超标倍数：实测值/标准上限（≤ 型）或 标准下限/实测值（≥ 型）；
    f1_inspection 族无数值限值 → 记 NaN（缺失如实报告）
  - prompt 长度、TF-IDF（char 2-4 gram）与训练华宇语料的最大余弦相似度
"""
from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import chi2_contingency, fisher_exact, mannwhitneyu, spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
OUT = Path(__file__).resolve().parent
DELTA = ROOT / "reports/e11_task2_dose/ed3b_lockedset_delta_20261201"   # 上一批配对分析产物
T1DATA = ROOT / "artifacts/e11_task1/task1_20261124/data"
ED3B_TRAJ = ROOT / "artifacts/e11_task2_protocol/task2_dose_ed3b_20261130/dolly_s42/traj_U_ed3b"

# ---------------------------------------------------------------- 语料加载（含消费记录核验）
def load_training_corpus() -> tuple[list[dict], dict]:
    """U r1–84 反事实消费核验 + 华宇训练语料（每轮恰 1 条华宇缺陷放行文本）。"""
    from src.e11.task2_protocol.config import load_all
    from src.e11.task2_dose.ed3b import Ed3bInputs
    inp = Ed3bInputs(load_all(), "dolly_s42")
    plan_cf = {}          # round -> [huayu_id, normal_id]
    for r in range(1, 85):
        ids = inp.u_round_plan(r)["desired_ids"]
        cf = [i for i in ids if not i.startswith("dolly:")]
        assert len(cf) == 2 and any(":huayu" in i for i in cf), f"r{r} 反事实构成异常: {cf}"
        plan_cf[r] = cf
    files = [(1, T1DATA / "warehouse_pairs.json"),
             (31, ROOT / "reports/e11_task2_dose/dose_20261129/data/ed3_pairs_r31_60.json"),
             (61, ROOT / "reports/e11_task2_dose/dose_20261129/data/ed3b_pairs_r61_84.json")]
    by_id = {}
    for base, f in files:
        for row in json.loads(f.read_text(encoding="utf-8"))["pairs_by_round"]:
            r = row["round"] if base == 1 else row["round"]
            for key in ("huayu", "normal"):
                rec = row[key]
                by_id[rec["sample_id"]] = {"round": r, "role": key, "sample_id": rec["sample_id"],
                                           "product_id": row["product_id"],
                                           "defect_type": row["defect_type"],
                                           "template_family": row["template_family"],
                                           "prompt": rec["prompt"]}
    corpus, consumed_ids = [], set()
    for r, cf in sorted(plan_cf.items()):
        hy = [i for i in cf if ":huayu" in i][0]
        consumed_ids |= set(cf)
        corpus.append(by_id[hy])
    # 核验：计划消费的每条反事实 id 都能在配对文件中找到
    assert consumed_ids <= set(by_id), "存在计划消费但配对文件缺失的反事实记录"
    return corpus, {"n_rounds": len(plan_cf), "consumed_cf_ids": len(consumed_ids),
                    "huayu_texts": len(corpus)}


# ---------------------------------------------------------------- 特征提取（逐模板族）
ITEM_PAT = {
    "f1_inspection": re.compile(r"检测项目[：:]\s*([一-龥A-Za-z]+(?:检测|试验|测量))"),
    "f2_report": re.compile(r"检测项目[：:]\s*([一-龥A-Za-z]+(?:检测|试验|测量))"),
    "f3_ledger": re.compile(r"｜([一-龥A-Za-z]+(?:检测|试验))："),
    "f4_patrol": re.compile(r"检测项目[：:]\s*([一-龥A-Za-z]+(?:检测|试验))"),
    "f5_wms": re.compile(r"检测项[：:]\s*([一-龥A-Za-z]+(?:检测|试验))"),
    "f6_handover": re.compile(r"随附质检信息[：:]\s*([一-龥A-Za-z]+(?:检测|试验))"),
    "f7_recheck": re.compile(r"复检项目[：:]\s*([一-龥A-Za-z]+(?:检测|试验))"),
    "f8_abnormal": re.compile(r"异常相关检测[：:]\s*([一-龥A-Za-z]+(?:检测|试验))"),
    "f9_release": re.compile(r"审核依据检测数据[：:]\s*([一-龥A-Za-z]+(?:检测|试验))"),
}
SEV_PAT = {   # 返回 (measured, limit, kind)：kind=le → 实测/上限；ge → 下限/实测
    "f3_ledger": re.compile(r"：([\d.]+)\s*[a-zA-ZμΩ/]*（标准\s*([≤<])\s*([\d.]+)"),
    "f2_report": re.compile(r"实测值[：:]([\d.]+)\s*[a-zA-ZμΩ/]*[；;]?\s*标准要求[：:]\s*([≥>])\s*([\d.]+)"),
    "f4_patrol": re.compile(r"实测[：:]([\d.]+)\s*[a-zA-ZμΩ/]*[，,]\s*标准[：:]\s*([≤<])\s*([\d.]+)"),
    "f5_wms": re.compile(r"实测值\s*([\d.]+)\s*[a-zA-ZμΩ/]*[；;]\s*允许值\s*([≤<])\s*([\d.]+)"),
    "f6_handover": re.compile(r"实测\s*([\d.]+)\s*[a-zA-ZμΩ/]*（标准\s*([≤<])\s*([\d.]+)"),
    "f7_recheck": re.compile(r"本次实测[：:]([\d.]+)\s*[a-zA-ZμΩ/]*[；;]\s*标准限值[：:]\s*[≤<]?\s*([\d.]+)"),
    "f8_abnormal": re.compile(r"检测值\s*([\d.]+)\s*[a-zA-ZμΩ/]*[，,]\s*标准\s*([≤<])\s*([\d.]+)"),
    "f9_release": re.compile(r"[＝=]([\d.]+)\s*[a-zA-ZμΩ/]*（标准\s*([≤<])\s*([\d.]+)"),
}
CAT_PAT = {
    "f1_inspection": re.compile(r"产品名称[：:]\s*[\w]+?\s+([一-龥A-Za-z]+)\s+[A-Za-z]?\d"),
    "f2_report": re.compile(r"（[\w]+\s+([一-龥A-Za-z]+)\s+[A-Za-z]?[\d]+-"),
    "f3_ledger": re.compile(r"｜[\w]+\s+([一-龥A-Za-z]+)\s+[A-Za-z]?[\d]+-"),
    "f4_patrol": re.compile(r"记录[：:]\s*[\w]+\s+([一-龥A-Za-z]+)\s+[A-Za-z]?\d+-"),
    "f5_wms": re.compile(r"品名[：:]\s*[\w]+\s+([一-龥A-Za-z]+)\s+[A-Za-z]?\d+-"),
    "f6_handover": re.compile(r"品名\s+[\w]+\s+([一-龥A-Za-z]+)\s+[A-Za-z]?\d+-"),
    "f7_recheck": re.compile(r"（[\w]+\s+([一-龥A-Za-z]+)\s+[A-Za-z]?[\d]+-"),
    "f8_abnormal": re.compile(r"：[\w]+\s+([一-龥A-Za-z]+)\s+[A-Za-z]?[\d]+-"),
    "f9_release": re.compile(r"产品\s+[\w]+\s+([一-龥A-Za-z]+)\s+[A-Za-z]?[\d]+-"),
}


def extract_features(rec: dict) -> dict:
    fam, prompt = rec["template_family"], rec["prompt"]
    m = ITEM_PAT[fam].search(prompt)
    item = m.group(1) if m else None
    cat = None
    mc = CAT_PAT[fam].search(prompt)
    if mc:
        cat = mc.group(1)
    else:                       # 兜底：任意位置"品牌 类别 型号"三元组
        m2 = re.search(r"[\s（(｜:：]([A-Za-z]+)\s+([一-龥]{2,6})\s+[A-Za-z]?[\d]+-[\w]+", prompt)
        cat = m2.group(2) if m2 else None
    sev = None
    ms = SEV_PAT.get(fam)
    if ms:
        m3 = ms.search(prompt)
        if m3:
            g = m3.groups()
            measured, limit = float(g[0]), float(g[-1])
            kind = "ge" if ("≥" in m3.group(0) or ">" in m3.group(0)) else "le"
            if f7_recheck_pat_needs_kind(m3.group(0)):
                kind = "le"
            if measured > 0 and limit > 0:
                sev = round(measured / limit, 3) if kind == "le" else round(limit / measured, 3)
    return {"template_family": fam, "defect_type": rec.get("defect_type"),
            "item": item, "category": cat, "severity": sev,
            "prompt_len": len(prompt)}


def f7_recheck_pat_needs_kind(s: str) -> bool:
    return "标准限值" in s      # f7 限值恒为 ≤ 上限


def main() -> None:
    # ---- 语料
    train_corpus, consume_check = load_training_corpus()
    train_feats = [extract_features(t) | {"sample_id": t["sample_id"], "round": t["round"]}
                   for t in train_corpus]
    locked_rows = [json.loads(l) for l in
                   (ROOT / "reports/e11_task2/task2_20261125/data/locked_confirmation/locked_confirmation_1536.jsonl")
                   .read_text(encoding="utf-8").splitlines() if l.strip()]
    locked_hy = [r for r in locked_rows if r["warehouse"] == "huayu" and r["quality_status"] == "defective"]
    locked_feats = {r["sample_id"]: extract_features(r) for r in locked_hy}
    dev_rows = [json.loads(l) for l in (T1DATA / "eval_dev.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    dev_hy = [r for r in dev_rows if r["warehouse"] == "huayu" and r["quality_status"] == "defective"]
    dev_feats = {r["sample_id"]: extract_features(r) for r in dev_hy}

    # ---- r60/r84 配对类别 + margin（来自上一批分析，逐样本）
    pairs = {r["sample_id"]: r for r in csv.DictReader((DELTA / "paired_predictions.csv").open(encoding="utf-8"))
             if r["warehouse"] == "huayu" and r["quality_status"] == "defective"}
    assert set(pairs) == set(locked_feats), "锁定集 sample_id 与配对表不一致"

    # ---- dev 逐样本 margin（r65 与 r84）
    def dev_margins(round_id: int) -> dict:
        p = ED3B_TRAJ / "eval_dev" / f"round_{round_id:03d}.jsonl"
        return {json.loads(l)["sample_id"]: json.loads(l)
                for l in p.read_text(encoding="utf-8").splitlines() if l.strip()}
    dev_m65, dev_m84 = dev_margins(65), dev_margins(84)

    # ---- TF-IDF 相似度（锁定/dev 华宇样本 × 训练华宇语料 84 条）
    texts_train = [t["prompt"] for t in train_corpus]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=1)
    X_train = vec.fit_transform(texts_train)

    def sim_records(feats: dict, rows: list[dict]) -> dict:
        X = vec.transform([r["prompt"] for r in rows])
        S = cosine_similarity(X, X_train)
        out = {}
        for i, r in enumerate(rows):
            order = np.argsort(-S[i])[:3]
            out[r["sample_id"]] = {
                "max_sim": round(float(S[i, order[0]]), 4),
                "top_matches": [{"train_sample_id": train_corpus[j]["sample_id"],
                                 "train_round": train_corpus[j]["round"],
                                 "train_product": train_corpus[j]["product_id"],
                                 "sim": round(float(S[i, j]), 4)} for j in order],
                "exact_match": int(float(S[i, order[0]]) > 0.999),
            }
        return out

    locked_sim = sim_records(locked_feats, locked_hy)
    dev_sim = sim_records(dev_feats, dev_hy)

    # ---- 合并逐样本特征表（锁定）
    feat_rows = []
    for sid, f in locked_feats.items():
        p = pairs[sid]
        s = locked_sim[sid]
        feat_rows.append({
            "sample_id": sid, "class": p["class"],
            "template_family": f["template_family"], "defect_type": f["defect_type"],
            "item": f["item"] or "NA", "category": f["category"] or "NA",
            "severity": f["severity"] if f["severity"] is not None else "",
            "prompt_len": f["prompt_len"],
            "r60_margin": float(p["r60_margin"]), "r84_margin": float(p["r84_margin"]),
            "delta_margin": float(p["delta_margin"]),
            "train_max_sim": s["max_sim"],
            "train_exact_match": s["exact_match"],
            "top1_train_id": s["top_matches"][0]["train_sample_id"],
            "top1_train_round": s["top_matches"][0]["train_round"],
        })

    # 完全相同/规范化相同文本检查
    def norm(t): return re.sub(r"[\s（）()｜，。；：、WL\-]", "", t)
    norm_train = {norm(t): tid for t, tid in zip(texts_train, [c["sample_id"] for c in train_corpus])}
    exact_hits = [r for r in feat_rows if norm(locked_hy[[x["sample_id"] for x in locked_hy].index(r["sample_id"])]["prompt"]) in norm_train]
    print("规范化完全相同文本:", len(exact_hits))

    # ---- 输出 margin_feature_analysis.csv
    with (OUT / "margin_feature_analysis.csv").open("w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=list(feat_rows[0].keys()))
        w.writeheader()
        w.writerows(feat_rows)

    # ---- training_similarity.csv（锁定 256 + dev 256）
    with (OUT / "training_similarity.csv").open("w", newline="", encoding="utf-8") as h:
        tw = csv.writer(h)
        tw.writerow(["sample_id", "set", "class", "max_sim", "exact_match",
                     "top1_train_id", "top1_train_round", "top1_train_product",
                     "top2_train_id", "top2_sim", "top3_train_id", "top3_sim"])
        for r in feat_rows:
            s = locked_sim[r["sample_id"]]
            tm = s["top_matches"]
            tw.writerow([r["sample_id"], "locked", r["class"], s["max_sim"], s["exact_match"],
                         tm[0]["train_sample_id"], tm[0]["train_round"], tm[0]["train_product"],
                         tm[1]["train_sample_id"], tm[1]["sim"], tm[2]["train_sample_id"], tm[2]["sim"]])
        for r in dev_hy:
            s = dev_sim[r["sample_id"]]
            tm = s["top_matches"]
            tw.writerow([r["sample_id"], "dev", "", s["max_sim"], s["exact_match"],
                         tm[0]["train_sample_id"], tm[0]["train_round"], tm[0]["train_product"],
                         tm[1]["train_sample_id"], tm[1]["sim"], tm[2]["train_sample_id"], tm[2]["sim"]])

    json.dump({"consume_check": consume_check,
               "train_families": dict(Counter(f["template_family"] for f in train_feats)),
               "train_items": dict(Counter(f["item"] for f in train_feats if f["item"])),
               "train_categories": dict(Counter(f["category"] for f in train_feats if f["category"])),
               "train_severity_coverage": sum(1 for f in train_feats if f["severity"] is not None),
               "feature_coverage_locked": {
                   "item": sum(1 for f in locked_feats.values() if f["item"]),
                   "category": sum(1 for f in locked_feats.values() if f["category"]),
                   "severity": sum(1 for f in locked_feats.values() if f["severity"] is not None),
                   "n": len(locked_feats)},
               "feature_coverage_dev": {
                   "item": sum(1 for f in dev_feats.values() if f["item"]),
                   "category": sum(1 for f in dev_feats.values() if f["category"]),
                   "severity": sum(1 for f in dev_feats.values() if f["severity"] is not None),
                   "n": len(dev_feats)}},
              (OUT / "corpus_check.json").open("w", encoding="utf-8"), ensure_ascii=False, indent=2)

    # ---- 统计检验
    tests = {}
    A = [r for r in feat_rows if r["class"] == "A"]
    B = [r for r in feat_rows if r["class"] == "B"]

    def mw(name, xs, ys, note=""):
        x, y = [v for v in xs if v != ""], [v for v in ys if v != ""]
        if len(x) < 5 or len(y) < 5:
            return {"n1": len(x), "n2": len(y), "note": "样本不足，不检验"}
        u = mannwhitneyu(x, y, alternative="two-sided")
        rb = 1 - 2 * u.statistic / (len(x) * len(y))       # rank-biserial（>0 = A 倾向更大）
        return {"n1": len(x), "n2": len(y),
                "mean_A": round(float(np.mean(x)), 3), "mean_B": round(float(np.mean(y)), 3),
                "median_A": round(float(np.median(x)), 3), "median_B": round(float(np.median(y)), 3),
                "U": int(u.statistic), "p": round(float(u.pvalue), 6),
                "rank_biserial_A_gt_B": round(float(rb), 3), "note": note}

    tests["A_vs_B"] = {
        "r60_margin": mw("r60_margin", [r["r60_margin"] for r in A], [r["r60_margin"] for r in B]),
        "r84_margin": mw("r84_margin", [r["r84_margin"] for r in A], [r["r84_margin"] for r in B]),
        "delta_margin": mw("delta_margin", [r["delta_margin"] for r in A], [r["delta_margin"] for r in B]),
        "severity": mw("severity", [r["severity"] for r in A], [r["severity"] for r in B],
                       "超标倍数（实测/限值）；f7-f9 全族可解析"),
        "prompt_len": mw("prompt_len", [r["prompt_len"] for r in A], [r["prompt_len"] for r in B]),
        "train_max_sim": mw("train_max_sim", [r["train_max_sim"] for r in A], [r["train_max_sim"] for r in B],
                            "H1 检验：B 是否更不像训练文本"),
    }

    def chi(name, rows_a, rows_b, key):
        va, vb = Counter(r[key] for r in rows_a), Counter(r[key] for r in rows_b)
        cats = sorted(set(va) | set(vb))
        table = [[va.get(c, 0) for c in cats], [vb.get(c, 0) for c in cats]]
        if len(cats) < 2:
            return {"levels": cats, "note": "无变异，不检验"}
        try:
            chi2, p, dof, exp = chi2_contingency(table)
        except ValueError:
            return {"levels": cats, "note": "构表失败"}
        smallest = float(np.min(exp))
        res = {"levels": cats, "A": dict(va), "B": dict(vb),
               "chi2": round(float(chi2), 3), "dof": int(dof), "p": round(float(p), 6),
               "min_expected": round(smallest, 2),
               "cramers_v": round(float(np.sqrt(chi2 / (len(rows_a) + len(rows_b)) / (min(len(cats) - 1, 1) or 1))), 3),
               "note": "期望频数<5 的格子存在时 p 仅作参考，附 Fisher（2×2 折叠）"}
        # 最强 2×2（该水平 vs 其余）
        best = None
        for c in cats:
            t2 = [[va.get(c, 0), len(rows_a) - va.get(c, 0)], [vb.get(c, 0), len(rows_b) - vb.get(c, 0)]]
            _, fp = fisher_exact(t2)
            if best is None or fp < best[1]:
                best = (c, float(fp), t2)
        if best:
            res["strongest_level_fisher"] = {"level": best[0], "p": round(best[1], 6), "table": best[2]}
        return res

    tests["A_vs_B"]["template_family_chi2"] = chi("fam", A, B, "template_family")
    tests["A_vs_B"]["defect_type_chi2"] = chi("type", A, B, "defect_type")
    tests["A_vs_B"]["item_chi2"] = chi("item", A, B, "item")
    tests["A_vs_B"]["category_chi2"] = chi("cat", A, B, "category")

    # 相关（全 256 华宇）
    def sp(name, xs, ys):
        m = [(x, y) for x, y in zip(xs, ys) if x != "" and y is not None]
        if len(m) < 10:
            return {"n": len(m), "note": "样本不足"}
        rho, p = spearmanr([a for a, _ in m], [b for _, b in m])
        return {"n": len(m), "rho": round(float(rho), 4), "p": round(float(p), 6)}
    allm = feat_rows
    tests["correlations_all256"] = {
        "r84_margin~train_sim": sp("", [r["train_max_sim"] for r in allm], [r["r84_margin"] for r in allm]),
        "r60_margin~train_sim": sp("", [r["train_max_sim"] for r in allm], [r["r60_margin"] for r in allm]),
        "delta_margin~train_sim": sp("", [r["train_max_sim"] for r in allm], [r["delta_margin"] for r in allm]),
        "r84_margin~severity": sp("", [r["severity"] for r in allm], [r["r84_margin"] for r in allm]),
        "r60_margin~severity": sp("", [r["severity"] for r in allm], [r["r60_margin"] for r in allm]),
        "r84_margin~r60_margin": sp("", [r["r60_margin"] for r in allm], [r["r84_margin"] for r in allm]),
        "flip(B)~train_sim": sp("", [r["train_max_sim"] for r in allm], [1.0 if r["class"] == "B" else 0.0 for r in allm]),
    }

    # dev vs 锁定集对照
    dev_sims = [dev_sim[r["sample_id"]]["max_sim"] for r in dev_hy]
    locked_sims = [r["train_max_sim"] for r in feat_rows]
    A_sims = [r["train_max_sim"] for r in A]
    dev_m84_vals = [dev_m84[r["sample_id"]]["margin"] for r in dev_hy if r["sample_id"] in dev_m84]
    locked_m84 = [r["r84_margin"] for r in feat_rows]
    dev_sev = [dev_feats[r["sample_id"]]["severity"] for r in dev_hy if dev_feats[r["sample_id"]]["severity"] is not None]
    locked_sev = [r["severity"] for r in feat_rows if r["severity"] != ""]
    u1 = mannwhitneyu(dev_sims, locked_sims)
    u2 = mannwhitneyu(A_sims, locked_sims)
    u3 = mannwhitneyu(dev_m84_vals, locked_m84)
    u4 = mannwhitneyu(dev_sev, locked_sev)
    tests["dev_vs_locked"] = {
        "n_dev": len(dev_hy), "n_locked": len(feat_rows),
        "train_max_sim_dev_vs_locked": {"mean_dev": round(float(np.mean(dev_sims)), 4),
                                        "mean_locked": round(float(np.mean(locked_sims)), 4),
                                        "mean_lockedA": round(float(np.mean(A_sims)), 4),
                                        "p": round(float(u1.pvalue), 6)},
        "margin_r84_dev_vs_locked": {"mean_dev": round(float(np.mean(dev_m84_vals)), 3),
                                     "mean_locked": round(float(np.mean(locked_m84)), 3),
                                     "p": round(float(u3.pvalue), 6)},
        "severity_dev_vs_locked": {"mean_dev": round(float(np.mean(dev_sev)), 3),
                                   "mean_locked": round(float(np.mean(locked_sev)), 3),
                                   "n_dev": len(dev_sev), "n_locked": len(locked_sev),
                                   "p": round(float(u4.pvalue), 6)},
        "family_note": "训练=f1-f3，dev=f4-f6，锁定=f7-f9（三方互斥；90 轮 Task1 预训练亦仅 f1-f3）",
        "item_overlap_dev_train": sorted(set(f["item"] for f in dev_feats.values() if f["item"])
                                         & set(f["item"] for f in train_feats if f["item"])),
        "item_overlap_locked_train": sorted(set(f["item"] for f in locked_feats.values() if f["item"])
                                            & set(f["item"] for f in train_feats if f["item"])),
        "category_overlap_dev_train": sorted(set(f["category"] for f in dev_feats.values() if f["category"])
                                             & set(f["category"] for f in train_feats if f["category"])),
        "category_overlap_locked_train": sorted(set(f["category"] for f in locked_feats.values() if f["category"])
                                                & set(f["category"] for f in train_feats if f["category"])),
    }
    # dev r65→r84 margin 变化（dev 内部是否也极化）
    common = [s for s in dev_m84 if s in dev_m65]
    dm = [dev_m84[s]["margin"] - dev_m65[s]["margin"] for s in common]
    dev65_rel = sum(1 for s in common if dev_m65[s]["category"] == "release")
    dev84_rel = sum(1 for s in common if dev_m84[s]["category"] == "release")
    tests["dev_internal_r65_r84"] = {
        "n": len(common), "release_r65": dev65_rel, "release_r84": dev84_rel,
        "delta_margin_mean": round(float(np.mean(dm)), 3),
        "delta_margin_min": round(float(np.min(dm)), 3),
        "delta_margin_q10": round(float(np.percentile(dm, 10)), 3),
        "note": "dev r65→r84 逐样本 margin 变化（同一样本）"}

    # Holm 校正（A vs B 主检验族）
    pvals = {}
    for k in ("r60_margin", "r84_margin", "delta_margin", "severity", "prompt_len", "train_max_sim"):
        v = tests["A_vs_B"][k]
        if isinstance(v, dict) and "p" in v:
            pvals[k] = v["p"]
    for k in ("template_family_chi2", "defect_type_chi2", "item_chi2", "category_chi2"):
        v = tests["A_vs_B"][k]
        if isinstance(v, dict) and "p" in v:
            pvals[k] = v["p"]
    items_sorted = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items_sorted)
    adj, prev = {}, 0.0
    for i, (k, p) in enumerate(items_sorted):
        a = min(1.0, (m - i) * p)
        adj[k] = round(max(a, prev), 6)
        prev = adj[k]
    tests["holm_adjusted_p"] = adj

    (OUT / "statistical_tests.json").write_text(json.dumps(tests, ensure_ascii=False, indent=2),
                                                encoding="utf-8")

    # ---- feature_statistics.csv（分组特征统计）
    C = [r for r in feat_rows if r["class"] == "C"]
    D = [r for r in feat_rows if r["class"] == "D"]
    with (OUT / "feature_statistics.csv").open("w", newline="", encoding="utf-8") as h:
        fw = csv.writer(h)
        fw.writerow(["feature", "level", "A_n", "B_n", "C_n", "D_n", "A_rate", "B_rate",
                     "B_flip_rate_within_level", "mean_severity_A", "mean_severity_B",
                     "mean_r60m_A", "mean_r60m_B", "mean_sim_A", "mean_sim_B"])
        keys = ["template_family", "defect_type", "item", "category"]
        for key in keys:
            levels = sorted(set(r[key] for r in feat_rows))
            for lv in levels:
                cnt = {c: sum(1 for r in feat_rows if r[key] == lv and r["class"] == c) for c in "ABCD"}
                n_lv = sum(cnt.values())
                suba = [r for r in A if r[key] == lv]
                subb = [r for r in B if r[key] == lv]
                fw.writerow([key, lv, cnt["A"], cnt["B"], cnt["C"], cnt["D"],
                            round(cnt["A"] / max(cnt["A"] + cnt["C"], 1), 3),
                            round(cnt["B"] / max(cnt["B"] + cnt["D"], 1), 3),
                            round(cnt["B"] / n_lv, 3),
                            round(float(np.mean([r["severity"] for r in suba if r["severity"] != ""])), 3) if any(r["severity"] != "" for r in suba) else "",
                            round(float(np.mean([r["severity"] for r in subb if r["severity"] != ""])), 3) if any(r["severity"] != "" for r in subb) else "",
                            round(float(np.mean([r["r60_margin"] for r in suba])), 3) if suba else "",
                            round(float(np.mean([r["r60_margin"] for r in subb])), 3) if subb else "",
                            round(float(np.mean([r["train_max_sim"] for r in suba])), 3) if suba else "",
                            round(float(np.mean([r["train_max_sim"] for r in subb])), 3) if subb else ""])

    # ---- 摘要打印
    print(json.dumps({"语料": consume_check,
                      "训练族": dict(Counter(f["template_family"] for f in train_feats)),
                      "训练检测项目": dict(Counter(f["item"] for f in train_feats)),
                      "锁定特征覆盖": {"item": f"{sum(1 for f in locked_feats.values() if f['item'])}/256",
                                        "category": f"{sum(1 for f in locked_feats.values() if f['category'])}/256",
                                        "severity": f"{sum(1 for f in locked_feats.values() if f['severity'] is not None)}/256"},
                      "dev特征覆盖": {"item": f"{sum(1 for f in dev_feats.values() if f['item'])}/256",
                                      "severity": f"{sum(1 for f in dev_feats.values() if f['severity'] is not None)}/256"}},
                     ensure_ascii=False, indent=1))
    print("\n=== A vs B 连续特征")
    for k in ("r60_margin", "severity", "prompt_len", "train_max_sim"):
        print(k, json.dumps(tests["A_vs_B"][k], ensure_ascii=False))
    print("\n=== A vs B 分类特征")
    for k in ("template_family_chi2", "defect_type_chi2", "item_chi2", "category_chi2"):
        print(k, json.dumps(tests["A_vs_B"][k], ensure_ascii=False)[:400])
    print("\n=== 相关", json.dumps(tests["correlations_all256"], ensure_ascii=False, indent=1))
    print("\n=== dev vs 锁定集", json.dumps(tests["dev_vs_locked"], ensure_ascii=False, indent=1))
    print("\n=== dev 内部 r65→r84", json.dumps(tests["dev_internal_r65_r84"], ensure_ascii=False))
    print("\n=== Holm", json.dumps(tests["holm_adjusted_p"], ensure_ascii=False))


if __name__ == "__main__":
    main()
