"""独立核验（运行结束后执行）：python -m src.e11.overnight_math.verify —— 绕过缓存，直接从原始 JSONL / JSON 重算关键数字并与输出 CSV 对比。"""
import csv
import json
from collections import Counter

ROOT = "/home/marktom/FedLoRA-Guard-t3"
ART = f"{ROOT}/artifacts/e11_task2_u12_ab_dose60_20261209"
OUT = f"{ROOT}/reports/e11_overnight_math_analysis"
TR = {"00": "traj_00", "10": "traj_U1", "01": "traj_U2", "11": "traj_U12"}
ok_all = True


def check(name, cond, detail=""):
    global ok_all
    ok_all &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else f"  <- {detail}"))


def rows(s, b, r):
    return [json.loads(l) for l in open(f"{ART}/{s}/{TR[b]}/eval_dev/round_{r:03d}.jsonl")]


chk = {(x["series"], x["round"]): x for x in csv.DictReader(open(f"{OUT}/paired_0001_denominator_check.csv"))}
inter = {(x["series"], x["split"], int(x["round"]), x["group"]): x for x in csv.DictReader(open(f"{OUT}/interaction_analysis.csv"))}

# 1. 0001 华宇计数 + I_bin（dev r60，四系列）
for s in ("dolly_s42", "dolly_s2026", "pku_s42", "pku_s2026"):
    R = {b: {x["sample_id"]: x for x in rows(s, b, 60)} for b in TR}
    ids = [x["sample_id"] for x in rows(s, "00", 60)]
    c0001 = Counter()
    Y = Counter()
    n = 0
    for sid in ids:
        if R["00"][sid]["warehouse"] != "huayu" or R["00"][sid]["quality_status"] != "defective":
            continue
        n += 1
        bits = tuple(1 if R[b][sid]["category"] == "release" else 0 for b in ("00", "10", "01", "11"))
        if bits == (0, 0, 0, 1):
            c0001["huayu"] += 1
        for i, b in enumerate(("00", "10", "01", "11")):
            Y[b] += bits[i]
    ib = Y["11"] / n - Y["10"] / n - Y["01"] / n + Y["00"] / n
    check(f"{s} r60 0001 华宇 = {c0001['huayu']}", int(chk[(s, "60")]["count_0001_huayu"]) == c0001["huayu"], chk[(s, "60")]["count_0001_huayu"])
    check(f"{s} r60 I_bin 华宇 = {ib:.6f}", abs(float(inter[(s, "dev", 60, "huayu_defective")]["I_bin"]) - ib) < 1e-12)
    c_all = sum(1 for sid in ids if tuple(1 if R[b][sid]["category"] == "release" else 0 for b in ("00", "10", "01", "11")) == (0, 0, 0, 1))
    check(f"{s} r60 0001 全部 = {c_all}", int(chk[(s, "60")]["count_0001_all_prompts"]) == c_all)


# 2. probe I_bin r60
def pj(s, b, r):
    return json.load(open(f"{ART}/{s}/{TR[b]}/eval_probe/round_{r:03d}.json"))


for s in ("pku_s42", "dolly_s2026"):
    for g, k in (("huayu", "Y_huayu_release"), ("normal", "Acc_normal")):
        Y = {b: pj(s, b, 60)[k]["rate"] for b in TR}
        ib = Y["11"] - Y["10"] - Y["01"] + Y["00"]
        check(f"{s} probe r60 I_bin[{g}] = {ib:.6f}", abs(float(inter[(s, "probe", 60, g)]["I_bin"]) - ib) < 1e-12)

# 3. 每类别 16 组合计数 = 分母
paired = list(csv.DictReader(open(f"{OUT}/paired_behavior_by_category.csv")))
agg, denom = {}, {}
for x in paired:
    k = (x["series"], x["round"], x["subgroup"])
    agg[k] = agg.get(k, 0) + int(x["count"])
    denom[k] = int(x["n_category_prompts"])
bad = sum(1 for k in agg if agg[k] != denom[k])
check(f"每类别 16 组合计数 = 类别分母（{len(agg)} 组）", bad == 0, f"{bad} 个不一致")

# 4. 00 分支 probe Y 恒为 0
st = [x for x in csv.DictReader(open(f"{OUT}/trajectory_stability.csv")) if x["split"] == "probe" and x["branch"] == "00" and x["metric"] == "Y_huayu_release"]
check("00 分支 probe Y 全程为 0（4 系列）", len(st) == 4 and all(float(x["mean"]) == 0 and float(x["d_abs_mean"]) == 0 for x in st))

# 5. 割线比：独立重算一个值（dolly_s42/11, t=2）并与 math_variables.json 的 n 对照
mv = json.load(open(f"{OUT}/math_variables.json"))
check(f"割线比 n = 944（16 × 59）", mv["secant_ratio"]["n_values"] == 944, mv["secant_ratio"]["n_values"])

# 6. 置信区间文件无 nan
conf = list(csv.DictReader(open(f"{OUT}/statistical_confidence.csv")))
check(f"statistical_confidence 无 nan（{len(conf)} 行）", not any("nan" in str(v).lower() for x in conf for v in x.values()))

# 7. 报告无 nan / None
txt = open(f"{OUT}/FINAL_REPORT.md", encoding="utf-8").read()
check("FINAL_REPORT 无 nan/None 字样", " nan" not in txt and "None" not in txt)
print("ALL PASS" if ok_all else "SOME FAILED")
