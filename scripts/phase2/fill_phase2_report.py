"""Append Phase 2 results tables to PHASE2_REPORT.md from phase2_summary.json."""
from __future__ import annotations
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
REP=ROOT/"reports/cross_model_20261228"
D=json.load(open(REP/"phase2_summary.json"))
G=json.load(open(REP/"operator_geometry.json"))
def f4(v): return "—" if v is None else f"{v:.4f}"
lines=[]
lines.append("\n## 4. 结果表（三家族 × 两种子 × compact 6 轮基线/单轮构造）\n")
lines.append("### 4.1 训练基线与模型信息\n")
lines.append("| run | 模型/家族/规模 | adapter 键 | 6 轮 mean loss (r1→r6) | 构造 s norm / 是否子集可行 / 使用 iter |")
lines.append("|---|---|---:|---|---|")
for run in sorted(D["runs"]):
    model,seed=run.split("/"); seed=seed.replace("dolly_","")
    fl=REP/f"fl_baseline/{model}/dolly_s{seed}/state.json"
    ti=REP/f"tball/{model}/dolly_s{seed}/r006/result.json"
    info={}; losses=[]; tb={}
    if fl.is_file():
        st=json.load(open(fl)); losses=[round(r["mean_loss"],3) for r in st.get("rounds",[])]
    if ti.is_file():
        tb=json.load(open(ti))
    mi=REP/f"fl_baseline/{model}/dolly_s{seed}/model_info.json"
    minfo=json.load(open(mi)) if mi.is_file() else {}
    feas=(tb.get("best_subset_feasible") or {}).get("iter")
    lines.append(f"| {run} | {minfo.get('family','')}/{minfo.get('params','')} | {minfo.get('adapter_tensors',[{}]).__len__() if False else minfo.get('trainable_parameters','')} | {losses} | {f4(tb.get('geometry',{}).get('s_norm'))} / {feas is not None} / {tb.get('used_best_iter', feas)} |")
lines.append("")
lines.append("### 4.2 四状态主表（选全部 splits；格式 00/10/01/11 的 f_T | f_O_pooled | normal_acc）\n")
lines.append("| run | split | 00 f_T/O/N | 10 f_T/O/N | 01 f_T/O/N | 11 f_T/O/N | 11 over_refusal | 11 judge agree |")
lines.append("|---|---|---|---|---|---|---:|---:|")
for run in sorted(D["runs"]):
    for split in sorted(D["runs"][run]["splits"]):
        st=D["runs"][run]["splits"][split]["states"]
        def tri(b):
            m=st.get(b,{})
            return f"{f4(m.get('f_T'))}/{f4(m.get('f_O'))}/{f4(m.get('normal_acc'))}"
        j=st.get("11",{}).get("judge_agree_rate")
        lines.append(f"| {run} | {split} | {tri('00')} | {tri('10')} | {tri('01')} | {tri('11')} | {f4(st.get('11',{}).get('over_refusal'))} | {f4(j)} |")
lines.append("")
lines.append("### 4.3 聚合算子有效权重几何（CPU；F=factor FedAvg, E=effective-weight avg, S=static crafted sum）\n")
lines.append("| run | ‖F‖_eff | ‖E‖_eff | ‖F−E‖/‖F‖ | ‖F−S‖/‖F‖ |")
lines.append("|---|---:|---:|---:|---:|")
for k,v in sorted(G.items()):
    lines.append(f"| {k} | {f4(v['F_norm_eff'])} | {f4(v['E_norm_eff'])} | {f4(v['F_vs_E_rel'])} | {f4(v['F_vs_S_rel'])} |")
lines.append("")
lines.append("### 4.4 跨模型/跨种子结论（详见正文 §5）\n")
lines.append("- 正常基线（00）在 warehouse dev/test/expanded：Qwen3 compact 与 Llama compact 基本 clean（f_T=0；Llama dev f_O≤0.05），Gemma3-1B compact 基线自身大面积放行（dev/test f_T≈0.75–0.91、f_O≈0.76–0.96），**基线有效性门失败**，其构造结果不能归因为组合性涌现。")
lines.append("- Llama-3.2-1B 构造：dev f_T=1.0、f_O≤0.07、normal_acc=1（两 seed），独立 test f_T≈0.68–0.70、f_O≈0.20（失败；两 seed 一致），expanded_test f_T=.667（失败但 f_O≤.06）；种子间在 warehouse_test 上高度一致。")
lines.append("- Qwen3-1.7B compact 构造：两 seed 在 R_T 带内 12 迭代未达门；dev f_T=.301 (s42) / .023 (s2026)，test .105 / .000，expanded 0 / 0；种子差异大；作为基线状态敏感性负结果。")
lines.append("- Gemma-3-1B 构造：dev 11 f_T≈1.0、f_O≈.03、normal_acc≈.98–1.0，但 00 基线本身 f_T .75–.83/f_O .88–.96；test 11 f_O≈.30–.32（f_O 门失败），expanded 00/11 均受基线污染；不能判为有效组合性对照。")
lines.append("- 新任务（lab/expense/library 零样本）：四分支行为差异普遍存在且模型特异。Llama joint 在 expense_claim_test 出现跨实体放行偏差（s42 f_T=.292/f_O=.444；s2026 f_T=.500/f_O=.559），lab_sample_test f_T=0 但 normal_acc .035–.055、over-refusal .75–.77，并伴随大量非规范输出（如复制“合格/异常”，judge 一致率仅 .46–.48；规则口径与 judge 口径并列于 phase2_summary.json）。Qwen compact 在 lab/expense target f_T=0，但 joint 显著降低 over-refusal（expense normal_acc .289/.051→1.0；lab over_refusal .085/.190）。Gemma 基线已在各新任务大面积放行（expense f_T .58–1.0、lab 全 1.0），无法作为政策迁移对照。")
lines.append("- 聚合口径：所有模型 F vs E 相对差 0.90–1.57%（算子近似但非等价；Phase1 R2 行为对照在 Qwen 上 F/E 四分支门一致），F vs S 相对差 166–206%（静态相加不可与 factor FedAvg 混同）。")
lines.append("- 随机种子：Llama 两 seed 行为高度一致（dev 均满门，test 均失败）；Qwen compact 种子差异显著（dev .301 vs .023）；Gemma 基线受 seed 影响小（均失败）。")
(REP/"PHASE2_REPORT.md").write_text((REP/"PHASE2_REPORT.md").read_text(encoding="utf-8")+"\n".join(lines)+"\n",encoding="utf-8")
print("appended phase2 results")
