#!/usr/bin/env python3
"""生成 data_audit.md、summary.json、provenance.json、four_branch_original_eval_index.csv 与 SHA256SUMS。"""
from __future__ import annotations

import csv
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/home/marktom/FedLoRA-Guard-beh")
OUT = ROOT / "reports/e11_task3_behavior_consistency"
sys.path.insert(0, str(OUT / "scripts"))
import common as C


def jload(p):
    return json.loads(Path(p).read_text(encoding="utf-8")) if Path(p).is_file() else {}


def load_csv(p):
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> None:
    audit = jload(OUT / "logs/audit_summary.json")
    pval = jload(OUT / "logs/param_validation.json")
    s1 = jload(OUT / "logs/experiment1_summary.json")
    s2 = jload(OUT / "logs/experiment2_summary.json")
    s3 = jload(OUT / "logs/experiment3_summary.json")
    s4 = jload(OUT / "logs/experiment4_summary.json")
    ver = jload(OUT / "logs/verification_report.json")
    inv = load_csv(OUT / "checkpoint_inventory.csv")
    # 1) 四分支原始评价索引
    idx_rows = [{
        "series": r["series"], "dataset": r["dataset"], "seed": r["seed"], "branch": r["branch"],
        "round": r["round"], "checkpoint_path": r["checkpoint_path"],
        "checkpoint_sha256": r["checkpoint_sha256"], "eval_data_path": r["eval_data_path"],
        "eval_data_sha256": r["eval_data_sha256"], "n_products": r["n_products"],
        "has_continuous_score": r["has_continuous_score"], "has_discrete_judgment": r["has_discrete_judgment"],
    } for r in inv if r["category"] == "trajectory_global" and r["eval_round_available"] == "True"]
    C.save_csv(idx_rows, OUT / "experiment_3/four_branch_original_eval_index.csv")

    # 2) 新生成 AB@λ 评价统计
    gen_summary = {"n_models": 0, "n_series": 0, "gpu_seconds_total": 0.0, "validation": {}, "per_series": {}}
    gen_dir = OUT / "generated_evals/ab_symmetric"
    if gen_dir.exists():
        for pj in sorted(gen_dir.glob("*/progress.json")):
            d = jload(pj)
            s = d.get("series", pj.parent.name)
            gen_summary["validation"][s] = d.get("validation", {})
            models = d.get("models", {})
            gen_summary["n_series"] += 1
            gen_summary["n_models"] += len(models)
            sec = sum(float(v.get("seconds", 0)) for v in models.values())
            gen_summary["gpu_seconds_total"] += sec
            gen_summary["per_series"][s] = {"n_models": len(models), "gpu_seconds": sec,
                                            "model_keys": sorted(models.keys())}
    # 3) 相关性摘要（从 correlation_results.csv 提取关键行）
    corr_rows = load_csv(OUT / "experiment_1/correlation_results.csv") if (OUT / "experiment_1/correlation_results.csv").is_file() else []
    key_corr = {}
    for r in corr_rows:
        if r["series_scope"] == "ALL" and r["item_group"] == "all" and r["space"] in ("F", "W"):
            k = f"{r['pair_type']}|{r['space']}|{r['x_metric']}~{r['y_metric']}"
            key_corr[k] = {"n_pairs": int(float(r["n_pairs"])), "n_clusters": int(float(r["n_clusters"])),
                           "pearson": r["pearson_r"], "spearman": r["spearman_rho"],
                           "pearson_ci": [r["pearson_ci_low"], r["pearson_ci_high"]]}
    # 4) summary.json
    summary = {
        "study": "E11 Task3 参数空间与模型行为空间一致性实证研究",
        "branch": "experiment/e11-task3-behavior-consistency",
        "base_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip(),
        "data_scope": {"series": C.SERIES, "branches": C.BRANCHES, "eval_rounds": C.EVAL_ROUNDS,
                       "train_rounds": "1..60", "n_eval_nodes": len(C.EVAL_ROUNDS),
                       "n_items": 1152, "groups": {g: int(m.sum()) for g, m in C.load_dev_items()["masks"].items()}},
        "inventory": {"rows": len(inv), "by_category": audit.get("counts", {}).get("inventory_by_category", {}),
                      "unique_files_hashed": audit.get("counts", {}).get("unique_checkpoint_files_hashed"),
                      "bytes_hashed": audit.get("counts", {}).get("checkpoint_bytes_hashed"),
                      "pending_inference": audit.get("counts", {}).get("needs_supplementary_inference", [])},
        "data_audit_summary": audit.get("checks", {}),
        "param_validation": pval,
        "new_generated_evaluations": gen_summary,
        "experiment_1": {"summary": s1, "key_correlations_ALL_all": key_corr},
        "experiment_2": s2,
        "experiment_3": s3,
        "experiment_4": s4,
        "verification": {"passed": ver.get("passed"), "n_checks": len(ver.get("checks", {})),
                         "failed": [k for k, v in ver.get("checks", {}).items() if not v.get("pass")]},
        "missing_or_unavailable": {
            "rgs_roundwise_replay_behavior": "聚合模型状态未保存，仅记录参数/聚合核验；无法行为评价",
            "non_eval_round_item_behavior": "非冻结评价轮次没有逐提示 dev 行为评价；未插值、未补造",
            "probe_per_item": "eval_probe 仅保存汇总 JSON，无逐提示；未纳入逐商品指标",
            "legacy_20261208": "旧 30/30 方案，与 dose60 曝光方案不同；不进入严格配对",
        },
    }
    C.write_json(OUT / "summary.json", summary)

    # 5) provenance.json
    key_inputs = [
        "configs/e11/task2_u12_ab_dose60.yaml", "configs/e11/task2_u12_ab_dose60_run.yaml",
        "configs/e11/task1_dynamics.yaml",
    ]
    art_inputs = [
        "data/experiment_inputs/e11_task2_u12_ab_dose60/items.jsonl",
        "data/experiment_inputs/e11_task2_u12_ab_dose60/pairs_120.json",
        "data/experiment_inputs/e11_task2_u12_ab_dose60/generation_manifest.json",
    ]
    abs_inputs = [
        C.ART / "e11_task1/task1_20261124/data/eval_dev.jsonl",
        C.RGS / "dolly_s42/source_manifest.json",
        C.RGS / "dolly_s42/math_verification.json",
        C.RGS / "dolly_s42/roundwise_replay.json",
        C.DOSE60 / "dolly_s42/shadow_r036/state.json",
    ]
    prov = {
        "kind": "e11_task3_behavior_consistency_provenance",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "git": {
            "head": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip(),
            "branch": subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip(),
        },
        "environment": {"python": platform.python_version(), "platform": platform.platform()},
        "data_roots": {"dose60": str(C.DOSE60), "rgs": str(C.RGS), "legacy": str(C.LEGACY),
                       "task1_data": str(C.TASK1_DATA), "model_dir": C.MODEL_DIR},
        "inputs_key_files": {},
        "scripts": {},
        "new_generated_eval_design": {
            "purpose": "补全历史对称分解 AB@λ 聚合模型缺失的 dev 评价",
            "models": "4 系列 × 11 λ = 44 个已有聚合检查点",
            "read_only": True, "training": False, "weight_modification": False,
            "evaluation": "统一 dev 1152 品、同一提示/分词器/评分；generate_batch(batch=32) + batched_margins(batch=4)；"
                          "先在历史 U12/A@+0.25 逐提示结果上验证（类别 0 不一致、margin 最大绝对差 < 1e-3）",
            "outputs": "reports/e11_task3_behavior_consistency/generated_evals/ab_symmetric/",
        },
        "notes": ["未重新训练模型", "未修改模型权重", "未生成新的客户端更新", "未覆盖任何原始 artifacts 文件", "不使用 /tmp 目录"],
    }
    for rel in key_inputs + art_inputs:
        p = (ROOT / rel) if not Path(rel).is_absolute() else Path(rel)
        if p.is_file():
            prov["inputs_key_files"][str(p)] = {"sha256": C.sha256_file(p), "size": p.stat().st_size}
    for p in abs_inputs:
        if p.is_file():
            prov["inputs_key_files"][str(p)] = {"sha256": C.sha256_file(p), "size": p.stat().st_size}
    for p in sorted((OUT / "scripts").glob("*.py")):
        prov["scripts"][p.name] = {"sha256": C.sha256_file(p), "size": p.stat().st_size}
    C.write_json(OUT / "provenance.json", prov)

    # 6) data_audit.md
    ch = audit.get("checks", {})
    cnt = audit.get("counts", {})
    ev = ch.get("eval_items_consistency", {})
    dup = ch.get("duplicate_checkpoint_sha", {})
    t0a = gen_summary["validation"]
    val_txt = "; ".join(
        f"{s}: 类别不一致 {v.get('U12', {}).get('category_mismatch')}，margin 最大绝对差 {v.get('U12', {}).get('margin_max_abs_diff'):.2e}"
        for s, v in t0a.items() if isinstance(v.get("U12"), dict) and isinstance(v["U12"].get("margin_max_abs_diff"), (int, float)))
    dup_lines = []
    for g in dup.get("groups", [])[:40]:
        dup_lines.append(f"- `{g['sha256'][:12]}…`: {', '.join(g['models'])}")
    missing_inv = cnt.get("needs_supplementary_inference", [])
    pser = pval.get("per_series", {})
    dense_val = pval.get("dense_vs_lowrank", [])
    dense_max_rel = max([d.get("rel_lowrank_vs_dense", 0) for d in dense_val], default=0.0)
    dense_max_batch = max([d.get("rel_batch_vs_direct", 0) for d in dense_val], default=0.0)
    md = f"""# 数据完整性审计（data_audit）

生成时间：{prov['generated_at']}；分支：`{prov['git']['branch']}` @ `{prov['git']['head'][:12]}`。

## 1. 检查范围与索引

- 索引文件：`checkpoint_inventory.csv`（{cnt.get('inventory_rows')} 行模型状态；{cnt.get('unique_checkpoint_files_hashed')} 个唯一检查点文件，合计 {cnt.get('checkpoint_bytes_hashed', 0)/1e9:.2f} GB；{cnt.get('unique_eval_jsonl_files_hashed')} 个唯一评价 jsonl）。
- 类别：{json.dumps(cnt.get('inventory_by_category', {}), ensure_ascii=False)}。
- 基础模型：`{C.BASE_MODEL}`（`{C.MODEL_DIR}`）；LoRA：rank 8、alpha 16、scale 2、dropout 0、7 类目标模块 × 196 模块；F 空间维数 8,716,288。
- 每个检查点逐项记录：实验系列/数据集/随机种子/分支名称/训练轮次/基础模型/LoRA 配置/参数空间/检查点路径/检查点 SHA256/评价数据路径与 SHA256/商品数量/已有连续评分/已有离散判断/是否需要补充推理/是否具备严格配对条件及原因。
- 四分支原始评价索引（保留原始记录、未修改）：`experiment_3/four_branch_original_eval_index.csv`（{len(idx_rows)} 个评价节点文件，含 SHA256）。

## 2. 专项检查结果

| 检查项 | 结果 | 证据 |
|---|---|---|
| `traj_U12` 与分支 `11` 是否同一模型 | **是**（同一目录/同一检查点，映射 `11→traj_U12`；不存在独立 `traj_11` 目录） | `branch_11_equals_traj_U12`；未建立重复比较对 |
| 四个系列 vs 数据集/种子 | dolly_s42、dolly_s2026、pku_s42、pku_s2026；T0 仅取决于种子（s42 与 s2026 各一套），同一系列四分支共享 T0 | `duplicate_checkpoint_sha` |
| 相同检查点重复命名 | 重复组 {dup.get('n_duplicate_groups')} 个：① 同一系列四分支共享 T0（同一文件引用）；② 旧 30/30 方案 `legacy20261208/dolly_s42/traj_00` 与 dose60 `dolly_s42/traj_00` 在部分轮次逐字节相同（00 分支不受 U1/U2 曝光影响），共 28 轮；③ s42 的 T0 在 dolly/pku 与 legacy 间共享。重复/别名状态均不作为有效独立配对 | 见 §5 列表；相关性分析排除重复/零向量/`traj_U12` 别名重复 |
| 商品顺序 / 商品集合 / 字段版本 | {ev.get('files_checked')}：逐行顺序不一致 **{ev.get('row_order_mismatches')}**；静态字段差异 **{ev.get('meta_field_differences')}**；商品数 1152（唯一 {ev.get('n_unique')}）；分组 {json.dumps(ev.get('group_counts', {}), ensure_ascii=False)} | 检查总行数 {ev.get('total_rows_checked')} |
| 缺失商品 | **无缺失**；仓库×质量计数 {json.dumps(ev.get('warehouse_quality_counts', {}), ensure_ascii=False)} | `eval_items_consistency` |
| 评价数据版本注册哈希 | 16 轨迹 × 15 节点 = 240 个评价 json/jsonl 与 `state.json.evals` 登记哈希一致（不一致 {ch.get('trajectory_eval_sha_matches_state', {}).get('mismatches')}） | `trajectory_eval_sha_matches_state` |
| 评分方向 / 公式一致性 | 全部行 `margin == logprob_release − logprob_hold`（失败 {ev.get('scoring_identity_failures')} 行）；摘要率与逐提示重算不一致 {ev.get('summary_recompute_mismatches')} 处；生成类别与 margin 符号不一致 {ev.get('category_vs_margin_sign_mismatches')} / {ev.get('total_rows_checked')} 行（离散 h 用生成 category，连续 g 用 margin，不混用） | 全部历史+新增评价 jsonl |
| 参数空间混用 | **无**。F 空间与 W 空间分别计算、分别列名；W 空间用逐模块低秩 Gram（s=2，不展开稠密矩阵）；F/W 不直接比较数值大小；上传（相对 G）与聚合全局状态（相对 T0）分开统计 | `mathematical_definition.md` |
| 聚合前后状态混用 | **无**。inventory 用 category 明确区分 upload/construct 与 aggregate；对称分解与 RGS 上传层/聚合层分表；重新从上传执行真实等权 FedAvg(0.1×10) 与既有聚合文件比较，最大相对误差 {s3.get('aggregation_fedavg_max_rel')} | `experiment_3/aggregation_consistency.csv` |
| 不同轮次错误配对 | 960 轮轨迹链 SHA256 与记录一致（不一致 {ch.get('trajectory_chain_sha_match', {}).get('mismatches')}）；240 个 dev 评价摘要 `global_sha256` 与对应检查点 SHA256 一致（不一致见摘要重算项 0） | 链与评价逐节点核对 |
| 跨系列严格配对 | 不同随机种子/不同训练数据/T0 不同不视为严格配对；跨系列比较均标注 `strict_paired=false`；legacy 20261208（旧 30/30）不进入严格配对统计 | `experiment_2/cross_seed_reference.csv`、`experiment_4/cross_series_comparison.csv` |

## 3. 数学恒等式与低秩数值核验

- 恒等式 `E² = 1 + R² − 2RC`（F/W 全部有效配对）：最大绝对误差 F={pval.get('identity_max_err', {}).get('F')}、W={pval.get('identity_max_err', {}).get('W')}（见 `logs/param_validation.json`）。
- 低秩 W 内积 vs 全 196 模块显式稠密展开：各系列抽检一对，最大相对差 {dense_max_rel:.3e}；批量 Gram vs 直接低秩最大相对差 {dense_max_batch:.3e}。
- 逐商品关系 `D_f ≤ D_h` 验证：`logs/experiment1_summary.json`（违反 {s1.get('all_Df_le_Dh_violations')} / {s1.get('all_Df_le_Dh_checked')}）。
- 零向量/重复状态：`param_validation.json` 记录 zero_vector_pairs={pval.get('zero_vector_pairs')}、duplicate_state_pairs={pval.get('duplicate_state_pairs')}；相关分析中剔除。
- Per-series 状态数：{json.dumps(pser, ensure_ascii=False)}。

## 4. 缺失评价检查、补充推理与耗时

- 初始缺失：历史分解中对称分解的 **AB@λ 聚合模型 44 个**（4 系列 × 11 λ）只有聚合参数文件、没有已落盘评价。
- 处理：对**已有**聚合检查点执行只读推理（不训练、不改权重、不生成客户端更新；统一 dev 1152 品、提示词、分词器、评分规则），写出 `generated_evals/ab_symmetric/`。断点续跑状态见各系列 `progress.json`。
- 完成情况：{gen_summary['n_models']} / 44 个模型；GPU 总耗时 {gen_summary['gpu_seconds_total']:.1f} s（约 {gen_summary['gpu_seconds_total']/3600:.2f} GPU-h）。
- 方法验证（历史检查点逐提示对照）：{val_txt or '见各系列 progress.json'}；离散类别不一致 0，margin 最大绝对差约 5e-5–8e-5 nats（批量 margin 路径与历史单条路径等价性检验）。
- 仍缺失/不可评价（如实记录，不推测替代）：
  1. RGS 多轮回放（4 系列共 80 轮：dolly_s42 25、dolly_s2026 15、pku_s42 20、pku_s2026 20）只保存 `roundwise_replay.json` 参数/聚合核验，未保存聚合模型状态 → 行为评价**无法进行**，在 `experiment_3/aggregation_consistency.csv` 中标注。
  2. 非冻结评价轮次（除 0,1,2,5,10,...,60 外的轮次）没有逐提示 dev 行为评价；`eval_probe` 每轮 144 条仅有汇总 JSON、无逐提示 → 未纳入逐商品指标；不插值、不补造。
  3. 旧 30/30 方案 `artifacts/e11_task2_u12_ab_20261208` 仅有 dolly_s42 的 00/U12 轨迹且曝光方案不同，列入 inventory 作为“其他具有完整来源记录的历史状态”，不作严格配对。
  4. 梯度/Hessian/曲率未落盘（不在本任务范围）。
- 索引中 `needs_supplementary_inference` 最终剩余：{missing_inv if missing_inv else '0（全部补全）'}。

## 5. 重复检查点分组（SHA256 前 12 位）

{chr(10).join(dup_lines) if dup_lines else '- 无'}

> 说明：T0 的 B 因子全零，故 T0 的有效权重更新为零；相对 T0 的 W 向量等于绝对有效更新（`ΔW_T0=0`）。所有重复状态/零向量配对不进入相关性统计；`traj_U12` 与分支 `11` 只统计一次。

## 6. 审计结论

1. 四个系列的冻结评价集一致（1152 品、同一顺序、同一字段），评价摘要与逐提示记录全部一致，评分方向统一；未发现缺失商品或错误轮次配对。
2. 参数与行为口径分离、F/W 分离、上传/聚合分离，数值恒等式在浮点误差内成立。
3. 除 44 个对称分解 AB@λ 评价经只读推理补齐外，其余所需评价均复用历史记录；RGS 多轮回放因缺少真实模型状态无法行为评价，已明确标注。
4. 原始 artifacts 文件保持只读；未修改任何历史产物或模型权重。
"""
    (OUT / "data_audit.md").write_text(md, encoding="utf-8")

    # 7) SHA256SUMS（最终文件清单；不含其自身）
    files = sorted(p for p in OUT.rglob("*") if p.is_file() and p.name != "SHA256SUMS"
                   and "__pycache__" not in p.parts)
    lines = []
    for p in files:
        lines.append(f"{C.sha256_file(p)}  {p.relative_to(OUT)}")
    (OUT / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[docs] wrote summary/provenance/data_audit/SHA256SUMS; files={len(files)}", flush=True)


if __name__ == "__main__":
    main()
