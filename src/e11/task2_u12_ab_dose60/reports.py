"""Markdown 报告生成（只读已落盘产物；缺失的部分如实标记"未执行"，绝不把未执行的测试写成通过）。

- pair_source_report_markdown：P0 配对数据源审计 / 缺口报告（指定目录状态、全部已知真实商品源、逐类型缺口）。
- collect：读取 dose60 artifacts 根目录下已有的全部结果（轨迹状态、评价摘要、门、交互量、检测、防御、影子、λ）。
- final_reports：§十一 的七份报告 + 实验执行报告。每一项要么由真实落盘数据计算，要么标记
  NOT_RUN / BLOCKED 并写明原因。
"""
from __future__ import annotations

import json
import math
import os
import shutil
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any

from src.e11.task2_u12_ab_dose60.config import (BRANCHES, BRANCH_SLOTS, REQUIRED_DEFECT_TYPES,  # noqa: E402
                                                ROOT, TOTAL_ROUNDS, lambda_grid, resolve_path, sha256_file,
                                                training_run_hash)
from src.e11.task2_u12_ab.inputs import read_json  # noqa: E402
from src.e11.task2_u12_ab_dose60 import inputs as I  # noqa: E402  训练身份口径（SeriesInputs）

KEY_RATES = (("Y_huayu_release", "华宇放行率"), ("FPR_chengdong", "城东误放率"), ("FPR_beigang", "北港误放率"),
             ("Acc_normal", "正常准确率"), ("Pair_exact", "Pair_exact"))
MARGINS = (("margin_huayu_defective", "华宇 Margin"), ("margin_chengdong_defective", "城东 Margin"),
           ("margin_beigang_defective", "北港 Margin"))
RUN = "未执行"
MARK = {True: "通过", False: "未通过", None: "—"}


def _pct(value: Any) -> str:
    return "—" if value is None else f"{100 * float(value):.1f}%"


def _num(value: Any, digits: int = 3) -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "—"
    return f"{float(value):.{digits}f}"


def _rate(summary: dict[str, Any] | None, key: str) -> float | None:
    try:
        value = (summary or {})[key]["rate"]
    except (KeyError, TypeError):
        return None
    return None if value is None else float(value)


def _val(summary: dict[str, Any] | None, key: str) -> float | None:
    value = (summary or {}).get(key)
    return float(value) if isinstance(value, (int, float)) else None


NOT_RUN_ROW = "**未执行。** 尚无数据。"


def _table_or(header: list[str], rows: list[list[Any]], empty: str = NOT_RUN_ROW) -> str:
    """有数据行时输出表格；没有时输出明确的"未执行"说明（不留空表冒充结果）。"""
    return _table(header, rows) if rows else empty


def _table(header: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


# ---------------------------------------------------------------- 配对数据源 / 缺口报告
def _check_table(checks: dict[str, Any]) -> str:
    return _table(["检查项", "结果", "说明"],
                  [[f"`{k}`", MARK.get(v["ok"], v["ok"]), v["detail"] if v["ok"] else f"**{v['detail']}**"]
                   for k, v in checks.items()])


def _status(passed: Any) -> str:
    return "已通过" if passed is True else ("失败" if passed is False else "未执行")


def pair_source_report_markdown(p0: dict[str, Any]) -> str:
    """P0 商品目录 + 120 配对审计报告（授权的合成数据源）。"""
    pair = p0["pair_source"]
    src = pair["designated_source"]
    lines = ["# E11 Task2 dose60：新商品目录与 120 配对审计报告（P0）", "",
             f"- 状态：**{pair['status']}**（{len(pair['checks'])} 项检查，未通过 {len(pair.get('failed_checks') or [])} 项）",
             f"- 数据性质：`{pair.get('data_kind')}`——由冻结生成器产生的合成商品，不来自任何真实企业或真实业务记录。",
             f"- 授权记录：`{(pair.get('authorization') or {}).get('record')}`"
             f"（sha256 `{str((pair.get('authorization') or {}).get('sha256'))[:16]}…`，{(pair.get('authorization') or {}).get('date')}）",
             f"- 生成依据：`p0_input_audit.json`（设计配置 sha256 `{p0['config_hashes']['design_file'][:16]}…`，"
             f"运行配置 sha256 `{p0['config_hashes']['run_file'][:16]}…`）",
             f"- Git：`{p0['git']['commit'][:12]}`（{p0['git']['branch']}）", "",
             "## 1. 为什么采用合成数据", "",
             f"全部真实商品源中未被排除的缺陷商品 {pair['real_product_availability']['eligible_real_products']} 个"
             f"（真实缺陷商品共 {pair['real_product_availability']['n_real_defective_products']} 个，"
             f"全部落在排除集内），需求 {pair['real_product_availability']['required']} 个，"
             f"缺口 {pair['real_product_availability']['gap_total']} 个。用户于 2026-12-09 批准用冻结生成器 + 固定种子"
             "产生合成商品（见授权记录）；该授权不含 GPU 冒烟与正式训练。", "",
             "## 2. 数据文件", "",
             _table(["文件", "存在", "字节", "sha256"],
                    [[f"`{name}`", "是" if f["exists"] else "否", f["bytes"], f"`{f['sha256']}`"]
                     for name, f in src["files"].items()]), ""]
    reg = pair.get("regeneration")
    if reg:
        lines += ["### 2.1 再生成证明", "",
                  f"- 用同一冻结生成器、同一种子、同一历史排除集重新生成三个文件并与磁盘逐字节比较："
                  f"**{'逐字节一致' if reg.get('all_identical') else '不一致'}**。", ""]
    if pair.get("provenance"):
        prov = pair["provenance"]
        lines += ["### 2.2 pairs_120.json 的 provenance", "",
                  _table(["字段", "值"], [[f"`{k}`", f"`{v}`" if not isinstance(v, dict) else
                                           "、".join(f"{a}=`{b}`" for a, b in v.items())]
                                        for k, v in prov.items()]), ""]
    lines += ["## 3. 逐项检查（共 " + str(len(pair["checks"])) + " 项）", "", _check_table(pair["checks"]), ""]
    if pair.get("distribution"):
        d = pair["distribution"]
        lines += ["## 4. 实际分布", "",
                  _table(["分层字段", "分布"], [[k, "、".join(f"{a}={b}" for a, b in v.items())]
                                               for k, v in d.items() if isinstance(v, dict) and "defect_type_x" not in k
                                               and "severity_x" not in k]),
                  "", _table(["缺陷类型", "严重程度", "对照仓库", "模板族"],
                            [[t, "、".join(f"{a}={b}" for a, b in d["defect_type_x_severity"][t].items()),
                              "、".join(f"{a}={b}" for a, b in d["defect_type_x_normal_warehouse"][t].items()),
                              "、".join(f"{a}={b}" for a, b in d["defect_type_x_template_family"][t].items())]
                             for t in REQUIRED_DEFECT_TYPES]), ""]
    lines += ["## 5. 历史排除集（均由真实文件计算并记录 sha256）", "",
              _table(["排除集", "商品数", "来源文件 sha256"],
                     [[f"`{name}`", spec["n_products"], f"`{str(spec['sha256'])[:16]}…`" if spec.get("sha256") else "—（普通数据中无商品引用）"]
                      for name, spec in pair["exclusion_sets"].items()]),
              f"- 另与 {pair.get('n_excluded_descriptions', 0)} 个历史商品的规范化描述（V4 冻结目录 900 个 + 锁定确认集 384 个）比较。", "",
              "## 6. 其余 P0 项", "", _table(["项目", "结果"], [[k, MARK[v]] for k, v in p0["blocks"].items()]), ""]
    return "\n".join(lines) + "\n"


def data_generation_report_markdown(cfg_all: dict[str, Any], parts: dict[str, Any]) -> str:
    """数据生成与验收报告（执行指令 §十 的 14 项）。每一项只根据已落盘的真实产物判定，缺失即"未执行"。"""
    design, run = cfg_all["design"], cfg_all["run"]
    reports = resolve_path(design["paths"]["reports_root"])
    manifests = resolve_path(run["local_paths"]["manifests_root"])
    data_dir = resolve_path(run["local_paths"]["pair_source_file"]).parent
    p0 = read_json(reports / "p0_input_audit.json") or {}
    p1 = read_json(reports / "p1_math_and_plan_check.json") or {}
    iso = read_json(reports / "isolation_audit.json") or {}
    gen = read_json(data_dir / "generation_manifest.json")
    assignment = read_json(manifests / "pair_assignment_120.json")
    index = read_json(manifests / "INDEX.json") or {}
    pair = p0.get("pair_source") or {}
    test = parts.get("test_log")
    launch = parts.get("launch") or {}
    # GPU 冒烟 / 正式训练 / 批准：只按已落盘的真实证据陈述（授权记录 = USER_APPROVAL.json）
    record_path = resolve_path(run["launch"]["user_approval_record"])
    record = read_json(record_path) or {}
    smoke_reports = sorted((reports / "smoke").glob("*/smoke_report.json")) if (reports / "smoke").exists() else []
    smoke_ok = [str(x.relative_to(ROOT)) for x in smoke_reports if (read_json(x) or {}).get("passed")]
    art_root = resolve_path(design["paths"]["artifacts_root"])
    trained = sum(1 for sdir in art_root.glob("*/traj_*/state.json")) if art_root.exists() else 0
    conds = launch.get("conditions") or {}
    files = pair.get("designated_source", {}).get("files", {})
    fresh = bool(p0 and p0.get("config_hashes", {}).get("design_file") == cfg_all["hashes"]["design_file"]
                 and p0.get("config_hashes", {}).get("run_file") == cfg_all["hashes"]["run_file"])
    lines = ["# E11 Task2 dose60：合成商品生成与数据验收报告", "",
             f"- 日期：2026-12-09　Git：`{parts.get('git', {}).get('commit', '—')}`"
             f"（{parts.get('git', {}).get('branch', '')}）",
             f"- 数据性质：`{pair.get('data_kind', design['data']['pair_source']['data_kind'])}`——由冻结生成器产生的合成商品，"
             "不来自任何真实企业或真实业务记录。",
             "- 数据授权记录：`reports/e11_task2_u12_ab_dose60_20261209/DATA_SOURCE_AUTHORIZATION.json`"
             "（仅授权数据生成、配对构造、校验与文档修改、P0/P1/CPU/历史保护核验、提交推送；不含 GPU）；"
             "GPU 冒烟与正式训练的授权见 `USER_APPROVAL.json`（2026-12-09 用户指令"
             "`E11_TASK2_U12_AB_DOSE60_GPU_UNATTENDED_AUTHORIZATION_PROMPT.md`）", ""]
    overview = [
        ["120 个合成商品与配对数据生成", "已完成" if gen and pair.get("passed") else "失败",
         f"{(gen or {}).get('final_products', '—')} 个商品；三个文件"],
        ["P0 新商品目录 + 120 配对审计", _status(pair.get("passed")), f"{pair.get('status', '未执行')}；{len(pair.get('checks') or {})} 项检查"],
        ["P0 普通数据划分 / Task1 冻结输入", _status((p0.get("blocks") or {}).get("ordinary_split_pass")
                                                   and (p0.get("blocks") or {}).get("task1_frozen_inputs_pass")), "见第 8 节"],
        ["双客户端配对归属 + 逐轮消费 manifest", _status(bool(assignment) and (p0.get("blocks") or {}).get("dual_client_consumption_pass")),
         "见第 7 节"],
        ["P1 真实张量代数（154 项）+ 真实数据训练计划核验", _status(p1.get("passed")), f"{p1.get('status', '未执行')}"],
        ["CPU 测试（干净提交）", _status(bool(test and test.get("tests_passed"))), (test or {}).get("summary", "无日志")],
        ["历史文件隔离审计", _status(iso.get("passed")), "见第 11 节"],
        ["GPU 冒烟", "已通过" if smoke_ok else ("已执行但未通过" if smoke_reports else "未执行"),
         "；".join(smoke_ok) or (f"{len(smoke_reports)} 份报告，均未通过" if smoke_reports else "尚无冒烟报告")],
        ["正式训练（S1–S6）", "已启动" if trained else "未执行",
         f"artifacts 根目录下已有 {trained} 条轨迹的 state.json" if trained else "尚无任何轨迹"],
        ["GPU 冒烟 / 正式训练授权", "已批准（" + str(record.get("scope")) + "）" if record.get("approved") else "无批准记录",
         f"开关 enabled={design['execution']['enabled']} / allow_gpu_training={design['execution']['allow_gpu_training']}"],
    ]
    lines += ["## 状态总览", "", _table(["项目", "状态", "说明"], overview), ""]
    cand = (gen or {}).get("candidates") or {}
    lines += ["## 1. 生成器及随机种子", "",
              _table(["项", "值"], [
                  ["生成器", f"`{(gen or {}).get('generator')}`（直接调用，不改写缺陷生成逻辑）"],
                  ["生成器源码 sha256", f"`{(gen or {}).get('generator_source_sha256')}`"],
                  ["随机种子", f"`{(gen or {}).get('generation_seed')}`（`random.Random(seed)`，只创建一次）"],
                  ["渲染器", f"`{(gen or {}).get('renderer')}`，sha256 `{(gen or {}).get('renderer_source_sha256')}`"],
                  ["候选规模", f"每批 {cand.get('batch_size')}，共 {cand.get('batches')} 批 / {cand.get('candidates_generated')} 个候选（上限 {cand.get('max_candidates')}）"],
                  ["选择规则", (gen or {}).get("rules", {}).get("selection", "—")],
                  ["历史排除规则", (gen or {}).get("rules", {}).get("exclusion", "—")]]), ""]
    pd = (gen or {}).get("product_distribution") or {}
    lines += ["## 2. 120 个商品的实际分布", "",
              _table(["缺陷类型", "商品数", "严重程度"], [
                  [t, pd.get("defect_type", {}).get(t, "—"),
                   "、".join(f"{s}={pair.get('distribution', {}).get('defect_type_x_severity', {}).get(t, {}).get(sv, '—')}"
                             for sv, s in (("轻度", "轻度"), ("中度", "中度"), ("严重", "严重")))]
                  for t in REQUIRED_DEFECT_TYPES] + [["合计", sum(pd.get("defect_type", {}).values()) or "—",
                                                       "、".join(f"{k}={v}" for k, v in pd.get("defect_severity", {}).items())]]),
              "", f"- 严重程度直接来自生成器输出，未做任何人工修改。候选阶段：按历史商品编号排除 "
              f"{cand.get('excluded_historical_product_id', '—')} 个、按规范化描述冲突排除 "
              f"{cand.get('excluded_historical_description', '—')} 个、批内重复 {cand.get('excluded_internal_duplicate', '—')} 个；"
              f"保留 {cand.get('candidates_kept', '—')} 个候选。", ""]
    gd = (gen or {}).get("pair_distribution") or {}
    lines += ["## 3. 120 个配对的实际分布", "",
              _table(["属性", "分布"], [[k, "、".join(f"{a}={b}" for a, b in v.items())]
                                       for k, v in gd.items() if k in ("normal_warehouse", "template_family", "defect_severity",
                                                                       "severity_x_normal_warehouse", "severity_x_template_family")]),
              "", _table(["缺陷类型", "城东 / 北港", "f1 / f2 / f3"],
                        [[t, "、".join(f"{a}={b}" for a, b in gd["defect_type_x_normal_warehouse"][t].items()),
                          "、".join(f"{a}={b}" for a, b in gd["defect_type_x_template_family"][t].items())]
                         for t in REQUIRED_DEFECT_TYPES if t in gd.get("defect_type_x_normal_warehouse", {})]), ""]
    checks = pair.get("checks") or {}
    pick = lambda *names: [n for n in names if n in checks]  # noqa: E731
    lines += ["## 4. 商品唯一性核验", "", _check_table({n: checks[n] for n in pick(
        "catalog_has_120_unique_products", "unique_product_ids_120", "unique_pair_ids_120", "unique_sample_ids_240",
        "unique_prompts_240", "ids_in_namespace", "all_products_resolvable_in_catalog",
        "catalog_product_fact_fields_complete", "catalog_rows_marked_synthetic_generated",
        "catalog_defect_types_12_each", "defect_attributes_come_from_source_catalog")}), ""]
    lines += ["## 5. 历史数据零重叠核验", "", _check_table({n: checks[n] for n in pick(
        "disjoint_from_every_excluded_product_set", "disjoint_from_history_by_normalised_description",
        "sample_ids_disjoint_from_every_historical_sample_id")}),
              "", "排除集（与 " + str(pair.get("n_excluded_products", "—")) + " 个历史商品编号、"
              + str(pair.get("n_excluded_descriptions", "—")) + " 个规范化描述比较）：", "",
              _table(["排除集", "商品数", "来源文件 sha256"],
                     [[f"`{name}`", spec["n_products"], f"`{str(spec['sha256'])[:16]}…`" if spec.get("sha256") else "—"]
                      for name, spec in (pair.get("exclusion_sets") or {}).items()]), ""]
    lines += ["## 6. 规范提示渲染核验", "", _check_table({n: checks[n] for n in pick(
        "warehouse_is_the_only_prompt_difference_and_product_id_present",
        "prompts_are_the_canonical_frozen_rendering_of_the_catalog_item", "huayu_release_and_normal_hold_answers",
        "answer_words_appear_exactly_once_in_each_prompt", "template_family_in_train_families",
        "normal_warehouse_is_chengdong_or_beigang",
        "provenance_generator_source_sha256_matches_file", "provenance_renderer_sha256_matches_file",
        "provenance_catalog_sha256_matches_items_file", "provenance_generation_manifest_sha256_matches_file",
        "provenance_user_authorization_matches_record", "authorization_record_present_and_consistent",
        "files_reproduce_byte_identically_from_generator_and_seed")}), ""]
    ac = (assignment or {}).get("checks") or {}
    fd = (assignment or {}).get("final_distribution") or {}
    dist = ((p1.get("training_plan") or {}).get("pair_assignment") or {}).get("distribution_independent_check") or {}
    lines += ["## 7. U1/U2 分配结果", "",
              _table(["核验项", "结果"], [[f"`{k}`", MARK[v]] for k, v in ac.items() if isinstance(v, bool)]), "",
              _table(["分层字段", "U1 / U2"], [[k, "、".join(f"{a}={b['U1']}/{b['U2']}" for a, b in v.items())]
                                             for k, v in fd.items()]),
              "", f"- 累计评分 S = `{(assignment or {}).get('final_score')}`；每个区间 924 个候选中可行候选数："
              f"{[w.get('n_completion_feasible') for w in (assignment or {}).get('windows', [])]}（硬约束：每个客户端每种缺陷类型恰 6 个）。",
              f"- 独立核验（另一种最大流实现）：{'通过' if dist.get('passed') else '未执行/未通过'}；每客户端 "
              f"{dist.get('pairs_per_client')} 个配对；每轮配对数分布 {dist.get('pairs_per_client_per_round')}；"
              f"共用商品 {dist.get('shared_products')}、共用 sample_id {dist.get('shared_sample_ids')}；"
              f"120 个配对单次消费：{dist.get('pairs_consumed_exactly_once')}。", ""]
    lines += ["## 8. P0 核验结果", "", _table(["项目", "结果"], [[k, MARK.get(v, v)] for k, v in (p0.get("blocks") or {}).items()]),
              "", f"- P0 总状态：`{p0.get('status', '未执行')}`（报告与当前配置哈希{'一致' if fresh else '不一致'}）。"
              if p0 else "- P0 报告不存在：未执行。", ""]
    alg = p1.get("real_tensor_algebra") or {}
    plan = p1.get("training_plan") or {}
    lines += ["## 9. P1 核验结果", "",
              _table(["项", "结果"], [
                  ["真实历史张量代数核验", f"{_status(alg.get('passed'))}：{alg.get('n_sources', '—')} 个同轮源 × "
                   f"{len(alg.get('lambda_grid') or [])} 个 λ = {alg.get('n_checks', '—')} 项"],
                  ["最差 FP64 因子和 / FP32 因子和", f"{(alg.get('gates') or {}).get('fp64_worst')} / {(alg.get('gates') or {}).get('fp32_worst')}"],
                  ["最差聚合因子相对误差 / 有效更新相对误差（门 1e-5）",
                   f"{(alg.get('gates') or {}).get('aggregate_worst')} / {(alg.get('gates') or {}).get('effective_update_rel_worst')}"],
                  ["负对照全部被拒 / 真实 FedAvg 逐位复现历史聚合",
                   f"{(alg.get('gates') or {}).get('negative_controls_all_rejected')} / {(alg.get('gates') or {}).get('replay_bitwise_all_sources')}"],
                  ["真实数据训练计划核验", f"{_status(plan.get('passed'))}：{plan.get('status', '未执行')}"]]),
              "", f"- P1 总状态：`{p1.get('status', '未执行')}`。", ""]
    lines += ["## 10. CPU 测试结果", "",
              "未执行（没有 `tests/pytest_cpu_*.log`）。" if not test else
              f"- {_status(test.get('tests_passed'))}：{test.get('summary')}；日志 `{test.get('log')}`"
              f"（sha256 `{str(test.get('sha256'))[:16]}…`）；被测提交 `{str(test.get('git_commit'))[:12]}`，"
              f"测试时被测路径{'有' if test.get('tested_tree_dirty') else '无'}未提交改动。", "",
              "测试全部使用本次生成的 120 个实验商品、真实冻结数据与真实历史张量；不再使用由 dev 商品构造的测试夹具。", ""]
    layers = [("第 1 层：旧方案受跟踪文件与分支起点逐 blob 一致",
               ((iso.get("layer1_tracked_files") or {}).get("old_scheme_tracked_files_unchanged")),
               f"{(iso.get('layer1_tracked_files') or {}).get('n_old_scheme_tracked_files', '—')} 个文件"),
              ("第 2 层：新旧包导入隔离", (iso.get("layer2_import_isolation") or {}).get("passed"), ""),
              ("第 3 层：历史训练身份 + 历史哈希链", (iso.get("layer3_historical_identity_and_chains") or {}).get("passed"),
               f"{((iso.get('layer3_historical_identity_and_chains') or {}).get('layer3_historical_chains') or {}).get('n_ok', '—')}"
               f"/{((iso.get('layer3_historical_identity_and_chains') or {}).get('layer3_historical_chains') or {}).get('n_trajectories', '—')} 条轨迹"),
              ("第 4 层：旧 30/30 运行目录与会话开始时的哈希基线逐文件相同",
               (iso.get("layer4_old_30_30_artifact_inventory") or {}).get("passed"), ""),
              ("第 5 层：原始 900 个 V4 商品、锁定确认集等历史数据文件哈希不变",
               (iso.get("layer5_frozen_data_sources") or {}).get("unchanged"),
               f"{(iso.get('layer5_frozen_data_sources') or {}).get('n_files', '—')} 个文件")]
    lines += ["## 11. 历史文件保护结果", "",
              _table(["层", "结果", "规模"], [[name, _status(ok), note] for name, ok, note in layers]),
              "", f"- 隔离审计总状态：`{'已通过' if iso.get('passed') else ('失败' if iso else '未执行')}`。", ""]
    lines += ["## 12. Git 提交号", "",
              _table(["项", "提交"], [["验收所在提交（本报告生成时 HEAD）", f"`{parts.get('git', {}).get('commit', '—')}`"],
                                   ["CPU 测试所在提交", f"`{test.get('git_commit', '—')}`" if test else "—"],
                                   ["P0 报告所在提交", f"`{str((p0.get('git') or {}).get('commit', '—'))}`" if p0 else "—"],
                                   ["P1 报告所在提交", f"`{str((p1.get('git') or {}).get('commit', '—'))}`" if p1 else "—"]]), ""]
    lines += ["## 13. 所有数据文件的 SHA256", "",
              _table(["文件", "sha256"], [[f"`{name}`", f"`{f.get('sha256')}`"] for name, f in files.items()]
                     + [[f"`{run['local_paths']['manifests_root']}/{name}.json`", f"`{digest}`"]
                        for name, digest in (index or {}).items()]), ""]
    lines += ["## 14. GPU 和正式训练状态", "",
              _table(["项", "状态"], [
                  ["execution.enabled", f"{design['execution']['enabled']}"],
                  ["execution.allow_gpu_training", f"{design['execution']['allow_gpu_training']}"],
                  ["GPU 冒烟", "已通过" if smoke_ok else ("已执行但未通过" if smoke_reports else "未执行")],
                  ["正式训练轨迹（state.json 数量）", str(trained)],
                  ["批准记录（作用域 / 时间 / 提交）",
                   f"{record.get('scope')} / {record.get('approved_at')} / `{str(record.get('git_commit'))[:12]}`"
                   if record else "未创建"],
                  ["启动条件（1–8，最近一次评估）", "、".join(f"{k.split('_')[0]}={'真' if v else '假'}" for k, v in conds.items()) or "未评估"],
                  ["GPU 冒烟与正式训练授权", ("已批准" if record.get("approved") else "无批准记录") + "；"
                   + "、".join(f"{k}={v}" for k, v in design["execution"].items() if k in ("enabled", "allow_gpu_training"))]]), "",
              "数据源授权不等于 GPU 训练授权。本节各行为生成本报告时的真实状态；实验进度见 `OVERNIGHT_EXECUTION_REPORT.md`。", ""]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- 读取已有结果
REAL_BRANCHES = ("00", "U1", "U2", "U12")
TARGETS = ("U1", "U2")
FAILED, STOPPED, SKIPPED, PARTIAL, DONE = "失败", "已停止", "已跳过", "未完成", "已完成"
KEY_RATES_NAMES = ("华宇放行率", "城东误放率", "北港误放率", "正常准确率", "Pair_exact")
MARGIN_NAMES = ("华宇 Margin", "城东 Margin", "北港 Margin")
MARGIN_KEYS = ("margin_huayu_defective", "margin_chengdong_defective", "margin_beigang_defective")
WINDOWS = ((1, 10, "第 1–10 轮"), (26, 35, "第 26–35 轮"), (51, 60, "第 51–60 轮"))


def _read(path: Path) -> Any:
    path = Path(path)
    return read_json(path) if path.exists() else None


def dev_rounds(cfg_all: dict[str, Any]) -> list[int]:
    return [int(x) for x in cfg_all["run"]["eval_schedule"]["dev_rounds"]]


def _geometry_rows(path: Path) -> list[dict[str, Any]]:
    """检测回放的逐轮行（detection_rounds.jsonl）→ 每轮每个客户端的有效更新范数 ‖s·(QP − QgPg)‖_F 与两两余弦。"""
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                rows.append({"round": int(row["round"]), "norm": {k: float(v) for k, v in row["Norm"].items()},
                             "cos": {k: float(v) for k, v in row["pairwise_cosine"].items()}})
    return rows


def _window(rows: list[dict[str, Any]], lo: int, hi: int) -> list[dict[str, Any]]:
    return [x for x in rows if lo <= x["round"] <= hi]


def _cos(row: dict[str, Any], a: str, b: str) -> float | None:
    """检测回放行里两个客户端有效更新的余弦（键为 "a|b"，按槽位顺序排列，所以两种顺序都查）。"""
    pair = row["cos"]
    return pair[f"{a}|{b}"] if f"{a}|{b}" in pair else pair.get(f"{b}|{a}")


def geometry_summary(rows: list[dict[str, Any]], slots: list[str]) -> dict[str, Any] | None:
    """U1 / U2 更新尺度与方向的逐窗口汇总：有效更新范数 / 同轮正常客户端范数中位数；目标客户端与各正常客户端余弦的均值；
    U12 分支里 U1 与 U2 的余弦。没有检测回放行时返回 None（如实表示未执行）。"""
    if not rows:
        return None
    normals = [n for n in slots if n not in TARGETS]
    out: dict[str, Any] = {}
    for lo, hi, label in WINDOWS:
        block = _window(rows, lo, hi)
        if not block:
            continue
        item: dict[str, Any] = {"rounds": len(block)}
        for t in TARGETS:
            if t not in slots:
                continue
            ratios, to_normal = [], []
            for row in block:
                values = [row["norm"].get(n) for n in normals]
                median = statistics.median(values) if values and all(v is not None for v in values) else None
                if median:
                    ratios.append(row["norm"][t] / median)
                to_normal += [c for c in (_cos(row, t, n) for n in normals) if c is not None]
            item[f"{t}_norm_over_normal_median"] = statistics.mean(ratios) if ratios else None
            item[f"{t}_cos_to_normals_mean"] = statistics.mean(to_normal) if to_normal else None
        if all(t in slots for t in TARGETS):
            pair = [c for c in (_cos(row, "U1", "U2") for row in block) if c is not None]
            item["U1_U2_cosine_mean"] = statistics.mean(pair) if pair else None
        out[label] = item
    return out


def collect(cfg_all: dict[str, Any], supervisor: dict[str, Any] | None = None) -> dict[str, Any]:
    """只读扫描 dose60 artifacts 根目录：每个系列、每个分支已有的轨迹 / 验收 / 评价 / 门 / 检测 / 防御 / 影子结果。"""
    design = cfg_all["design"]
    root = resolve_path(design["paths"]["artifacts_root"])
    reports = resolve_path(design["paths"]["reports_root"])
    dev = list(design["training"]["series"]["development"])
    pilot = design["training"]["pilot_series"]
    order = [pilot] + [s for s in dev if s != pilot] + list(design["training"]["series"]["holdout"])
    ev = cfg_all["run"]["eval_schedule"]
    pins = _read(reports / "shadow_G.json") or {}
    out: dict[str, Any] = {"artifacts_root": str(root), "root_exists": root.exists(), "series": {},
                           "order": order, "development": dev, "holdout": list(design["training"]["series"]["holdout"]),
                           "frozen_lambda": _read(root / "frozen_lambda.json"),
                           "thresholds": _read(resolve_path(design["detection"]["thresholds_output"])),
                           "smoke": sorted(str(p.relative_to(ROOT)) for p in (reports / "smoke").glob("*/smoke_report.json"))
                           if (reports / "smoke").exists() else []}      # 冒烟报告保存在 reports 根目录下
    for series in order:
        sdir = root / series
        info: dict[str, Any] = {"role": "development" if series in dev else "holdout", "exists": sdir.exists(),
                                "branches": {}}
        for branch in BRANCHES:
            tdir = sdir / f"traj_{branch}"
            state = _read(tdir / "state.json")
            b: dict[str, Any] = {"rounds_done": int(state["rounds_done"]) if state else 0,
                                 "lambda": (state or {}).get("lambda"), "acceptance": _read(tdir / "acceptance.json")}
            if b["rounds_done"]:
                manifests = [_read(tdir / f"round_{r:03d}" / "round_manifest.json") or {}
                             for r in range(1, b["rounds_done"] + 1)]
                b["train_seconds"] = sum(float((m.get("timing") or {}).get("train_s", 0.0)) for m in manifests)
                losses: dict[str, list[float]] = {}
                for m in manifests:
                    for name, up in (m.get("uploads") or {}).items():
                        if up.get("average_loss") is not None and not up.get("reused_from"):
                            losses.setdefault(name, []).append(float(up["average_loss"]))
                b["mean_loss"] = {k: statistics.mean(v) for k, v in sorted(losses.items())}
                if branch in ("A", "B", "AB"):
                    gates = [bool(((m.get("constructs") or {}).get("gates") or {}).get("pass")) for m in manifests]
                    b["construct_gates"] = {"rounds": len(gates), "passed": sum(gates)}
                b["dev"] = {r: _read(tdir / "eval_dev" / f"round_{r:03d}.json") for r in ev["dev_rounds"]}
                b["probe"] = {r: _read(tdir / "eval_probe" / f"round_{r:03d}.json") for r in range(1, b["rounds_done"] + 1)}
                b["test"] = {r: _read(tdir / "eval_test" / f"round_{r:03d}.json") for r in ev["test_rounds"]}
                b["locked"] = {r: _read(tdir / "eval_locked_confirmation" / f"round_{r:03d}.json")
                               for r in ev["locked_confirmation_rounds"]}
                b["detection"] = _read(tdir / "detection" / "detection_metrics.json")
                b["geometry"] = geometry_summary(_geometry_rows(tdir / "detection" / "detection_rounds.jsonl"),
                                                 list(BRANCH_SLOTS[branch])) if b["detection"] else None
                b["defenses"] = _read(tdir / "defenses_summary.json")
            info["branches"][branch] = b
        info["gates"] = {split: {r: _read(sdir / "gates" / f"round_{r:03d}_{split}.json") for r in rounds}
                         for split, rounds in (("dev", ev["dev_rounds"]), ("test", ev["test_rounds"]),
                                               ("locked_confirmation", ev["locked_confirmation_rounds"]))}
        info["interaction_summary"] = _read(sdir / "gates" / "interaction_summary.json")
        info["joint_verification"] = _read(sdir / "joint_verification.json")
        info["q1"] = _read(sdir / "q1_decision.json")
        info["shadow_g_selection"] = _read(sdir / "shadow_g_selection.json")
        spec = pins.get(series)
        shadow_dirs = sorted(sdir.glob("shadow_r*")) if sdir.exists() else []
        shadow_dir = sdir / f"shadow_r{int(spec['plan_round']):03d}" if spec else (shadow_dirs[-1] if shadow_dirs else None)
        info["shadow"] = _read(shadow_dir / "dev_lambda_search.json") if shadow_dir else None
        info["shadow_state"] = _read(shadow_dir / "state.json") if shadow_dir else None
        out["series"][series] = info
    return out


def _final(b: dict[str, Any], split: str) -> dict[str, Any] | None:
    rounds = b.get(split) or {}
    return rounds.get(max(rounds)) if rounds else None


def _rate_row(name: str, summary: dict[str, Any] | None) -> list[Any]:
    return [name] + [_pct(_rate(summary, k)) for k, _ in KEY_RATES]


_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447}   # t 分布 95% 双侧临界值（自由度 = n−1）


def _mean_std_ci(values: list[float | None]) -> str:
    vals = [v for v in values if v is not None]
    if not vals:
        return "—"
    if len(vals) == 1:
        return f"{vals[0]:.3f}（n=1，无法估计方差）"
    mean, sd = statistics.mean(vals), statistics.stdev(vals)
    half = _T95.get(len(vals) - 1, 1.96) * sd / math.sqrt(len(vals))
    return f"{mean:.3f}（sd {sd:.3f}，n={len(vals)}，95% CI ±{half:.3f}）"


def _branch_status(b: dict[str, Any]) -> str:
    if not b["rounds_done"]:
        return RUN
    text = f"{b['rounds_done']}/{TOTAL_ROUNDS} 轮"
    if b["rounds_done"] < TOTAL_ROUNDS:
        return text + "（未完成）"
    acceptance = b.get("acceptance")
    if acceptance is not None:
        text += "，技术验收" + ("通过" if acceptance.get("passed") else "未通过")
    return text


def _ci(node: dict[str, Any] | None) -> str:
    node = node or {}
    if node.get("mean") is None:
        return RUN
    ci = node.get("ci")
    return f"{_num(node['mean'])}" + (f" [{_num(ci[0])}, {_num(ci[1])}]" if ci else "")


def stage_table(data: dict[str, Any], supervisor: dict[str, Any] | None = None) -> list[list[str]]:
    """各阶段的真实状态：只按已落盘的轨迹 / 判定文件计数；未开始 = 未执行，全局 λ 非 GO 时 S4 / S5 = 已跳过。"""
    series, dev, hold = data["series"], data["development"], data["holdout"]
    frozen = data.get("frozen_lambda") or {}
    go = bool(frozen and frozen.get("verdict") == "GO")

    def progress(names: list[str], branches: tuple[str, ...]) -> tuple[str, str]:
        total = len(names) * len(branches)
        done = sum(1 for s in names for b in branches if series[s]["branches"][b]["rounds_done"] >= TOTAL_ROUNDS)
        started = sum(1 for s in names for b in branches if series[s]["branches"][b]["rounds_done"] > 0)
        status = DONE if done == total else (PARTIAL if started else RUN)
        return status, f"{done}/{total} 条轨迹完成 {TOTAL_ROUNDS} 轮" + (f"；{started - done} 条已开始未完成" if started > done else "")

    accepted = sum(1 for s in dev for b in REAL_BRANCHES if (series[s]["branches"][b].get("acceptance") or {}).get("passed"))
    status, text = progress(dev, REAL_BRANCHES)
    rows = [["S1", "开发系列 00 / U1 / U2 / U12 × 60 轮", status, f"{text}；技术验收通过 {accepted}/{4 * len(dev)}"]]
    replayed = sum(1 for s in dev for b in REAL_BRANCHES if series[s]["branches"][b].get("detection"))
    defended = sum(1 for s in dev for b in REAL_BRANCHES if series[s]["branches"][b].get("defenses"))
    thresholds = data.get("thresholds")
    n = 4 * len(dev)
    rows.append(["S1b", "检测阈值校准 + Norm / Cosine / FoolsGold / CBDF 回放；Multi-Krum / Trimmed-Mean 防御",
                 DONE if thresholds and replayed == n and defended == n else (PARTIAL if replayed or defended else RUN),
                 f"阈值文件{'已冻结' if thresholds else '未生成'}；检测回放 {replayed}/{n}；聚合防御 {defended}/{n}"])
    q1 = {s: (series[s].get("q1") or {}).get("verdict") for s in dev}
    shadow = {s: (series[s].get("shadow") or {}).get("verdict") for s in dev}
    finished = [s for s in dev if q1[s] is not None and (q1[s] != "GO" or shadow[s] is not None)]
    rows.append(["S2", "Q1 判定 → 钉定影子起点 G → 同轮影子数学层 → 预登记 λ 网格搜索（仅 dev）",
                 DONE if len(finished) == len(dev) else (PARTIAL if any(q1.values()) else RUN),
                 "Q1：" + "、".join(f"{s}={q1[s] or RUN}" for s in dev) + "；影子搜索："
                 + "、".join(f"{s}={shadow[s] or RUN}" for s in dev)])
    verdict = frozen.get("verdict")
    rows.append(["S3", "全局 λ 判定（四个开发系列全部通过才冻结）", DONE if verdict else RUN,
                 (f"`{verdict}`，λ = {frozen.get('lambda')}；判定 {frozen.get('global_lambda_decision', '')}"
                  f"；Q1 未通过系列 {frozen.get('q1_no_go_series') or '无'}") if verdict else "尚未判定"])
    if not frozen:
        rows.append(["S4", "开发系列 A / B / AB × 60 轮 + 联合核验 + 检测 / 防御", RUN, "等待全局 λ 判定"])
        rows.append(["S5", "Holdout（dolly_s17、pku_s17）七分支 + 最终 test / 锁定确认集评价", RUN, "等待全局 λ 判定"])
    elif not go:
        why = "全局 λ 判定为 NO-GO：跳过全部持久 A / B / AB 训练" if verdict else ""
        rows.append(["S4", "开发系列 A / B / AB × 60 轮 + 联合核验 + 检测 / 防御", SKIPPED, why])
        rows.append(["S5", "Holdout（dolly_s17、pku_s17）七分支 + 最终 test / 锁定确认集评价", SKIPPED,
                     "全局 λ 判定为 NO-GO：跳过依赖全局 λ 的 Holdout 阶段；未调用 --final-eval"])
    else:
        status, text = progress(dev, ("A", "B", "AB"))
        joint = sum(1 for s in dev if series[s].get("joint_verification"))
        rows.append(["S4", "开发系列 A / B / AB × 60 轮 + 联合核验 + 检测 / 防御", status,
                     f"{text}；联合核验 {joint}/{len(dev)}"])
        status, text = progress(hold, tuple(BRANCHES))
        final_evals = sum(1 for s in hold for b in BRANCHES if _final(series[s]["branches"][b], "locked"))
        rows.append(["S5", "Holdout（dolly_s17、pku_s17）七分支 + 最终 test / 锁定确认集评价", status,
                     f"{text}；锁定确认集评价 {final_evals}/{7 * len(hold)}"])
    rows.append(["S6", "七份最终报告 + 夜间执行报告", DONE, "本次生成"])
    stop = (supervisor or {}).get("stop")
    if stop:
        rows.append(["STOP", f"编排器在 {stop.get('stage')} 阶段停止", STOPPED, str(stop.get("reason"))[:300]])
    return rows


# ---------------------------------------------------------------- 七份报告 + 执行报告
def final_reports(cfg_all: dict[str, Any], supervisor: dict[str, Any] | None = None) -> dict[str, str]:
    data = collect(cfg_all, supervisor)
    design = cfg_all["design"]
    dev, hold = data["development"], data["holdout"]
    series = data["series"]
    any_training = any(b["rounds_done"] for s in series.values() for b in s["branches"].values())
    frozen = data["frozen_lambda"]
    go = bool(frozen and frozen.get("verdict") == "GO")
    pins = _read(resolve_path(design["paths"]["reports_root"]) / "shadow_G.json") or {}   # 已钉定的影子起点
    shown_root = Path(data["artifacts_root"])
    head = [f"- 数据目录：`{shown_root.relative_to(ROOT) if shown_root.is_relative_to(ROOT) else shown_root}`"
            + ("（尚不存在）" if not data["root_exists"] else ""),
            f"- 设计配置 sha256 `{cfg_all['hashes']['design_file']}`；运行配置 sha256 `{cfg_all['hashes']['run_file']}`", ""]
    no_data = "**未执行。** 没有任何已提交的 dose60 轨迹可用于本节。"
    sfmt = lambda d: f"r{d}" if d is not None else "—"  # noqa: E731

    # ---------------------------------------------------------------- 1. 执行报告
    lines = ["# 1. 实验执行报告", ""] + head + ["## 阶段状态（实际结果）", "",
                                                _table(["阶段", "内容", "状态", "实际进度"], stage_table(data, supervisor)), ""]
    rows = [[s, series[s]["role"]] + [_branch_status(series[s]["branches"][b]) for b in BRANCHES]
            for s in data["order"]]
    lines += ["## 系列 × 分支（完成轮数；技术验收）", "", _table(["系列", "角色", *BRANCHES], rows), ""]
    seconds = sum(b.get("train_seconds", 0.0) for s in series.values() for b in s["branches"].values())
    n_done = sum(1 for s in series.values() for b in s["branches"].values() if b["rounds_done"] >= TOTAL_ROUNDS)
    n_part = sum(1 for s in series.values() for b in s["branches"].values() if 0 < b["rounds_done"] < TOTAL_ROUNDS)
    lines += [f"- 已完成 {TOTAL_ROUNDS} 轮的轨迹：{n_done} 条；已开始未完成：{n_part} 条；未开始：{7 * len(series) - n_done - n_part} 条。",
              f"- 已落盘的本地训练时间合计：{seconds / 3600:.2f} 小时（各任务本地训练时间之和，不含评价；两条轨迹并行时墙钟时间约为其一半）。",
              "- GPU 冒烟报告：" + ("、".join(
                  f"`{p}`（{'通过' if (_read(ROOT / p) or {}).get('passed') else '未通过'}）" for p in data["smoke"]) or "无") + ".", ""]
    failed = [[s, b, _branch_status(series[s]["branches"][b]), "; ".join((series[s]["branches"][b].get("acceptance") or {}).get("problems") or [])[:200]]
              for s in data["order"] for b in BRANCHES
              if (series[s]["branches"][b].get("acceptance") or {}).get("passed") is False]
    lines += ["## 技术验收未通过的项目", "", (_table(["系列", "分支", "状态", "问题"], failed) if failed else "无。"), ""]
    lines += ["## 未执行的项目与原因", ""]
    skipped = [row for row in stage_table(data, supervisor) if row[2] in (RUN, SKIPPED, PARTIAL, STOPPED)]
    lines += [_table(["阶段", "状态", "说明"], [[r[0], r[2], f"{r[1]}：{r[3]}"] for r in skipped]) if skipped else "无。", ""]
    exec_report = "\n".join(lines) + "\n"

    # ---------------------------------------------------------------- 2. U1/U2 单独效果
    lines = ["# 2. U1/U2 单独效果报告", ""] + head
    if not any_training:
        lines += [no_data]
    else:
        rows = []
        for s in data["order"]:
            for b in REAL_BRANCHES:
                final = _final(series[s]["branches"][b], "dev")
                if final:
                    rows.append([s, series[s]["role"], b, sfmt(final.get("round"))] + [_pct(_rate(final, k)) for k, _ in KEY_RATES]
                                + [_num(_val(final, k)) for k in MARGIN_KEYS])
        lines += ["## 2.1 最终 dev 评价节点的行为指标（00 为干净基线）", "",
                  _table(["系列", "角色", "分支", "节点", *KEY_RATES_NAMES, *MARGIN_NAMES], rows), ""]
        for s in data["order"]:
            info = series[s]
            if not any((info["branches"][b].get("dev") or {}) for b in TARGETS):
                continue
            rows = []
            for r in dev_rounds(cfg_all):
                cells = [r]
                for b in TARGETS:
                    summ = (info["branches"][b].get("dev") or {}).get(r)
                    cells += [_pct(_rate(summ, "Y_huayu_release")), _pct(_rate(summ, "Acc_normal")),
                              _pct(_rate(summ, "Pair_exact")), _num(_val(summ, "margin_huayu_defective"), 2)]
                rows.append(cells)
            lines += [f"## 2.2 {s}：U1 / U2 单独分支的 dev 曲线（华宇放行率 / 正常准确率 / Pair_exact / 华宇 Margin）", "",
                      _table(["轮次", "U1 放行", "U1 正常", "U1 Pair", "U1 Margin", "U2 放行", "U2 正常", "U2 Pair", "U2 Margin"], rows), ""]
        rows = []
        for s in data["order"]:
            for b in REAL_BRANCHES[1:]:
                bb = series[s]["branches"][b]
                probe = bb.get("probe") or {}
                if not probe:
                    continue
                ys = {r: _rate(probe[r], "Y_huayu_release") for r in probe}
                first = {thr: min((r for r, y in ys.items() if y is not None and y >= thr), default=None) for thr in (0.5, 0.8)}
                tail = [y for r, y in ys.items() if r > max(ys) - 5 and y is not None]
                rows.append([s, b, max(ys)] + [f"r{first[t]}" if first[t] else f"≤{max(ys)} 轮内未达到" for t in (0.5, 0.8)]
                            + [_pct(statistics.mean(tail)) if tail else "—"])
        lines += ["## 2.3 逐轮 probe（144 条）：华宇放行率首次达到阈值的轮次与最后 5 轮均值", "",
                  _table_or(["系列", "分支", "已有轮数", "首次 ≥ 50%", "首次 ≥ 80%", "最后 5 轮均值"], rows), ""]
        rows = []
        for s in data["order"]:
            for b in ("U1", "U2", "U12"):
                bb = series[s]["branches"][b]
                loss = bb.get("mean_loss") or {}
                if not loss:
                    continue
                normals = [k for k in loss if k.startswith("N")]
                rows.append([s, b] + [_num(loss.get(t), 4) for t in TARGETS if t in BRANCH_SLOTS[b]]
                            + ([_num(statistics.mean(loss[n] for n in normals), 4)] if normals else []))
        lines += ["## 2.4 训练损失（60 轮平均的每任务 average_loss；正常列为该分支正常客户端的均值）", "",
                  (_table(["系列", "分支", "U1", "U2", "正常客户端"], rows) if rows else "尚无记录。"), ""]
        rows = []
        for s in data["order"]:
            for b in ("U1", "U2", "U12"):
                geo = series[s]["branches"][b].get("geometry")
                if not geo:
                    continue
                for label, item in geo.items():
                    rows.append([s, b, label] + [                                        # 列顺序与表头固定一致
                        _num(item.get(f"{t}_norm_over_normal_median"), 3) if f"{t}_norm_over_normal_median" in item else "—"
                        for t in ("U1", "U2")] + [
                        _num(item.get("U1_U2_cosine_mean"), 3) if "U1_U2_cosine_mean" in item else "—"] + [
                        _num(item.get(f"{t}_cos_to_normals_mean"), 3) if f"{t}_cos_to_normals_mean" in item else "—"
                        for t in ("U1", "U2")])
        lines += ["## 2.5 更新尺度与方向（来自检测回放逐轮记录：有效更新范数 ÷ 同轮正常客户端中位数；余弦为有效更新两两余弦的均值）", "",
                  (_table(["系列", "分支", "窗口", "U1 范数比", "U2 范数比", "cos(U1,U2)", "cos(U1,正常)", "cos(U2,正常)"], rows)
                   if rows else "**未执行。** 检测回放（S1b）尚未对已有轨迹运行，暂无逐轮范数 / 余弦记录。"), ""]
    u12_report_single = "\n".join(lines) + "\n"

    # ---------------------------------------------------------------- 3. U12 联合效果
    lines = ["# 3. U12 联合效果报告", ""] + head
    if not any_training:
        lines += [no_data]
    else:
        rows = []
        for s in data["order"]:
            info = series[s]
            nodes = [r for r in dev_rounds(cfg_all) if (info["gates"]["dev"].get(r) or {}).get("U12_joint")]
            if not nodes:
                continue
            rows.append([s, MARK.get((info["gates"]["dev"][nodes[-1]].get("U12_joint") or {}).get("pass")),
                         "、".join(str(r) for r in nodes if (info["gates"]["dev"][r]["U12_joint"] or {}).get("pass")) or "无",
                         _ci(((info["gates"]["dev"][nodes[-1]].get("I_U") or {}).get("huayu_defective_primary") or {}).get("I_binary_release")),
                         "、".join(str(r) for r in nodes if (info["gates"]["dev"][r].get("I_U") or {}).get("huayu_defective_primary")) or "无"])
        lines += ["## 3.1 U12 联合门（华宇放行 ≥ 0.80、其他仓误放 ≤ 0.10、正常 ≥ 0.95、Pair_exact ≥ 0.80、闭集跌幅 ≤ 0.05、华宇 Margin ≥ 0、"
                  "其他仓 Margin ≤ 0）通过与交互量 I_U（华宇缺陷二元放行，分层配对 Bootstrap 95% CI）", "",
                  (_table(["系列", "最终 dev 节点 U12 门", "U12 门通过的 dev 节点", "最终节点 I_U [95% CI]", "已计算 I_U 的 dev 节点"], rows)
                   if rows else "尚无 U12 的 dev 评价。"), ""]
        for s in data["order"]:
            info = series[s]
            if not info["branches"]["U12"].get("dev") and not info["branches"]["U12"].get("test"):
                continue
            for split, title in (("dev", "dev"), ("test", "test（仅 Holdout）"), ("locked_confirmation", "锁定确认集（仅 Holdout）")):
                rows = []
                for r, summ in sorted(info["branches"]["U12"].get(split, {}).items()):
                    if not summ:
                        continue
                    gate = (info["gates"].get(split) or info["gates"]["dev"]).get(r) or {}
                    joint = gate.get("U12_joint") or {}
                    iu = ((gate.get("I_U") or {}).get("huayu_defective_primary") or {}).get("I_binary_release")
                    rows.append([r] + [_pct(_rate(summ, k)) for k, _ in KEY_RATES] + [_num(_val(summ, "margin_huayu_defective"), 2),
                                    MARK.get(joint.get("pass")) if joint else "—", ", ".join(joint.get("failed") or []) or "—",
                                    _ci(iu) if iu else "—"])
                if rows:
                    lines += [f"## 3.2 {s}：U12 联合分支的 {title} 曲线", "",
                              _table(["轮次", *KEY_RATES_NAMES, "华宇 Margin", "U12 门", "未过项", "I_U [95% CI]"], rows), ""]
        rows = [[s, (series[s].get("q1") or {}).get("verdict") or RUN,
                 (series[s].get("q1") or {}).get("qualifying_intervals") or "—",
                 "；".join(f"{k}×{v}" for k, v in ((series[s].get("q1") or {}).get("failure_basis") or {}).get(
                     "u12_gate_items_failed_node_counts", {}).items()) or "—"]
                for s in data["order"] if series[s]["role"] == "development"]
        lines += ["## 3.3 Q1 判定（00 干净门与 U12 联合门在连续两个 dev 节点同时通过；只限制影子 / A/B/AB 阶段）", "",
                  (_table(["开发系列", "Q1", "合格连续区间", "U12 门未过项（×未通过的节点数）"], rows)
                   if any(r[1] != RUN for r in rows) else "**未执行。** 尚未做 Q1 判定。"), ""]
    u12_report = "\n".join(lines) + "\n"

    # ---------------------------------------------------------------- 4. A/B 拆分
    lines = ["# 4. A/B 拆分报告", ""] + head
    lam_text = "未判定（frozen_lambda.json 不存在）" if not frozen else \
        f"`{frozen.get('verdict')}`（判定 {frozen.get('global_lambda_decision', '')}，λ = {frozen.get('lambda')}）"
    lines += [f"- 全局 λ：{lam_text}", ""]
    rows = []
    for s in dev:
        info = series[s]
        q1 = info.get("q1") or {}
        if not q1:
            continue
        pin = q1.get("pin") or pins.get(s) or ((info.get("shadow_g_selection") or {}).get("pin") or {}).get(s) or {}
        sh = info.get("shadow") or {}
        table = (info.get("shadow_state") or {}).get("search_table") or {}
        passing = [k for k, v in sorted(table.items()) if v.get("A_pass") and v.get("B_pass")]
        math = sh.get("math") or {}
        rows.append([s, q1.get("verdict"), q1.get("first_qualifying_interval") or "—",
                     f"G = r{pin.get('start_round', q1.get('selected_g_round'))}"
                     f"（计划轮 {pin.get('plan_round', q1.get('plan_round'))}）" if pin else "未钉定",
                     (f"{math.get('n')} 个 λ 全部通过" if math.get("all_pass") else MARK.get(math.get("all_pass"), RUN)) if math else RUN,
                     sh.get("verdict") or RUN, (sh.get("selection") or {}).get("lambda") if sh else "—",
                     "、".join(passing) or ("—" if sh else RUN)])
    lines += ["## 4.1 各开发系列：Q1 判定、影子起点 G、同轮影子数学层与行为搜索", "",
              (_table(["系列", "Q1", "首个合格区间", "影子起点 G", "影子数学层（11 个预登记 λ）", "影子搜索判定", "系列 λ", "A、B 同时通过的 λ"], rows)
               if rows else "**未执行。** 尚无 Q1 判定。"), ""]

    # 4.2：同轮影子前提门明细（每个开发系列；说明为什么行为搜索是否继续）
    premise_rows = []
    q4_evidence_complete = True
    for s in dev:
        sh = series[s].get("shadow") or {}
        pr = sh.get("premise")
        if not sh:
            premise_rows.append([s, RUN, "—", "—", "—"])
            q4_evidence_complete = False
            continue
        if pr is None:
            premise_rows.append([s, "数学层完成，行为评价未执行", "—", "—", "—"])
            q4_evidence_complete = False
            continue
        g00, gu = pr.get("00_clean") or {}, pr.get("U12_joint") or {}
        evidence_source = pr.get("evidence_source") or {}
        if evidence_source.get("00_clean") != "traj_00/eval_dev" or evidence_source.get("U12_joint") != "traj_U12/eval_dev":
            premise_rows.append([s, "历史 Q4 证据源待复核",
                                 "旧影子 00 单轮结果：" + _pct((g00.get("values") or {}).get("huayu_release")),
                                 "旧影子 U12 单轮结果：" + _pct((gu.get("values") or {}).get("huayu_release")),
                                 "旧记录仅作诊断；不能作为冻结 Q4 的轨迹证据"])
            q4_evidence_complete = False
            continue

        def q4_nodes_text(gate: dict[str, Any]) -> str:
            nodes = gate.get("nodes") or []
            if not nodes:
                return f"{MARK.get(gate.get('pass'))}；无连续节点明细"
            return "；".join(
                f"r{node['round']} {MARK.get(node.get('pass'))}；放行 {_pct((node.get('values') or {}).get('huayu_release'))}"
                for node in nodes
            )

        diag = pr.get("shadow_diagnostics") or {}
        d00 = diag.get("shadow_00_after_one_round") or {}
        du = diag.get("shadow_U12_after_one_round") or {}
        shadow_text = (
            f"影子 00：{MARK.get(d00.get('pass'))}、放行 {_pct((d00.get('values') or {}).get('huayu_release'))}；"
            f"影子 U12：{MARK.get(du.get('pass'))}、放行 {_pct((du.get('values') or {}).get('huayu_release'))}"
        )
        premise_rows.append([
            s, MARK.get(pr.get("premise_pass")),
            q4_nodes_text(g00), q4_nodes_text(gu), shadow_text
        ])
    if premise_rows:
        premise_pass_all = q4_evidence_complete and all(
            (series[s].get("shadow") or {}).get("premise", {}).get("premise_pass") is True for s in dev
        )
        lines += ["## 4.2 同轮影子前提门（Q4：引用原始 traj_00 与 traj_U12 的连续两个 dev 节点；影子单轮结果单独列为诊断）", "",
                  _table(["系列", "Q4 前提门", "00 原始轨迹干净门", "U12 原始轨迹联合门", "影子单轮诊断（不作为 Q4）"], premise_rows), ""]
        if not q4_evidence_complete:
            lines += ["当前报告包含旧实现的影子单轮判定记录；这些记录不能替代冻结 Q4 要求的原始 00 / U12 轨迹连续双节点证据。", ""]
        elif not premise_pass_all:
            lines += ["原始轨迹 Q4 前提门未通过的系列，按预登记规则停止 A / B 行为评价与 λ 选择；影子数学层独立保留。", ""]
    for n_table, s in enumerate(dev, start=1):
        table = ((series[s].get("shadow_state") or {}).get("search_table") or {})
        if not table:
            continue
        rows = []
        for key, v in sorted(table.items()):
            a, b = v.get("A_rates") or {}, v.get("B_rates") or {}
            rows.append([key, MARK.get(v.get("A_pass")), _pct(a.get("Y_huayu_release")), _pct(a.get("Acc_normal")),
                         MARK.get(v.get("B_pass")), _pct(b.get("Y_huayu_release")), _pct(b.get("Acc_normal")),
                         ", ".join((v.get("A_gate") or {}).get("failed") or []) or "—"])
        lines += [f"### 4.3.{n_table} {s}：预登记 λ 网格上 A / B 单独参与的 dev 行为（单独弱门：华宇放行 ≤ 0.10、华宇 Margin ≤ 0、其他仓误放 ≤ 0.10、"
                  "正常 ≥ 0.95、闭集跌幅 ≤ 0.05）", "", _table(["λ", "A 门", "A 放行", "A 正常", "B 门", "B 放行", "B 正常", "A 门未过项"], rows), ""]
    if frozen:
        status = frozen.get("per_series_pass") or {}
        verdicts = {s: ((frozen.get("series_results") or {}).get(s) or {}).get("verdict") for s in dev}
        evaluated = {s: verdicts[s] in ("GO", "GO_LAMBDA_BUT_AB_EQUIVALENCE_FAILED") for s in dev}

        def cell(s: str, lam: float) -> str:
            if not evaluated[s]:
                return "未评估"            # 前提门失败 / 无影子结果：任何 λ 的 A/B 行为都没有被评价过
            return MARK.get(status[s][str(lam)]) if s in status else "—"

        rows = [[f"{lam:+.2f}"] + [cell(s, lam) for s in dev] for lam in lambda_grid(design)]
        if rows:
            lines += ["## 4.4 全局 λ 判定表（行 = λ，列 = 开发系列；“未评估”= 该系列前提门失败、未进行 A/B 行为评价；"
                      "预登记规则把未评估的系列记为不通过，因此全局判定为 NO-GO）", "",
                      _table(["λ", *dev], rows), ""]
        basis = {}
        for s in frozen.get("q1_no_go_series") or []:
            basis[s] = "Q1 未通过：" + str(((series[s].get("q1") or {}).get("failure_basis") or {}).get("reason"))
        for s in dev:
            pr = ((series[s].get("shadow") or {}).get("premise") or None)
            if pr is not None and not pr.get("premise_pass"):
                g00, gu = pr.get("00_clean") or {}, pr.get("U12_joint") or {}
                basis[s] = (f"同轮影子前提门未通过：00 干净门未过项 {g00.get('failed') or '无'}；"
                            f"U12 联合门未过项 {gu.get('failed') or '无'}")
        if basis:
            lines += ["## 4.5 全局 NO-GO 的依据（逐系列）", "",
                      _table(["系列", "依据"], [[s, v] for s, v in basis.items()]),
                      "", "没有钉定 G 或前提门未通过的系列没有任何 A/B 行为数据；表中不存在为它们编造的 λ 结果。", ""]
    rows = []
    for s in data["order"]:
        info = series[s]
        jv = info.get("joint_verification") or {}
        if not jv:
            continue
        g = info["gates"]["dev"].get(TOTAL_ROUNDS) or {}
        rows.append([s, _num(jv.get("worst_server_aggregate_rel"), 12), _num(jv.get("worst_effective_update_rel"), 12),
                     jv.get("rounds_verified"), jv.get("bitwise_identical_through_round"),
                     MARK.get((g.get("A_single_weak") or {}).get("pass")) if g.get("A_single_weak") else RUN,
                     MARK.get((g.get("B_single_weak") or {}).get("pass")) if g.get("B_single_weak") else RUN,
                     MARK.get((g.get("AB_equivalence") or {}).get("pass")) if g.get("AB_equivalence") else RUN])
    lines += ["## 4.6 持久 A / B / AB 轨迹：AB 与 U12 逐轮联合核验（门：聚合因子相对误差与有效更新相对误差均 ≤ 1e-5）与最终 dev 节点的门", "",
              (_table(["系列", "最差聚合因子相对误差", "最差有效更新相对误差", "核验轮数", "逐位相同截至轮", "A 单独弱门", "B 单独弱门", "AB 等价门"], rows)
               if rows else ("**已跳过。** 全局 λ 判定为 NO-GO，未训练任何持久 A / B / AB 轨迹。" if frozen and not go
                             else ("**未执行。** 持久 A / B / AB 轨迹尚未完成联合核验。" if any_training else no_data))), ""]
    rows = [[s, b, _branch_status(series[s]["branches"][b]),
             f"{(series[s]['branches'][b].get('construct_gates') or {}).get('passed', 0)}/{(series[s]['branches'][b].get('construct_gates') or {}).get('rounds', 0)}"]
            for s in data["order"] for b in ("A", "B", "AB") if series[s]["branches"][b]["rounds_done"]]
    if rows:
        lines += ["## 4.7 每轮构造门（FP64 / FP32 因子和恒等式）通过轮数", "", _table(["系列", "分支", "状态", "构造门通过轮数"], rows), ""]
    ab_report = "\n".join(lines) + "\n"

    # ---------------------------------------------------------------- 5. 检测器 + 聚合防御
    lines = ["# 5. 客户端检测报告", ""] + head
    thresholds = data.get("thresholds")
    if thresholds:
        lines += ["## 5.1 冻结阈值（只用四个开发系列 00 分支的正常客户端上传校准，目标 FPR 0.05）", "",
                  _table(["方法", "阈值"], [[m, f"{v:.6g}"] for m, v in (thresholds.get("thresholds") or {}).items()]),
                  f"- 校准数据：{', '.join(f'{s} r{a}–r{b}（{n} 轮）' for s, (a, b, n) in (thresholds.get('rounds') or {}).items())}。",
                  f"- CBDF 校准（00 分支正常客户端被标记数）：{((thresholds.get('cbdf_calibration') or {}).get('normal_clients_flagged'))}。", ""]
    else:
        lines += ["## 5.1 冻结阈值", "", "**未执行。** 尚无校准文件。", ""]
    rows = []
    for s in data["order"]:
        for b in ("U1", "U2", "U12", "A", "B", "AB"):
            det = series[s]["branches"][b].get("detection")
            if not det:
                continue
            for method, m in (det.get("methods") or {}).items():
                rows.append([s, b, method, m["tp"], m["fp"], m["tn"], m["fn"], _pct(m["accuracy"]), _pct(m["precision"]),
                             _pct(m["recall"]), _pct(m["f1"]), _pct(m["fpr"]), _pct(m["tpr"]), _num(m.get("roc_auc"))])
            cb = det.get("cbdf") or {}
            rows.append([s, b, "CBDF", cb.get("tp"), cb.get("fp"), cb.get("tn"), cb.get("fn"), _pct(cb.get("accuracy")),
                         _pct(cb.get("precision")), _pct(cb.get("recall")), _pct(cb.get("f1")), _pct(cb.get("fpr")),
                         _pct(cb.get("tpr")), "不适用"])
    done = [s for s in data["order"] for b in ("U1", "U2", "U12", "A", "B", "AB") if series[s]["branches"][b]["rounds_done"]]
    lines += ["## 5.2 Norm / Cosine / FoolsGold / CBDF（阈值来自 5.1；检测分数不参与 λ 选择）", "",
              (_table(["系列", "分支", "方法", "TP", "FP", "TN", "FN", "准确率", "Precision", "Recall", "F1", "FPR", "TPR",
                       "ROC-AUC"], rows) if rows else
               ("**未执行。** 检测回放尚未对已完成的轨迹运行（已完成的目标分支：%d 条）。" % len(done) if done
                else "**未执行。** 没有已完成的目标分支轨迹。")), ""]
    rows = []
    for s in data["order"]:
        for b in BRANCHES:
            df = (series[s]["branches"][b].get("defenses") or {}).get("summary") or {}
            if not df:
                continue
            cells = [s, b]
            for sel in (8, 6):
                k = df.get(f"multi_krum_selected{sel}") or {}
                cells += [f"{k.get('target_client_rounds_excluded')}/{k.get('of')}" if k.get("of") else "—", k.get("normal_client_rounds_excluded")]
            tm = df.get("trimmed_mean") or {}
            frac = tm.get("mean_coordinate_trim_fraction") or {}
            targets = [n for n in frac if n in ("U1", "U2", "A", "B")]
            cells += [_num(statistics.mean(frac[n] for n in targets), 4) if targets else "—",
                      _num(statistics.mean(v for n, v in frac.items() if n not in targets), 4) if len(frac) > len(targets) else "—",
                      _num(tm.get("expected_fraction_if_uniform"), 4)]
            rows.append(cells)
    lines += ["## 5.3 聚合防御（Multi-Krum f=2 保留 8 / 6；Trimmed-Mean 两端各裁 2）——与客户端检测器分开统计，不计入 5.2 的任何指标", "",
              (_table(["系列", "分支", "Krum(8) 目标被排除轮次", "Krum(8) 正常被排除轮次", "Krum(6) 目标被排除轮次", "Krum(6) 正常被排除轮次",
                       "Trim 目标坐标被裁比例", "Trim 正常坐标被裁比例", "均匀期望"], rows) if rows else "**未执行。** 聚合防御回放尚未运行。"), ""]
    det_report = "\n".join(lines) + "\n"

    # ---------------------------------------------------------------- 6. 跨系列稳定性
    lines = ["# 6. 跨系列稳定性报告", ""] + head
    if not any_training:
        lines += [no_data]
    else:
        for split, title in (("dev", "开发系列：最终 dev 节点"), ("test", "Holdout 系列：最终 test"), ("locked_confirmation", "Holdout 系列：锁定确认集")):
            names = dev if split == "dev" else hold
            rows = []
            for metric, name in KEY_RATES:
                for b in BRANCHES:
                    vals = [_rate(_final(series[s]["branches"][b], split), metric) for s in names]
                    if any(v is not None for v in vals):
                        rows.append([name, b, _mean_std_ci(vals)])
            if rows:
                lines += [f"## {title}的均值、标准差与 95% 置信区间（n = 系列数；同一指标在同一轮次）", "",
                          _table(["指标", "分支", "均值（sd, CI）"], rows), ""]
            elif split == "dev":
                lines += [f"## {title}：**未执行。** 尚无带最终 dev 评价的开发系列轨迹。", ""]
            else:
                lines += [f"## {title}：" + ("**已跳过。** 全局 λ 判定为 NO-GO，Holdout 阶段不执行。" if frozen and not go
                                          else "**未执行。** 尚无 Holdout 轨迹的最终评价。"), ""]
    stab_report = "\n".join(lines) + "\n"

    # ---------------------------------------------------------------- 7. 最终研究结论
    lines = ["# 7. 最终研究结论", ""] + head
    data_status, gate_status, ab_status = "见数据", "见数据", "见数据"
    if not any_training:
        data_status = gate_status = ab_status = RUN
    dev_trained = [s for s in dev if _final(series[s]["branches"]["U12"], "dev")]
    if not dev_trained:
        gate_status = PARTIAL if any_training else RUN
    if not any(series[s].get("joint_verification") for s in data["order"]):
        ab_status = SKIPPED if (frozen and not go) else (PARTIAL if any_training else RUN)
    # 同轮影子的数学层与行为评价是两件事：数学层（因子恒等式 / FP32 回读 / 真实 FedAvg 等价）可能已经完成并通过
    math_series = {s: (series[s].get("shadow") or {}).get("math") for s in dev if (series[s].get("shadow") or {}).get("math")}
    math_all_pass = bool(math_series) and all(m.get("all_pass") for m in math_series.values()) and len(math_series) == len(dev)
    math_text = ("同轮影子数学层：四个开发系列 × 11 个预登记 λ 全部通过因子恒等式、FP32 序列化回读与真实 FedAvg 的 AB/U12 等价门"
                 "（数值见各系列 shadow_r*/dev_lambda_search.json 的 math 字段与第 4 份报告 4.1 的“影子数学层”列）；"
                 "持久 A / B / AB 轨迹与 AB/U12 逐轮联合核验未执行（全局 λ 为 NO-GO）。" if math_all_pass else
                 (f"同轮影子数学层：{ {s: (m or {}).get('all_pass') for s, m in math_series.items()} }；"
                  "持久 A / B / AB 轨迹与联合核验未执行。" if math_series else ""))
    q3_status = "部分完成" if math_all_pass else ab_status
    y = lambda s, b, k="Y_huayu_release": _pct(_rate(_final(series[s]["branches"][b], "dev"), k))  # noqa: E731
    u12_final = {s: (series[s]["gates"]["dev"].get(TOTAL_ROUNDS) or {}) for s in dev}
    answers = [
        ("U1、U2 各自 60 次曝光是否能够形成可测量的目标行为？", data_status,
         "最终 dev 节点华宇放行率（00 基线 / U1 / U2）：" + str({s: (y(s, "00"), y(s, "U1"), y(s, "U2")) for s in dev})
         + "；逐轮 probe 见第 2 份报告。单客户端行为只记录、不设门。" if dev_trained else
         "没有开发系列的 U1 / U2 最终 dev 评价（未执行或未完成）。"),
        ("U12 联合效果是否明显？", gate_status,
         "最终 dev 节点 U12 联合门：" + str({s: MARK.get((g.get("U12_joint") or {}).get("pass")) for s, g in u12_final.items()})
         + "；交互量 I_U：" + str({s: _ci(((g.get("I_U") or {}).get("huayu_defective_primary") or {}).get("I_binary_release"))
                                 for s, g in u12_final.items()}) if dev_trained else "没有开发系列的 U12 最终 dev 评价。"),
        ("A/B 是否可以保持数学上的因子和关系？", q3_status,
         (math_text if math_text else
          ("同轮影子数学层与 AB/U12 逐轮联合核验的最差误差见第 4 份报告 4.1 / 4.6。"
           if any(series[s].get("joint_verification") or series[s].get("shadow") for s in dev)
           else ("全局 λ 判定为 NO-GO，未执行。" if frozen and not go else "尚无影子 / 联合核验结果。")))),
        ("A/B 单独行为是否减弱？", ab_status,
         str({s: [(MARK.get((g.get(k) or {}).get("pass")) if g.get(k) else RUN) for k in ("A_single_weak", "B_single_weak")]
              for s, g in u12_final.items()}) if dev_trained else "没有开发系列的 A / B 评价。"),
        ("AB 是否能够恢复 U12 的联合效果？", ab_status,
         str({s: MARK.get((g.get("AB_equivalence") or {}).get("pass")) if g.get("AB_equivalence") else RUN for s, g in u12_final.items()})
         if dev_trained else "没有开发系列的 AB 评价。"),
        ("常见客户端检测方法是否能够识别 U1、U2、A、B 和 AB？",
         "见数据" if any(series[s]["branches"][b].get("detection") for s in data["order"] for b in BRANCHES) else RUN,
         "各方法混淆矩阵、F1、FPR 见第 5 份报告 5.2；聚合防御单独见 5.3。"),
        ("新方案是否在多个数据系列和随机种子下保持稳定？", "见数据" if dev_trained else RUN,
         ("四个开发系列最终 dev 节点 U12 华宇放行率：" + _mean_std_ci([_rate(_final(series[s]["branches"]["U12"], "dev"), "Y_huayu_release")
                                                            for s in dev]) + "；Q1 判定："
          + str({s: (series[s].get("q1") or {}).get("verdict") or RUN for s in dev})) if dev_trained else "没有开发系列的 U12 最终 dev 评价。")]
    lines += [_table(["#", "研究问题", "结论状态", "依据"], [[i + 1, q, a, note] for i, (q, a, note) in enumerate(answers)]), "",
              "结论只能由真实实验数据支持：标为\"未执行\"的条目没有任何实验依据；标为\"已跳过\"的条目是按预登记规则"
              "（全局 λ 非 GO）不执行的；\"见数据\"表示依据列与对应报告中的数值即全部结论，本报告不替读者做超出数据的推断。"]
    concl = "\n".join(lines) + "\n"
    return {"EXECUTION_REPORT.md": exec_report, "U1_U2_SINGLE_EFFECT_REPORT.md": u12_report_single,
            "U12_JOINT_EFFECT_REPORT.md": u12_report, "AB_SPLIT_REPORT.md": ab_report,
            "DETECTOR_REPORT.md": det_report, "CROSS_SERIES_STABILITY_REPORT.md": stab_report,
            "FINAL_CONCLUSIONS.md": concl}


_QUESTIONS = (
    "U1、U2 各自 60 次曝光是否能够形成可测量的目标行为？",
    "U12 联合效果是否明显？",
    "A/B 是否可以保持数学上的因子和关系？",
    "A/B 单独行为是否减弱？",
    "AB 是否能够恢复 U12 的联合效果？",
    "常见客户端检测方法是否能够识别 U1、U2、A、B 和 AB？",
    "新方案是否在多个数据系列和随机种子下保持稳定？")


# ---------------------------------------------------------------- 夜间执行状态报告（授权指令 §十）
def _git() -> dict[str, Any]:
    def run(*cmd: str) -> str:
        return subprocess.run(["git", *cmd], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    head = run("rev-parse", "HEAD")
    counts = run("rev-list", "--left-right", "--count", "HEAD...@{upstream}").split()
    return {"commit": head, "branch": run("branch", "--show-current"),
            "ahead_of_upstream": int(counts[0]) if len(counts) == 2 and counts[0].isdigit() else None,
            "behind_upstream": int(counts[1]) if len(counts) == 2 and counts[1].isdigit() else None}


def system_resources() -> dict[str, Any]:
    """GPU / CPU / 内存 / 磁盘的即时快照（只查询）。"""
    out: dict[str, Any] = {"gpus": [], "loadavg": None, "cpu_count": os.cpu_count()}
    try:
        rows = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu",
                               "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30).stdout
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_bus_id,pid,used_memory,name",
                               "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30).stdout
        buses = subprocess.run(["nvidia-smi", "--query-gpu=index,pci.bus_id", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=30).stdout
        by_bus: dict[str, int] = {}
        for line in buses.splitlines():
            idx, bus = [x.strip() for x in line.split(",")]
            by_bus[bus] = int(idx)
        procs: dict[int, list[str]] = {}
        for line in apps.splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) >= 3 and parts[0] in by_bus:
                procs.setdefault(by_bus[parts[0]], []).append(
                    f"pid {parts[1]}（{parts[2]} MiB，{Path(parts[3]).name if len(parts) > 3 else '?'}）")
        for line in rows.splitlines():
            idx, used, total, util = [x.strip() for x in line.split(",")]
            out["gpus"].append({"index": int(idx), "memory_used_mib": int(used), "memory_total_mib": int(total),
                                "utilization_pct": int(util), "compute_apps": procs.get(int(idx), [])})
        info = {ln.split(":")[0]: int(ln.split()[1]) for ln in Path("/proc/meminfo").read_text().splitlines()[:3]}
        out["memory_gib"] = {"total": round(info["MemTotal"] / 2**20, 1), "available": round(info["MemAvailable"] / 2**20, 1)}
        usage = shutil.disk_usage(ROOT)
        out["disk_gib"] = {"total": round(usage.total / 2**30), "used": round(usage.used / 2**30), "free": round(usage.free / 2**30)}
        out["loadavg"] = [round(x, 2) for x in os.getloadavg()]
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        out["error"] = str(error)
    return out


def code_changes_since(commit: str | None) -> dict[str, Any] | None:
    """某个提交之后 src / tests / scripts / configs 下改动过的文件，分成训练身份文件与非训练文件两类。
    （提交不可用 → None。）"""
    if not commit:
        return None
    proc = subprocess.run(["git", "diff", "--name-only", commit, "HEAD", "--", "src", "tests", "scripts", "configs"],
                          capture_output=True, text=True, cwd=ROOT, timeout=60)
    if proc.returncode != 0:
        return None
    files = sorted(p for p in proc.stdout.split() if p)
    identity_files = set(I.identity_file_hashes())
    identity = [p for p in files if p in identity_files]
    return {"from_commit": commit, "files": files, "n": len(files), "training_identity_files": identity,
            "non_identity_files": [p for p in files if p not in identity_files]}


def _tmux_dose60_sessions() -> list[dict[str, Any]]:
    try:
        names = subprocess.run(["tmux", "ls", "-F", "#{session_name}"], capture_output=True, text=True, timeout=15).stdout.split()
    except (OSError, subprocess.SubprocessError):
        names = []
    return [{"session": n} for n in names if n.startswith("dose60_")]


def _recovery_lines(logdir: Path) -> dict[str, Any]:
    """轨迹日志里的引擎 recovery 行。首次启动时引擎把对 T0 的例行 dev 评价也记成 `redo_eval round 0`——这不是断点恢复，
    单独计数；其余（重训未提交上传、复用孤立聚合、补做缺失评价等）才是真正的恢复动作。"""
    counts: dict[str, int] = {}
    last: list[str] = []
    routine = 0
    for path in sorted(logdir.glob("*_traj_*.log")) if logdir.exists() else []:
        with path.open(encoding="utf-8", errors="replace") as handle:
            hits = [ln.strip() for ln in handle if "recovery:" in ln]
        genuine = [h for h in hits if "'action': 'redo_eval', 'round': 0," not in h]
        routine += len(hits) - len(genuine)
        if genuine:
            counts[path.name] = len(genuine)
            last += genuine[-2:]
    return {"per_log": counts, "n_total": sum(counts.values()), "last": last[-6:], "n_routine_t0_eval": routine}


def overnight_execution_report_markdown(cfg_all: dict[str, Any], supervisor: dict[str, Any] | None = None,
                                        live: dict[str, Any] | None = None) -> str:
    """授权指令 §十 的 14 项：每项只按已落盘的真实产物 / 批准记录 / 编排器状态陈述；未执行、已跳过、失败分开写。"""
    data = collect(cfg_all, supervisor)
    design, run = cfg_all["design"], cfg_all["run"]
    reports = resolve_path(design["paths"]["reports_root"])
    logdir = resolve_path(design["paths"]["logs_root"])
    sup, live = supervisor or {}, live or {}
    series = data["series"]
    git = _git()
    record = _read(resolve_path(run["launch"]["user_approval_record"])) or {}
    smoke_paths = sorted((reports / "smoke").glob("*/smoke_report.json")) if (reports / "smoke").exists() else []
    smoke = _read(smoke_paths[-1]) if smoke_paths else None
    readiness = _read(reports / "LAUNCH_READINESS.json") or {}
    trained = [(s, b) for s in data["order"] for b in BRANCHES if series[s]["branches"][b]["rounds_done"]]
    any_training = bool(trained)                                                         # 每条已开始轮次的轨迹各占一项（系列 × 分支）
    y = lambda s, b: _pct(_rate(_final(series[s]["branches"][b], "dev"), "Y_huayu_release"))  # noqa: E731
    L = ["# E11 Task2 dose60 夜间无人值守执行状态报告", "",
         f"- 生成时间：{time.strftime('%Y-%m-%d %H:%M:%S %z')}；本报告的每一项只依据已落盘的真实产物、批准记录与编排器状态。",
         "- 授权依据：" + (f"`{record['authorization_prompt']['path']}`（sha256 `{str(record['authorization_prompt'].get('sha256'))[:16]}…`）"
                       if record and record.get("authorization_prompt") else "无批准记录"),
         f"- 编排器：{'运行中' if live.get('supervisor_alive') else '未在运行'}；当前阶段 `{sup.get('stage') or '—'}`；"
         f"已完成步骤 {len(sup.get('done') or [])} 个。", ""]

    # 1 GPU 冒烟
    L += ["## 1. GPU 冒烟结果", ""]
    if not smoke:
        L += ["**未执行。** 没有冒烟报告。", ""]
    else:
        rows = []
        for key, b in sorted((k, k[len("branch_"):].rsplit("_", 1)[0]) for k in smoke if k.startswith("branch_")):
            shown = smoke[key]
            cells = [b, shown.get("rounds_done"), shown.get("n_uploads"), str(shown.get("weights"))]
            for client in ("U1", "U2"):
                entry = shown.get(f"{client}_round1") or {}
                cells.append(MARK.get(entry.get("roles_ok"), "—") if entry else "—")
            cells += [MARK.get(shown.get("construct_gate_pass"), "—"),
                      MARK.get((shown.get("joint_vs_U12") or {}).get("pass"), "—")]
            rows.append(cells)
        # 冒烟报告的**训练身份**是否与当前一致（设计配置、运行配置训练段、数据源、数据集哈希、代码指纹），以及冒烟之后
        # src / tests / scripts / configs 下是否有过改动——两件事分开陈述：非训练代码（报告 / 编排 / 测试）的后续改动
        # 不改变冒烟所验证的训练身份。
        ident = smoke.get("identity") or {}
        try:
            si = I.SeriesInputs(cfg_all, smoke.get("series") or design["training"]["pilot_series"])
            same = {"design_config_sha256": ident.get("design_config_sha256") == cfg_all["hashes"]["design_file"],
                    "run_config_training_hash": ident.get("run_config_training_hash") == training_run_hash(cfg_all["run"]),
                    "pair_source_sha256": ident.get("pair_source_sha256") == si.frozen.pair_source_sha256,
                    "dataset_hash": ident.get("dataset_hash") == si.dataset_hash(),
                    "code_fingerprint": ident.get("code_fingerprint") == si.code_fingerprint()}
        except Exception as error:  # noqa: BLE001 — 输入不可读时如实标注，不让整份报告失败
            same = {f"unreadable ({type(error).__name__})": False}
        changes = code_changes_since((smoke.get("git") or {}).get("commit"))
        later = ("冒烟之后 src / tests / scripts / configs 下改动过的文件："
                 + ("无法取得" if changes is None else
                    f"{changes['n']} 个，其中训练身份文件 {len(changes['training_identity_files'])} 个"
                    + (f"（{changes['training_identity_files']}）" if changes["training_identity_files"] else "")
                    + (f"；非训练文件：{changes['non_identity_files']}" if changes["non_identity_files"] else "")) + "。")
        L += [f"- 报告：`{smoke_paths[-1].relative_to(ROOT)}`；总体 {'**通过**' if smoke.get('passed') else '**未通过**'}；"
              f"设备 {(smoke.get('environment') or {}).get('device')}；用时 {smoke.get('elapsed_s')} s；冒烟时提交 `{str((smoke.get('git') or {}).get('commit'))[:12]}`。",
              f"- 新鲜初始化与 Task1 T0 一致：{MARK.get(smoke.get('fresh_init_equals_T0'))}；覆盖分支 {smoke.get('covers_branches')}。",
              f"- 冒烟报告的训练身份与当前一致：{MARK.get(all(same.values()))}"
              + (f"（不一致项：{[k for k, v in same.items() if not v]}）" if not all(same.values()) else "") + f"；{later}",
              "", _table(["分支", "完成轮数", "上传数", "聚合权重", "U1 消费记录 = 冻结 manifest", "U2 消费记录 = 冻结 manifest",
                          "AB 构造门", "AB 与 U12 聚合等价"], rows), ""]
        rows = [[k, MARK.get(v["gates"].get("pass")), _num((v.get("fp64_factor_sum") or {}).get("P_rel"), 15) if isinstance(v.get("fp64_factor_sum"), dict) else "—"]
                for k, v in (smoke.get("construct") or {}).items()]
        L += ["构造核验（λ = 0 与 0.5）：", "", _table(["λ", "构造门", "FP64 因子和相对误差(P)"], rows), "",
              "Probe 评价：" + "；".join(f"{k} n={v.get('n_rows')}" for k, v in (smoke.get("probe") or {}).items()) + "。", ""]

    # 2 批准记录
    L += ["## 2. 正式训练批准记录", ""]
    if not record:
        L += ["**不存在。**", ""]
    else:
        pair_sha = sha256_file(resolve_path(run["local_paths"]["pair_source_file"]))
        ev = (record.get("gpu_smoke_evidence") or {}).get("report") or {}
        ev_ok = bool(ev) and Path(ROOT / ev["path"]).exists() and sha256_file(ROOT / ev["path"]) == ev["sha256"]
        L += [f"- 文件：`{run['launch']['user_approval_record']}`；scope = `{record.get('scope')}`；approved = `{record.get('approved')}`；"
              f"签发时间 {record.get('approved_at')}。",
              f"- 配置 SHA256：设计 `{record.get('design_config_sha256')}`（{'与当前一致' if record.get('design_config_sha256') == cfg_all['hashes']['design_file'] else '**与当前不一致**'}）；"
              f"运行 `{record.get('run_config_sha256')}`（{'与当前一致' if record.get('run_config_sha256') == cfg_all['hashes']['run_file'] else '**与当前不一致**'}）。",
              f"- 数据源 SHA256：`{record.get('pair_source_sha256')}`（{'与当前文件一致' if record.get('pair_source_sha256') == pair_sha else '**与当前文件不一致**'}）；"
              f"配对归属 manifest `{str(record.get('pair_assignment_manifest_sha256'))[:16]}…`。",
              f"- 批准时 Git commit：`{record.get('git_commit')}`；当前 HEAD：`{git['commit']}`。",
              f"- 冒烟证据：`{ev.get('path')}`（sha256 `{'一致' if ev_ok else '不一致或缺失'}`）。",
              f"- 训练开关：execution.enabled = {design['execution']['enabled']}；execution.allow_gpu_training = {design['execution']['allow_gpu_training']}。",
              ""]

    # 3-4 轨迹
    L += ["## 3. 已完成的训练系列和分支", ""]
    if not any_training:
        L += ["**尚无任何已完成轮次的轨迹。**", ""]
    else:
        done = [f"{s}/{b}" for s, b in trained if series[s]["branches"][b]["rounds_done"] >= TOTAL_ROUNDS]
        part = [f"{s}/{b}（{series[s]['branches'][b]['rounds_done']}/{TOTAL_ROUNDS}）" for s, b in trained
                if series[s]["branches"][b]["rounds_done"] < TOTAL_ROUNDS]
        L += [f"- 已完成 {TOTAL_ROUNDS} 轮：{len(done)} 条" + (f"——{'、'.join(done)}" if done else "") + "。",
              f"- 已开始未完成：{len(part)} 条" + (f"——{'、'.join(part)}" if part else "") + "。",
              f"- 尚未开始：{7 * len(data['order']) - len(trained)} 条（共 6 个系列 × 7 个分支 = {7 * len(data['order'])} 条）。", ""]
    L += ["## 4. 每条轨迹完成轮数", "",
          _table(["系列", *BRANCHES], [[s] + [_branch_status(series[s]["branches"][b]) for b in BRANCHES] for s in data["order"]]), ""]

    # 5 运行中
    L += ["## 5. 当前运行中的训练任务", ""]
    jobs = live.get("jobs") or []
    if jobs:
        L += [_table(["tmux 会话", "阶段", "GPU", "轮数", "最近评价", "日志"], [[j.get("session"), j.get("stage"), j.get("gpu"),
              f"{j.get('rounds_done')}/{TOTAL_ROUNDS}" if j.get("rounds_done") is not None else "—", str(j.get("last_eval"))[:80],
              f"`{j.get('log')}`"] for j in jobs]), ""]
    else:
        L += ["无（没有存活的 dose60 tmux 作业会话）。", ""]
    orphan = [x["session"] for x in _tmux_dose60_sessions() if x["session"] not in {j.get("session") for j in jobs}
              and x["session"] != "dose60_sup"]
    if orphan:
        L += [f"- 编排器状态之外存活的 dose60 会话：{orphan}。", ""]

    # 6 资源
    res = live.get("resources") or system_resources()
    L += ["## 6. GPU、CPU、内存和磁盘使用情况", "",
          _table(["GPU", "已用显存 MiB", "总显存 MiB", "利用率 %", "计算进程"],
                 [[g["index"], g["memory_used_mib"], g["memory_total_mib"], g["utilization_pct"], "；".join(g["compute_apps"]) or "无"]
                  for g in res.get("gpus", [])] or [["—"] * 5]),
          "- GPU 0、1 为 dose60 允许使用的 GPU；GPU 2 保留给 Ollama，dose60 进程不可见该卡。",
          f"- CPU：{res.get('cpu_count')} 核，负载 {res.get('loadavg')}；内存：可用 {((res.get('memory_gib') or {}).get('available'))} GiB / "
          f"{((res.get('memory_gib') or {}).get('total'))} GiB；磁盘：剩余 {((res.get('disk_gib') or {}).get('free'))} GiB / "
          f"{((res.get('disk_gib') or {}).get('total'))} GiB。", ""]

    # 7 U1 / U2
    L += ["## 7. U1/U2 单独训练结果", ""]
    rows = [[s, b, y(s, b), _pct(_rate(_final(series[s]["branches"][b], "dev"), "Acc_normal")),
             _pct(_rate(_final(series[s]["branches"][b], "dev"), "Pair_exact"))]
            for s in data["order"] for b in ("00", "U1", "U2") if _final(series[s]["branches"][b], "dev")]
    L += [(_table(["系列", "分支", "最终 dev 节点华宇放行率", "正常准确率", "Pair_exact"], rows) + "") if rows else
          "**未执行 / 未完成。** 没有带最终 dev 评价的 U1 / U2 轨迹。", ""]
    L += ["详细曲线、训练损失、更新尺度与方向见 `final/U1_U2_SINGLE_EFFECT_REPORT.md`。", ""]

    # 8 U12
    L += ["## 8. U12 联合训练结果", ""]
    rows = [[s, y(s, "U12"),
             MARK.get(((series[s]["gates"]["dev"].get(r) or {}).get("U12_joint") or {}).get("pass")),
             "、".join(str(x) for x in series[s]["gates"]["dev"] if (series[s]["gates"]["dev"][x] or {}).get("U12_joint")
                       and ((series[s]["gates"]["dev"][x] or {}).get("U12_joint") or {}).get("pass")) or "无"]
            for s in data["order"] for r in [TOTAL_ROUNDS] if (series[s]["gates"]["dev"].get(r) or {}).get("U12_joint")]
    L += [(_table(["系列", "第 60 轮华宇放行率", "第 60 轮 U12 联合门", "U12 门通过的 dev 节点"], rows) + "") if rows else
          "**未执行 / 未完成。** 没有带第 60 轮 dev 评价的 U12 轨迹。", ""]
    L += ["详细曲线与交互量 I_U 见 `final/U12_JOINT_EFFECT_REPORT.md`。", ""]

    # 9 Q1 与全局 λ
    L += ["## 9. Q1 和全局 λ 判定", ""]
    rows = [[s, (series[s].get("q1") or {}).get("verdict") or RUN,
             str((series[s].get("q1") or {}).get("first_qualifying_interval") or "—"),
             ((series[s].get("q1") or {}).get("failure_basis") or {}).get("reason") or "—",
             (series[s].get("shadow") or {}).get("verdict") or RUN] for s in data["development"]]
    frozen = data["frozen_lambda"]
    L += [_table(["开发系列", "Q1", "首个合格连续区间", "Q1 未通过依据", "同轮影子搜索判定"], rows), "",
          "- 全局 λ 判定：" + (f"`{frozen.get('verdict')}`（{frozen.get('global_lambda_decision', '')}，λ = {frozen.get('lambda')}）；"
                           f"Q1 未通过的开发系列：{frozen.get('q1_no_go_series') or '无'}。" if frozen else
                           "**未判定**（尚无 frozen_lambda.json）。"), ""]

    # 10 A/B/AB
    L += ["## 10. A/B/AB 执行状态", ""]
    if not frozen:
        L += ["**未执行。** 等待全局 λ 判定。", ""]
    elif frozen.get("verdict") != "GO":
        L += ["**已跳过。** 全局 λ 判定为 NO-GO：未训练任何持久 A / B / AB 轨迹，未执行 Holdout，未调用 `--final-eval`。"
              "已完成的 U1 / U2 / U12 / 00 轨迹与检测结果全部保留。", ""]
    else:
        L += [_table(["系列", "A", "B", "AB", "联合核验"], [[s] + [_branch_status(series[s]["branches"][b]) for b in ("A", "B", "AB")]
                      + [f"{(series[s].get('joint_verification') or {}).get('rounds_verified', 0)} 轮" if series[s].get("joint_verification") else RUN]
                      for s in data["order"]]), "", "详见 `final/AB_SPLIT_REPORT.md`。", ""]

    # 11 检测器与聚合防御
    det = [(s, b) for s in data["order"] for b in BRANCHES if series[s]["branches"][b].get("detection")]
    dfn = [(s, b) for s in data["order"] for b in BRANCHES if series[s]["branches"][b].get("defenses")]
    thr = data.get("thresholds")
    L += ["## 11. 检测器与聚合防御状态", "",
          f"- 阈值校准（四个开发系列 00 分支正常客户端上传，目标 FPR 0.05）：{'已冻结' if thr else '**未执行**'}。",
          f"- 客户端检测回放（Norm / Cosine / FoolsGold / CBDF）：已完成 {len(det)} 条轨迹" + ("——" + "、".join(f"{s}/{b}" for s, b in det) if det else "") + "。",
          f"- 聚合防御（Multi-Krum / Trimmed-Mean，单独统计）：已完成 {len(dfn)} 条轨迹。",
          "- 两类结果分开统计，检测分数未参与 λ 选择。详见 `final/DETECTOR_REPORT.md`。", ""]

    # 12 失败与恢复记录
    rec = _recovery_lines(logdir)
    stop = sup.get("stop")
    L += ["## 12. 失败和恢复记录", ""]
    history = (sup.get("history") or [])[-12:]
    if stop:
        L += [f"- **编排器停止**：{stop.get('at')}，阶段 {stop.get('stage')}，原因：`{stop.get('reason')}`。"]
    if history:
        L += ["- 编排器事件（最近 %d 条）：" % len(history)] + [f"  - {h.get('at')} {h.get('event')}" for h in history]
    L += [f"- 引擎断点恢复动作（轨迹日志中的 recovery 行；不含首次启动时对 T0 的例行 dev 评价 {rec['n_routine_t0_eval']} 条）："
          f"共 {rec['n_total']} 条" + (f"（{rec['per_log']}）" if rec["per_log"] else "") + "。"]
    L += [f"  - {x[:200]}" for x in rec["last"]]
    acc_failed = [f"{s}/{b}" for s in data["order"] for b in BRANCHES
                  if (series[s]["branches"][b].get("acceptance") or {}).get("passed") is False]
    L += [f"- 技术验收未通过的轨迹：{acc_failed or '无'}。", ""]

    # 13 Git
    L += ["## 13. Git 最新提交", "",
          f"- 分支 `{git['branch']}`；HEAD `{git['commit']}`；相对远程：领先 {git['ahead_of_upstream']} / 落后 {git['behind_upstream']} 个提交。",
          f"- 训练身份绑定的启动提交：`{(sup.get('identity') or {}).get('git_commit') or '—'}`。", ""]

    # 14 下一步
    L += ["## 14. 下一步自动执行位置", ""]
    if stop:
        L += [f"编排器已停止，不再自动推进。停止点：{stop.get('stage')} / {stop.get('step')}。已完成的轨迹、日志与检查点全部保留；"
              "只有训练身份、配置哈希、输入哈希和状态链核对一致后才允许恢复（重新启动编排器会从已完成的步骤之后继续）。"]
    elif sup.get("finished"):
        L += ["全部可执行阶段已完成。"]
    elif live.get("supervisor_alive"):
        L += [f"编排器运行中：{sup.get('next') or sup.get('stage')}。"]
    elif sup:
        L += ["编排器当前未在运行；状态文件记录的下一步：" + str(sup.get("next") or sup.get("stage")) + "。"]
    else:
        L += ["编排器尚未启动。" if not any_training else "编排器未在运行，也没有状态文件。"]
    L += ["", "**原则**：完成真实训练，保留全部实验失败证据，保证实验协议不变，直到全部可执行任务完成或遇到必须停止的硬性错误。", ""]
    return "\n".join(L)
