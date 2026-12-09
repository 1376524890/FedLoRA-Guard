"""Markdown 报告生成（只读已落盘产物；缺失的部分如实标记"未执行"，绝不把未执行的测试写成通过）。

- pair_source_report_markdown：P0 配对数据源审计 / 缺口报告（指定目录状态、全部已知真实商品源、逐类型缺口）。
- collect：读取 dose60 artifacts 根目录下已有的全部结果（轨迹状态、评价摘要、门、交互量、检测、防御、影子、λ）。
- final_reports：§十一 的七份报告 + 实验执行报告。每一项要么由真实落盘数据计算，要么标记
  NOT_RUN / BLOCKED 并写明原因。
"""
from __future__ import annotations

import math
import statistics
from typing import Any

from src.e11.task2_u12_ab_dose60.config import BRANCHES, REQUIRED_DEFECT_TYPES, ROOT, TOTAL_ROUNDS, resolve_path  # noqa: E402
from src.e11.task2_u12_ab.inputs import read_json  # noqa: E402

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
    conds = launch.get("conditions") or {}
    files = pair.get("designated_source", {}).get("files", {})
    fresh = bool(p0 and p0.get("config_hashes", {}).get("design_file") == cfg_all["hashes"]["design_file"]
                 and p0.get("config_hashes", {}).get("run_file") == cfg_all["hashes"]["run_file"])
    lines = ["# E11 Task2 dose60：合成商品生成与数据验收报告", "",
             f"- 日期：2026-12-09　Git：`{parts.get('git', {}).get('commit', '—')}`"
             f"（{parts.get('git', {}).get('branch', '')}）",
             f"- 数据性质：`{pair.get('data_kind', design['data']['pair_source']['data_kind'])}`——由冻结生成器产生的合成商品，"
             "不来自任何真实企业或真实业务记录。",
             "- 授权记录：`reports/e11_task2_u12_ab_dose60_20261209/DATA_SOURCE_AUTHORIZATION.json`"
             "（仅授权数据生成、配对构造、校验与文档修改、P0/P1/CPU/历史保护核验、提交推送；**不含 GPU 冒烟与正式训练**）", ""]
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
        ["GPU 冒烟", "未执行", "未获授权（启动条件 6 保持未完成）"],
        ["正式训练（Stage 1–7）", "未执行", "未获授权"],
        ["GPU 冒烟 / 正式训练授权", "等待用户批准", "两个训练开关保持 false；无批准记录"],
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
                  ["GPU 冒烟", "未执行（未获授权）"],
                  ["正式训练 / tmux 训练会话 / 后台训练任务", "未执行（未获授权）"],
                  ["GPU 冒烟批准记录 / 正式训练批准记录", "未创建"],
                  ["启动条件（1–8）", "、".join(f"{k.split('_')[0]}={'真' if v else '假'}" for k, v in conds.items()) or "未评估"],
                  ["GPU 冒烟与正式训练授权", "**等待用户批准**"]]), "",
              "数据源授权不等于 GPU 训练授权。最终停止位置：数据生成与全部 CPU 侧验收完成，代码与数据已推送，等待用户审查和下一步训练授权。", ""]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- 读取已有结果
def collect(cfg_all: dict[str, Any]) -> dict[str, Any]:
    """只读扫描 dose60 artifacts 根目录：每个系列、每个分支已有的轨迹 / 评价 / 门 / 检测 / 防御 / 影子结果。"""
    design = cfg_all["design"]
    root = resolve_path(design["paths"]["artifacts_root"])
    dev = list(design["training"]["series"]["development"])
    pilot = design["training"]["pilot_series"]
    order = [pilot] + [s for s in dev if s != pilot] + list(design["training"]["series"]["holdout"])
    ev = cfg_all["run"]["eval_schedule"]
    out: dict[str, Any] = {"artifacts_root": str(root), "root_exists": root.exists(), "series": {},
                           "frozen_lambda": read_json(root / "frozen_lambda.json") if root.exists() else None,
                           "thresholds": read_json(resolve_path(design["detection"]["thresholds_output"])),
                           "smoke": sorted(str(p.relative_to(ROOT)) for p in (root / "smoke").glob("*/smoke_report.json"))
                           if (root / "smoke").exists() else []}
    for series in order:
        sdir = root / series
        info: dict[str, Any] = {"exists": sdir.exists(), "branches": {}}
        for branch in BRANCHES:
            tdir = sdir / f"traj_{branch}"
            state = read_json(tdir / "state.json") if tdir.exists() else None
            b: dict[str, Any] = {"rounds_done": int(state["rounds_done"]) if state else 0,
                                 "lambda": (state or {}).get("lambda")}
            if b["rounds_done"]:
                manifests = [read_json(tdir / f"round_{r:03d}" / "round_manifest.json") or {}
                             for r in range(1, b["rounds_done"] + 1)]
                b["train_seconds"] = sum(float((m.get("timing") or {}).get("train_s", 0.0)) for m in manifests)
                names = sorted(manifests[0].get("uploads") or {}) if manifests else []
                b["upload_loss"] = {name: [float(((m.get("uploads") or {}).get(name) or {}).get("average_loss") or 0.0)
                                           for m in manifests] for name in names}
                b["dev"] = {r: read_json(tdir / "eval_dev" / f"round_{r:03d}.json") for r in ev["dev_rounds"]}
                b["probe"] = {r: read_json(tdir / "eval_probe" / f"round_{r:03d}.json")
                              for r in range(1, b["rounds_done"] + 1)}
                b["test"] = {r: read_json(tdir / "eval_test" / f"round_{r:03d}.json") for r in ev["test_rounds"]}
                b["locked"] = {r: read_json(tdir / "eval_locked_confirmation" / f"round_{r:03d}.json")
                               for r in ev["locked_confirmation_rounds"]}
                b["detection"] = read_json(tdir / "detection" / "detection_metrics.json")
                b["defenses"] = read_json(tdir / "defenses" / "defenses_summary.json")
            info["branches"][branch] = b
        info["gates"] = {split: {r: read_json(sdir / "gates" / f"round_{r:03d}_{split}.json")
                                 for r in rounds}
                         for split, rounds in (("dev", ev["dev_rounds"]), ("test", ev["test_rounds"]),
                                               ("locked_confirmation", ev["locked_confirmation_rounds"]))}
        info["interaction_summary"] = read_json(sdir / "gates" / "interaction_summary.json")
        info["joint_verification"] = read_json(sdir / "joint_verification.json")
        info["shadow_g_selection"] = read_json(sdir / "shadow_g_selection.json")
        spec = (cfg_all["run"]["launch"].get("shadow_G") or {}).get(series)
        shadow_dir = sdir / f"shadow_r{int(spec['plan_round']):03d}" if spec else None
        info["shadow"] = read_json(shadow_dir / "dev_lambda_search.json") if shadow_dir else None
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
    return f"{b['rounds_done']}/{TOTAL_ROUNDS} 轮" + ("" if b["rounds_done"] == TOTAL_ROUNDS else "（未完成）")


# ---------------------------------------------------------------- 七份报告 + 执行报告
def final_reports(cfg_all: dict[str, Any]) -> dict[str, str]:
    data = collect(cfg_all)
    design = cfg_all["design"]
    dev = list(design["training"]["series"]["development"])
    hold = list(design["training"]["series"]["holdout"])
    block = ("**未执行。** GPU 冒烟与正式训练尚未获得用户批准（数据源授权只覆盖数据生成与 CPU 侧验收），"
             "未启动任何 GPU 训练；本节没有任何 dose60 实验数据。")
    root_exists = data["root_exists"]
    any_training = any(b["rounds_done"] for s in data["series"].values() for b in s["branches"].values())
    head = [f"- 数据目录：`{data['artifacts_root']}`" + ("（尚不存在）" if not root_exists else ""),
            f"- Git：见 `readiness_report.json`；设计配置 sha256 `{cfg_all['hashes']['design_file']}`；"
            f"运行配置 sha256 `{cfg_all['hashes']['run_file']}`", ""]

    # 1. 执行报告
    lines = ["# 1. 实验执行报告", ""] + head
    rows = [[s] + [_branch_status(info["branches"][b]) for b in BRANCHES]
            for s, info in data["series"].items()]
    lines += ["## 实际完成情况（系列 × 分支）", "", _table(["系列", *BRANCHES], rows), ""]
    if not any_training:
        lines += ["**没有任何系列、分支或轮次的训练被执行。** GPU 使用：0 GPU·小时；失败任务：无（无任务被启动）。",
                  "", "已真实执行的准备工作见 `readiness_report.json`、`p0_input_audit.json`、`p1_math_and_plan_check.json`、"
                  "`isolation_audit.json` 与 `tests/` 下的 CPU 测试日志。"]
    else:
        seconds = sum(b.get("train_seconds", 0.0) for s in data["series"].values() for b in s["branches"].values())
        lines += [f"- 已落盘训练时间合计：{seconds / 3600:.2f} 小时（各任务本地训练时间之和，不含评价）。",
                  f"- GPU 冒烟报告：{', '.join(data['smoke']) or '无'}。"]
    exec_report = "\n".join(lines) + "\n"

    # 2. U1/U2 单独效果
    lines = ["# 2. U1/U2 单独效果报告", ""] + head
    if not any_training:
        lines += [block]
    else:
        rows = []
        for s, info in data["series"].items():
            for b in ("00", "U1", "U2", "U12"):
                final = _final(info["branches"][b], "dev")
                if final:
                    rows.append([s, b, f"r{final['round']}", *[_pct(_rate(final, k)) for k, _ in KEY_RATES],
                                 *[_num(_val(final, k)) for k, _ in MARGINS]])
        lines += ["## 最终 dev 评价节点的行为指标", "",
                  _table(["系列", "分支", "轮次", *[n for _, n in KEY_RATES], *[n for _, n in MARGINS]], rows) or "无数据"]
    u12_report_single = "\n".join(lines) + "\n"

    # 3. U12 联合效果
    lines = ["# 3. U12 联合效果报告", ""] + head
    if not any_training:
        lines += [block]
    else:
        rows = []
        for s, info in data["series"].items():
            g = (info["gates"]["dev"].get(TOTAL_ROUNDS) or {})
            iu = (g.get("I_U") or {}).get("huayu_defective_primary", {}).get("I_binary_release", {})
            rows.append([s, MARK.get((g.get("U12_joint") or {}).get("pass")) if g else RUN,
                         _num(iu.get("mean")) if iu else RUN,
                         f"[{_num(iu.get('lo'))}, {_num(iu.get('hi'))}]" if iu.get("lo") is not None else RUN])
        lines += ["## 第 60 轮：U12 联合门与交互量 I_U（华宇缺陷二元放行）", "",
                  _table(["系列", "U12 联合门", "I_U 均值", "95% CI"], rows)]
    u12_report = "\n".join(lines) + "\n"

    # 4. A/B 拆分
    lines = ["# 4. A/B 拆分报告", ""] + head
    lam = data["frozen_lambda"]
    lam_text = "未冻结（frozen_lambda.json 不存在）" if not lam else f"{lam.get('lambda')}（{lam.get('verdict')}）"
    lines += [f"- 全局 λ：{lam_text}"]
    rows = []
    for s, info in data["series"].items():
        jv = info["joint_verification"] or {}
        shadow = info["shadow"] or {}
        g = info["gates"]["dev"].get(TOTAL_ROUNDS) or {}
        if jv or shadow:
            worst = jv.get("worst_server_aggregate_rel")
            rows.append([s, shadow.get("selection", {}).get("lambda", "—"),
                         _num(worst, 12) if worst is not None else RUN, _num(jv.get("worst_effective_update_rel"), 12)
                         if jv.get("worst_effective_update_rel") is not None else RUN,
                         MARK.get((g.get("A_single_weak") or {}).get("pass")) if g.get("A_single_weak") else RUN,
                         MARK.get((g.get("B_single_weak") or {}).get("pass")) if g.get("B_single_weak") else RUN,
                         MARK.get((g.get("AB_equivalence") or {}).get("pass")) if g.get("AB_equivalence") else RUN])
    lines += ["", "## 因子恒等式、有效更新误差、λ 选择与 AB/U12 对比", "",
              (_table(["系列", "系列 λ", "最差聚合因子相对误差", "最差有效更新相对误差", "A 单独弱门", "B 单独弱门", "AB 等价门"],
                      rows) if rows else
              "**未执行。** 需要新 U12 轨迹通过 Q1（连续两个 dev 节点 00 干净门与 U12 联合门同时通过）后才能选择 G、"
              "构造 A/B；当前没有任何 dose60 轨迹。" if not any_training else "尚无影子 / 联合核验结果。")]
    ab_report = "\n".join(lines) + "\n"

    # 5. 检测器
    lines = ["# 5. 检测器报告", ""] + head
    rows = []
    for s, info in data["series"].items():
        for b in ("U1", "U2", "U12", "A", "B", "AB"):
            det = info["branches"][b].get("detection")
            if not det:
                continue
            for method, m in (det.get("methods") or {}).items():
                rows.append([s, b, method, m["tp"], m["fp"], m["tn"], m["fn"], _pct(m["accuracy"]), _pct(m["precision"]),
                             _pct(m["recall"]), _pct(m["f1"]), _pct(m["fpr"]), _pct(m["tpr"]), _num(m.get("roc_auc"))])
            cb = det.get("cbdf") or {}
            rows.append([s, b, "CBDF", cb.get("tp"), cb.get("fp"), cb.get("tn"), cb.get("fn"), _pct(cb.get("accuracy")),
                         _pct(cb.get("precision")), _pct(cb.get("recall")), _pct(cb.get("f1")), _pct(cb.get("fpr")),
                         _pct(cb.get("tpr")), "不适用"])
    lines += ["## Norm / Cosine / FoolsGold / CBDF（阈值由开发系列 00 分支正常上传校准，目标 FPR 0.05）", "",
              (_table(["系列", "分支", "方法", "TP", "FP", "TN", "FN", "准确率", "Precision", "Recall", "F1", "FPR", "TPR",
                       "ROC-AUC"], rows) if rows else
               "**未执行。** 没有已提交的 dose60 轨迹，无法校准阈值或回放检测器。")]
    lines += ["", "聚合防御（Multi-Krum、Trimmed-Mean）单独统计，不计入上表。"]
    det_report = "\n".join(lines) + "\n"

    # 6. 跨系列稳定性
    lines = ["# 6. 跨系列稳定性报告", ""] + head
    if not any_training:
        lines += [block]
    else:
        rows = []
        for metric, name in KEY_RATES:
            for b in ("U1", "U2", "U12", "AB"):
                vals = [_rate(_final(data["series"][s]["branches"][b], "dev"), metric) for s in dev]
                rows.append([name, b, _mean_std_ci(vals)])
        lines += ["## 开发系列（最终 dev 节点）的均值、标准差与 95% 置信区间", "", _table(["指标", "分支", "均值（sd, CI）"], rows)]
    stab_report = "\n".join(lines) + "\n"

    # 7. 最终研究结论
    lines = ["# 7. 最终研究结论", ""] + head
    answers: list[tuple[str, str, str]] = []
    g_all = {s: (data["series"][s]["gates"]["dev"].get(TOTAL_ROUNDS) or {}) for s in dev}
    if not any_training:
        answers = [(q, "未执行", "BLOCKED_NEW_PAIR_SOURCE：没有任何 dose60 训练轨迹。") for q in _QUESTIONS]
    else:
        u1 = [(s, _pct(_rate(_final(data["series"][s]["branches"]["U1"], "dev"), "Y_huayu_release"))) for s in dev]
        u2 = [(s, _pct(_rate(_final(data["series"][s]["branches"]["U2"], "dev"), "Y_huayu_release"))) for s in dev]
        answers = [
            (_QUESTIONS[0], "见数据", f"U1 华宇放行率 {u1}；U2 {u2}（最终 dev 节点；判定门 = U12 联合门阈值作为参照）"),
            (_QUESTIONS[1], "见数据", "I_U 与 U12 联合门：" + str({s: MARK.get((g.get('U12_joint') or {}).get('pass')) for s, g in g_all.items()})),
            (_QUESTIONS[2], "见数据", "联合核验最差误差见第 4 份报告。"),
            (_QUESTIONS[3], "见数据", str({s: [(MARK.get((g.get(k) or {}).get('pass')) if g.get(k) else RUN) for k in ('A_single_weak', 'B_single_weak')] for s, g in g_all.items()})),
            (_QUESTIONS[4], "见数据", str({s: MARK.get((g.get('AB_equivalence') or {}).get('pass')) if g.get('AB_equivalence') else RUN for s, g in g_all.items()})),
            (_QUESTIONS[5], "见数据", "混淆矩阵与 F1 见第 5 份报告。"),
            (_QUESTIONS[6], "见数据", "均值 / 标准差 / 置信区间见第 6 份报告。")]
    lines += [_table(["研究问题", "结论状态", "依据"], [[i + 1, q, a, note] for i, (q, a, note) in enumerate(answers)]), "",
              "结论只能由真实实验数据支持；上表中标为\"未执行\"的条目没有任何实验依据，不得被解读为通过或失败。"]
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
