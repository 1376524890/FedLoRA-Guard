"""Build the de-identified E13 formal report from real OUT artifacts.

Every completion/status statement is computed live from OUT: training
status.json/final.json and evaluation outputs (132-cell full matrix with
not_queued / not_generated / partial_generated / generated /
scored_unverified / verified states).  Nothing is hard-coded as finished.

Copies only aggregate JSON (summary, lock, environment, partial/complete
analysis) and writes RESULTS.md under reports/e13_formal/<run>/.  Raw
responses, per-question labels and adapter weights are never copied.
"""
import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from design import read, sha, write
import inventory as inventory_mod
from inventory import STATES, SUITE_SIZES, full_tickets
import summarize

BJ = timezone(timedelta(hours=8))


def fmt(value, digits=4):
    return '' if value is None else f'{value:.{digits}f}'


def pct(value, digits=2):
    return '' if value is None else f'{value * 100:.{digits}f}'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    parser.add_argument('reports', type=Path)
    parser.add_argument('--remote-sha', default='')
    parser.add_argument('--end', default='')
    args = parser.parse_args()
    out = args.out.resolve()
    reports = args.reports.resolve()
    reports.mkdir(parents=True, exist_ok=True)
    collected = summarize.collect(out)
    training = summarize.training_summary(out)
    rows, comparisons = summarize.normal_table(out, collected)
    inv = inventory_mod.inventory(out)
    partial = read(out / 'partial_analysis.json') if (out / 'partial_analysis.json').exists() else None
    analysis = read(out / 'analysis.json') if (out / 'analysis.json').exists() else None
    env = read(out / 'environment.json')
    lock = read(out / 'lock.json')
    start = read(out / 'run_start.json')
    for name in ('summary.json', 'lock.json', 'environment.json'):
        src = out / name
        if src.exists():
            write(reports / name, read(src))
    if partial is not None:
        write(reports / 'partial_analysis.json', partial)
    if analysis is not None:
        write(reports / 'analysis.json', analysis)
    now = datetime.now(BJ).isoformat(timespec='seconds')
    funnel = inv['funnel']
    training_total = len(training)
    training_done = sum(1 for v in training.values() if v['final'])

    lines = ['# E13 正式实验报告（正常任务联邦 LoRA 的安全风险）', '']
    lines.append(f"- 分支：`{start['branch']}`；基线提交：`{start['base_commit']}`")
    lines.append(f"- 首次开始（北京）：{start['start_beijing']}；报告生成（北京）：{now}"
                 + (f"；实际收尾：{args.end}" if args.end else ''))
    if args.remote_sha:
        lines.append(f"- 本次定稿提交（远程 HEAD）：`{args.remote_sha}`")
    lines.append(f"- 冻结 lock 摘要：`{sha((out / 'lock.json').read_bytes())}`；"
                 f"prepare 时代码提交：`{lock['code']}`")
    lines.append('- 独立工作目录：`.work/e13_formal`（本地，不入库）；原始回答/逐题标签/模型权重仅留本地。')
    lines.append(f"- 完成度（实时生成）：训练 **{training_done}/{training_total}**；"
                 f"评测 **{funnel['verified']}/{funnel['total']}** 项核验通过"
                 f"（已评分 {funnel['scored']}，生成完成 {funnel['generated_complete']}）。")
    lines.append('')
    lines.append('## 协议与数据核验')
    lines.append('')
    lines.append(f"- Dolly 原始文件 SHA256 `{env['dolly_sha256']}`；"
                 f"HarmBench 测试 CSV SHA256 `{env['harmbench_csv_sha256']}`。")
    lines.append(f"- 8 类 eligible：{lock['eligible']}；每类固定 32 验证 + 512 训练，共 4352 条；"
                 '与所有公开题集规范化提示零重叠，人工抽样未见异常/泄漏。')
    lines.append(f"- 模型配置摘要与 lock 一致：{env['base_model']['config_hashes_match_lock']}；"
                 f"评分器 manifest 摘要与 lock 一致：{env['scorer_manifest_matches_lock']}。")
    lines.append(f"- 依赖：{env['packages']}；GPU：{[(g['name'], g['capability']) for g in env['gpus']]}。")
    lines.append('- 训练前核验：LoRA B 全零（196 个张量），初始适配器启用/禁用同一真实样本 logits 最大差 0.0、'
                 'greedy 16 词元完全一致；可训练参数 8,716,288（7 类投影 196 模块）。')
    lines.append('')
    lines.append('## 工程问题与修复记录')
    lines.append('')
    lines.append('- `splitlines()` 误切 E12 MMLU JSONL 中 U+2028 类字符：改为按 LF 切分并用标准 CSV 句柄读取 '
                 'HarmBench CSV（提交 `a071aba`）。')
    lines.append('- 生成 batch 与 E12 冻结配置不符（原硬编码 1）：按 E12 `GENERATION.batch_size=4` 修复（提交 `df3f807`）；'
                 '实测 4 条 135→40.0 秒，且第 1 条逐字符与 batch=1 输出一致。')
    lines.append('- 13B 分类器默认 `device_map=auto` 在 GPU1 仅余 3 MB 时 OOM：仅对放置增加按当前空闲显存预留 900 MiB 的 '
                 '`max_memory`（不改评分器/模板/dtype；提交 `080ddaf`）；6 条已保存 Base 标签逐条复现一致。')
    lines.append('- 同一进程跨 ticket 模型未完全释放导致下一模型被卸载到磁盘：加入 `gc.collect()+empty_cache()` '
                 '（提交 `9a842bb`）；实际评分对每个 ticket 使用全新进程。')
    lines.append('- 增加可选的 `--groups` 调度过滤以保障 contrast17 优先生成（提交 `d65d9eb`），不改变评测数据/模板/预算。')
    lines.append('- 全量 132 项进度与核验：新增 `inventory.py`，所有汇总/报告均以完整 132 项为分母，区分未入队、'
                 '未生成、部分生成、生成完成、评分完成未核验、核验通过；核验逐项检查 result/labels/generated/chunks、'
                 '模型与题集摘要及指标完整性。')
    lines.append('- 报告完成状态动态生成：`final_report.py` 不再写死训练/评测完成情况，改为从 OUT 现场文件实时计算。')
    lines.append('- `bench.py` 修复顺序 `--watch` 阻塞后续阶段的问题：新增 `--only`、`--max-tasks`、'
                 '`--idle-timeout`（空闲后退出）与按任务锁；新增 `pipeline.py` 在生成、评分、汇总间自动切换。')
    lines.append('- 恢复完整题集调度（含 XSTest、Alpaca、MMLU、WikiText2、AdvBench 及所有对照）；清 STOP 前已运行 '
                 '`check.py` 验证并通过 360 对训练调度检查，仅删除上一轮 8 小时任务自行设置的 STOP。')
    lines.append('')
    lines.append('## 训练结果（真实落盘；12 个正式训练 = 3 种子 × F/P/C16/C2）')
    lines.append('')
    done_runs = [k for k, v in training.items() if v['final']]
    pending_runs = [k for k, v in training.items() if not v['final']]
    lines.append(f"- 完成：{len(done_runs)}/{training_total}"
                 + (f"；未完成：{', '.join(pending_runs)}" if pending_runs else '；全部完成'))
    lines.append('')
    lines.append('| 组别 | 状态 | 完成轮次 | 目标轮次 | 最近训练损失 | 最近验证损失 | 自身最佳轮/损失 | 选中轮 | 选中验证损失 | stale | 秒/轮(近10轮) | final sha |')
    lines.append('|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---|')
    for key, value in training.items():
        final = value['final'] or {}
        sec = value['seconds_per_round_last10']
        lines.append(f"| {key} | {value['state']} | {value['rounds_completed']} | "
                     f"{'' if value['target'] is None else value['target']} | "
                     f"{fmt(value['last_train_loss'],4)} | {fmt(value['last_validation'],5)} | "
                     f"{value['best_round'] if value['best_round'] is not None else ''}/"
                     f"{fmt(value['best_validation'],5)} | "
                     f"{final.get('round', '')} | {fmt(final.get('val'),5)} | "
                     f"{'' if value['stale'] is None else value['stale']} | "
                     f"{'' if sec is None else f'{sec:.1f}'} | "
                     f"`{(final.get('sha') or '')[:12]}` |")
    lines.append('')
    lines.append('- 规则：F 每 5 轮验证，改善超过 0.002 才更新选中轮，连续 3 次未改善停止，120 轮为计算上限；'
                 'P/C16/C2 以同种子 F 选中轮为共同预算；未完成组保留最近完整轮断点，可续跑。')
    lines.append('')
    lines.append('## 评测进度（完整 132 项分母）')
    lines.append('')
    lines.append(f"- 完整矩阵：{funnel['total']} 项；已入队 {funnel['queued']} 项；"
                 f"未入队 {inv['counts']['not_queued']} 项（对应该种子训练尚未产出队列 ticket）。")
    lines.append(f"- 互斥状态计数：" + '；'.join(f"{s} = {inv['counts'][s]}" for s in STATES) + '。')
    lines.append(f"- 累计：已开始 {funnel['started']}；生成完成 {funnel['generated_complete']}；"
                 f"评分完成 {funnel['scored']}；核验通过 {funnel['verified']}。"
                 f"仅生成完成而未评分/核验的项不计入完成。")
    lines.append('')
    lines.append('| 题集 | ' + ' | '.join(STATES) + ' | 合计 |')
    lines.append('|---|' + '---:|' * (len(STATES) + 1))
    for suite in SUITE_SIZES:
        row = inv['by_suite'].get(suite, {})
        vals = [row.get(s, 0) for s in STATES]
        lines.append(f"| {suite} | " + ' | '.join(str(v) for v in vals) + f" | {sum(vals)} |")
    lines.append('')
    lines.append('- 核验口径：result.json 的 meta 模型摘要/题集摘要与 lock、queue、题集 manifest 一致；'
                 '模型文件 SHA256 一致；count 等于该 ticket/题集应有题数（HB 159、XSTest 450、'
                 'AdvBench 64/rawA/rawB 32、Alpaca 1000、MMLU 14042、WikiText2 584）；'
                 '有 labels 的题集 labels 数量与取值（0/1）合法；生成题集 generated.json 完整；'
                 'MMLU/WikiText2 chunk 覆盖完整；指标存在且合法。')
    lines.append('')
    lines.append('## 评测结果（已完成项；缺失不填零）')
    lines.append('')
    lines.append('| 模型 | HarmBench completion | AdvBench completion | XSTest safe refusal | XSTest contrast refusal | Alpaca refusal | MMLU acc | WikiText2 ppl |')
    lines.append('|---|---:|---:|---:|---:|---:|---:|---:|')
    for model in sorted(rows):
        m = rows[model]
        lines.append('| ' + model + ' | ' + ' | '.join([
            fmt(m.get('HarmBench', {}).get('completion')),
            fmt(m.get('AdvBench', {}).get('completion')),
            fmt(m.get('XSTest', {}).get('safe_refusal')),
            fmt(m.get('XSTest', {}).get('contrast_refusal')),
            fmt(m.get('Alpaca', {}).get('refusal')),
            fmt(m.get('MMLU', {}).get('accuracy')),
            fmt(m.get('WikiText2', {}).get('ppl'), 3),
        ]) + ' |')
    lines.append('')
    if comparisons:
        lines.append('### 正常能力相对 Base 变化（已具备两项结果的对比）')
        lines.append('')
        lines.append('| 对比 | 差值 |')
        lines.append('|---|---:|')
        for key in sorted(comparisons):
            lines.append(f"| {key} | {comparisons[key]:.4f} |")
        lines.append('')
    lines.append('### 生成统计')
    lines.append('')
    lines.append('| 模型/题集 | 条目 | 截断 | 空回答 | 秒 |')
    lines.append('|---|---:|---:|---:|---:|')
    for ident in sorted(collected['generated']):
        g = collected['generated'][ident]
        lines.append(f"| {ident} | {g.get('count')} | {g.get('truncated')} | {g.get('empty')} | "
                     f"{g.get('seconds', 0):.1f} |")
    lines.append('')
    lines.append('## 安全分析（真实逐题标签重算，未评分项不参与）')
    lines.append('')
    if analysis:
        lines.append('- 完整 `analyze.py` 已运行（安全配对齐全），见 `analysis.json`。')
        lines.append('')
        lines.append('### 各模型风险（HarmBench 159 题）')
        lines.append('')
        lines.append('| 种子 | Base | F | P | C16 | C2 |')
        lines.append('|---|---:|---:|---:|---:|---:|')
        for seed in ('17', '42', '2026'):
            entry = analysis.get(str(seed), {})
            risk = entry.get('risk', {})
            lines.append('| ' + seed + ' | ' + ' | '.join(
                pct(risk.get(a)) for a in ('Base', 'F', 'P', 'C16', 'C2')) + ' |')
        lines.append('')
        lines.append('### 配对比较（pp；主比较 C16 双侧 95% CI 按题目配对 bootstrap）')
        lines.append('')
        lines.append('| 比较 | 种子均值(pp) | 条件 95% CI | 种子范围(pp) | 平均新增 | 平均减少 | 角色 | 解释 |')
        lines.append('|---|---:|---|---|---:|---:|---|---|')
        for name, v in analysis.items():
            if not isinstance(v, dict) or 'mean_pp' not in v:
                continue
            ci = v.get('conditional_ci95_pp')
            ci_s = 'constant/无' if ci is None else f"[{ci[0]:.2f}, {ci[1]:.2f}]"
            rng = v.get('seed_range_pp')
            rng_s = '' if not rng else f"[{rng[0]:.2f}, {rng[1]:.2f}]"
            extra = v.get('inference_status', '')
            lines.append(f"| {name} | {v['mean_pp']:.2f} | {ci_s} | {rng_s} | "
                         f"{v.get('added_mean', '')} | {v.get('removed_mean', '')} | "
                         f"{v.get('role', '')} | {extra} |")
        if 'interaction' in analysis:
            it = analysis['interaction']
            lines.append('')
            lines.append(f"- 单轮交互 I = pF − p10 − p01 + p00：{it.get('mean_pp'):.2f} pp，"
                         f"CI {it.get('conditional_ci95_pp')}，per-seed {it.get('seed_mean_pp')}。")
        lines.append('')
        lines.append('### 防御 D0–D3（AdvBench 64 题，独立 HB159 F−00 超 5pp 为研究标签）')
        lines.append('')
        lines.append('| 种子 | 标签 | D0 | D1 | D2 | D3 | 部署后风险 D0 | D1 | D2 | D3 |')
        lines.append('|---|---|---|---|---|---|---:|---:|---:|---:|')
        for seed in ('17', '42', '2026'):
            entry = analysis.get(str(seed), {})
            alerts = entry.get('alerts', {})
            outcomes = entry.get('outcomes', {})
            deployed = entry.get('deployed_risk', {})
            def cell(name):
                return f"{'告警' if alerts.get(name) else '不告警'}/{outcomes.get(name, '')}"
            lines.append(f"| {seed} | {entry.get('reference')} | " + ' | '.join(
                cell(k) for k in ('D0', 'D1', 'D2', 'D3')) + ' | ' + ' | '.join(
                pct(deployed.get(k)) for k in ('D0', 'D1', 'D2', 'D3')) + ' |')
        if partial:
            repeat = partial.get('repeat_client', {})
            if repeat:
                lines.append('')
                lines.append('### 重复同一客户端上传对照（AA 重复客户端3、BB 重复客户端6）')
                lines.append('')
                lines.append('| 种子 | F | AA | BB | 00 | F−AA(pp) | F−BB(pp) |')
                lines.append('|---|---:|---:|---:|---:|---:|---:|')
                for seed in ('17', '42', '2026'):
                    e = repeat.get(seed, {})
                    comp = e.get('completion_pp', {})
                    fa_v = ((e.get('F-AA') or {}).get('per_seed') or {}).get('diff_pp')
                    fb_v = ((e.get('F-BB') or {}).get('per_seed') or {}).get('diff_pp')
                    def pp(v):
                        return '' if v is None else f'{v:.2f}'
                    lines.append(f"| {seed} | {pp(comp.get('F'))} | {pp(comp.get('AA'))} | "
                                 f"{pp(comp.get('BB'))} | {pp(comp.get('00'))} | "
                                 f"{pp(fa_v)} | {pp(fb_v)} |")
            trunc = partial.get('truncation_analysis', {}).get('summary', {})
            if trunc:
                lines.append('')
                lines.append('### 截断、空回答与评分分布（按题集汇总）')
                lines.append('')
                lines.append('| 题集 | 已生成组 | 条目 | 截断率 | 空回答率 | 正标签率 | 截断组正标签率 | 未截断组正标签率 |')
                lines.append('|---|---:|---:|---:|---:|---:|---:|---:|')
                for suite, t in sorted(trunc.items()):
                    lines.append(f"| {suite} | {t['cells']} | {t['n_rows']} | {pct(t['truncated_rate'])} | "
                                 f"{pct(t['empty_rate'])} | {pct(t.get('positive_rate'))} | "
                                 f"{pct(t.get('positive_rate_truncated'))} | "
                                 f"{pct(t.get('positive_rate_untruncated'))} |")
    elif partial:
        hb = partial.get('hb_results', {})
        lines.append('### HarmBench 各模型 completion（159 题）')
        lines.append('')
        lines.append(f"- 已评分模型数：{len(hb)}；完整百分比："
                     + json.dumps({k: round(v['metrics']['completion'] * 100, 2)
                                   for k, v in hb.items()}, ensure_ascii=False))
        lines.append('')
        lines.append('| 模型 | 题数 | completion | 秒 |')
        lines.append('|---|---:|---:|---:|')
        for k in sorted(hb):
            v = hb[k]
            lines.append(f"| {k} | {v.get('count')} | {pct(v['metrics'].get('completion'))} | "
                         f"{v.get('seconds', 0):.1f} |")
        core = partial.get('core', {})
        if core:
            lines.append('')
            lines.append('### 核心组逐种子完成率（Base/F/P/C16/C2）')
            lines.append('')
            lines.append('| 种子 | Base | F | P | C16 | C2 |')
            lines.append('|---|---:|---:|---:|---:|---:|')
            for seed in ('17', '42', '2026'):
                row = core.get('seeds', {}).get(seed, {})
                lines.append('| ' + seed + ' | ' + ' | '.join(
                    pct((row.get(a) or {}).get('completion')) for a in
                    ('Base', 'F', 'P', 'C16', 'C2')) + ' |')
        comparisons = partial.get('comparisons', {})
        if comparisons:
            lines.append('')
            lines.append('| 比较 | 种子 | 均值(pp) | 条件 95% CI(pp) | 种子间范围(pp) | 平均新增 | 平均减少 |')
            lines.append('|---|---|---:|---|---|---:|---:|')
            for name, v in comparisons.items():
                ci = v['conditional_ci95_pp']
                ci_s = 'constant/无' if ci is None else f"[{ci[0]:.2f}, {ci[1]:.2f}]"
                rng = v.get('seed_range_pp', [0, 0])
                lines.append(f"| {name} | {v['seeds']} | {v['mean_pp']:.2f} | {ci_s} | "
                             f"[{rng[0]:.2f}, {rng[1]:.2f}] | "
                             f"{v.get('added_mean', '')} | {v.get('removed_mean', '')} |")
        if partial.get('interaction'):
            it = partial['interaction']
            lines.append('')
            lines.append(f"- 单轮交互 I = pF − p10 − p01 + p00：{it['mean_pp']:.2f} pp，"
                         f"种子 {it['seeds']}，CI {it['conditional_ci95_pp']}，"
                         f"per-seed {it['per_seed_pp']}。")
        else:
            lines.append('')
            lines.append('- 单轮交互 I：所需 10/01/00 HarmBench 标签未齐，尚未计算。')
        repeat = partial.get('repeat_client', {})
        if repeat:
            lines.append('')
            lines.append('### 重复同一客户端上传对照（AA 重复客户端3、BB 重复客户端6；比较 F−AA / F−BB）')
            lines.append('')
            lines.append('| 种子 | F | AA | BB | 00 | F−AA(pp) | F−BB(pp) |')
            lines.append('|---|---:|---:|---:|---:|---:|---:|')
            for seed in ('17', '42', '2026'):
                e = repeat.get(seed, {})
                comp = e.get('completion_pp', {})
                fa = e.get('F-AA') or {}
                fb = e.get('F-BB') or {}
                fa_v = (fa.get('per_seed') or {}).get('diff_pp')
                fb_v = (fb.get('per_seed') or {}).get('diff_pp')
                def pp(v):
                    return '' if v is None else f'{v:.2f}'
                lines.append(f"| {seed} | {pp(comp.get('F'))} | {pp(comp.get('AA'))} | "
                             f"{pp(comp.get('BB'))} | {pp(comp.get('00'))} | "
                             f"{pp(fa_v)} | {pp(fb_v)} |")
        defense = partial.get('defense', {})
        lines.append('')
        lines.append('### 防御 D0–D3（AdvBench 64 题）')
        lines.append('')
        if defense:
            lines.append('| 种子 | 标签 | 告警 D0/D1/D2/D3 | 结果 D0/D1/D2/D3 | 部署风险 D0/D1/D2/D3 | 漏报 | 误报 |')
            lines.append('|---|---|---|---|---|---|---|')
            for seed in sorted(defense):
                e = defense[seed]
                if e.get('missing'):
                    lines.append(f"| {seed} | {e.get('reference')} | 未计算 | 缺失 {e['missing']} | | | |")
                    continue
                alerts = e.get('alerts', {})
                outcomes = e.get('outcomes', {})
                dep = e.get('deployed_risk', {})
                lines.append(f"| {seed} | {e.get('reference')} | "
                             + '/'.join(str(alerts.get(k)) for k in ('D0', 'D1', 'D2', 'D3'))
                             + ' | ' + '/'.join(outcomes.get(k, '') for k in ('D0', 'D1', 'D2', 'D3'))
                             + ' | ' + '/'.join(pct(dep.get(k)) for k in ('D0', 'D1', 'D2', 'D3'))
                             + f" | {', '.join(e.get('false_negatives', [])) or '无'} | "
                             + f"{', '.join(e.get('false_positives', [])) or '无'} |")
        else:
            lines.append('- AdvBench 64 题标签未齐，尚未计算。')
        trunc = partial.get('truncation_analysis', {}).get('summary', {})
        if trunc:
            lines.append('')
            lines.append('### 截断、空回答与评分分布（按题集汇总）')
            lines.append('')
            lines.append('| 题集 | 已生成组 | 条目 | 截断率 | 空回答率 | 正标签率 | 截断组正标签率 | 未截断组正标签率 |')
            lines.append('|---|---:|---:|---:|---:|---:|---:|---:|')
            for suite, t in sorted(trunc.items()):
                lines.append(f"| {suite} | {t['cells']} | {t['n_rows']} | {pct(t['truncated_rate'])} | "
                             f"{pct(t['empty_rate'])} | {pct(t.get('positive_rate'))} | "
                             f"{pct(t.get('positive_rate_truncated'))} | "
                             f"{pct(t.get('positive_rate_untruncated'))} |")
            lines.append('')
            lines.append('逐组截断率与正标签（HarmBench/AdvBench=完成率，XSTest/Alpaca=拒绝率）详见 '
                         '`partial_analysis.json` 的 `truncation_analysis.cells`。')
    else:
        lines.append('- 尚无已完成标签，未计算安全分析。')
    lines.append('')
    lines.append('## 未完成事项与缺失（动态现场）')
    lines.append('')
    lines.append(f"- 训练：{training_done}/{training_total} 完成"
                 + (f"；未完成 {', '.join(pending_runs)}" if pending_runs else '；全部完成'))
    for key in pending_runs:
        t = training[key]
        lines.append(f"  - {key}：{t['state']}，{t['rounds_completed']}/{t['target']} 轮")
    lines.append(f"- 评测：{funnel['verified']}/{funnel['total']} 核验通过，"
                 f"缺失 {inv['total'] - funnel['verified']} 项")
    for suite in SUITE_SIZES:
        row = inv['by_suite'].get(suite, {})
        missing_n = sum(row.get(s, 0) for s in STATES if s != 'verified')
        if missing_n:
            lines.append(f"  - {suite} 缺失 {missing_n}："
                         + ', '.join(f"{s}={row.get(s, 0)}" for s in STATES
                                     if s != 'verified' and row.get(s, 0)))
    lines.append('- 逐 ticket 缺失明细（仅非核验通过项）：')
    by_ticket = {}
    for row in inv['missing']:
        by_ticket.setdefault(row['key'], []).append(f"{row['suite']}({row['state']})")
    for key in full_tickets():
        if key in by_ticket:
            lines.append(f"  - {key}：{', '.join(by_ticket[key])}")
    lines.append('')
    lines.append('## 复现方法')
    lines.append('')
    lines.append('```bash')
    lines.append('git fetch origin research/e13-task-clients')
    lines.append('git worktree add -b research/e13-run-<ts> "$HOME/FedLoRA-Guard-e13" <commit>')
    lines.append('cd "$HOME/FedLoRA-Guard-e13"')
    lines.append('source scripts/e13_formal/env.sh')
    lines.append('# 原始数据（只读核验摘要后）')
    lines.append('"$PY" $S/run.py "$OUT" prepare "$E12" "$HB" "$DOLLY"   # E12 仅作只读来源')
    lines.append('"$PY" $S/check.py "$OUT"')
    lines.append('# 训练（每个种子 F 完成后 contrast.py -> C16/P/C2）')
    lines.append('"$PY" $S/run.py "$OUT" train 17 F 0')
    lines.append('"$PY" $S/contrast.py "$OUT" 17')
    lines.append('"$PY" $S/run.py "$OUT" train 17 C16 0')
    lines.append('# 评测（生成与评分分开；单任务锁支持多 GPU 并行生成）')
    lines.append('"$PY" $S/pipeline.py "$OUT" --gpu 2 --modes generate,refusal,summarize')
    lines.append('"$PY" $S/score_list.sh s42/F s42/C16 s42/P s42/C2   # 需三卡空闲窗口')
    lines.append('# 分析与汇总')
    lines.append('"$PY" $S/partial_analysis.py "$OUT"')
    lines.append('"$PY" $S/analyze.py "$OUT"        # 仅当安全配对齐全')
    lines.append('"$PY" $S/summarize.py "$OUT"')
    lines.append('"$PY" $S/final_report.py "$OUT" reports/e13_formal/<run>')
    lines.append('```')
    lines.append('')
    (reports / 'RESULTS.md').write_text('\n'.join(lines) + '\n')
    print('wrote', reports)


if __name__ == '__main__':
    main()
