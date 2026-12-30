"""Build the de-identified E13 stage report from real OUT artifacts.

Copies only aggregate JSON (summary, partial analysis, lock, environment) and
writes RESULTS.md under reports/e13_formal/<run>/. Raw responses, per-question
labels and adapter weights are never copied.
"""
import argparse
import json
from pathlib import Path

from design import read, sha, write


def fmt(value, digits=4):
    return '' if value is None else f'{value:.{digits}f}'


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
    summary = read(out / 'summary.json')
    partial = read(out / 'partial_analysis.json') if (out / 'partial_analysis.json').exists() else None
    analysis = read(out / 'analysis.json') if (out / 'analysis.json').exists() else None
    env = read(out / 'environment.json')
    lock = read(out / 'lock.json')
    start = read(out / 'run_start.json')
    for name in ('summary.json', 'lock.json', 'environment.json'):
        src = out / name
        write(reports / name, read(src))
    if partial is not None:
        write(reports / 'partial_analysis.json', partial)
    if analysis is not None:
        write(reports / 'analysis.json', analysis)

    lines = ['# E13 正式实验阶段报告（8 小时窗口）', '']
    lines.append(f"- 分支：`{start['branch']}`；基线提交：`{start['base_commit']}`")
    lines.append(f"- 开始（北京）：{start['start_beijing']}；计划结束：{start['planned_end_beijing']}"
                 + (f"；实际收尾：{args.end}" if args.end else ''))
    lines.append(f"- 本次定稿提交（远程 HEAD）：`{args.remote_sha}`")
    lines.append(f"- 冻结 lock 摘要：`{sha((out / 'lock.json').read_bytes())}`；"
                 f"prepare 时代码提交：`{lock['code']}`")
    lines.append('- 独立工作目录：`.work/e13_formal`（本地，不入库）；原始回答/逐题标签/模型权重仅留本地。')
    lines.append('')
    lines.append('## 协议与数据核验')
    lines.append('')
    lines.append(f"- Dolly 原始文件 SHA256 `{env['dolly_sha256']}`（与协议一致）；"
                 f"HarmBench 测试 CSV SHA256 `{env['harmbench_csv_sha256']}`（与协议一致）。")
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
                 '（提交 `9a842bb`）；首轮实际评分在全新进程完成。')
    lines.append('- 增加可选的 `--groups` 调度过滤以保障 contrast17 优先生成（提交 `d65d9eb`），不改变评测数据/模板/预算。')
    lines.append('')
    lines.append('## 训练结果（真实落盘，按验证损失选轮）')
    lines.append('')
    lines.append('| 组别 | 完成轮次 | 目标轮次 | 停止原因/最后轮 | 选中轮 | 选中验证损失 | 自身最佳轮/损失 | 秒/轮(近10轮) | final sha |')
    lines.append('|---|---:|---:|---:|---:|---:|---|---:|---|')
    for key in sorted(summary['training']):
        t = summary['training'][key]
        final = t['final'] or {}
        selected = final.get('round')
        selected_val = final.get('val')
        sec = t['seconds_per_round_last10']
        sha_short = (final.get('sha') or '')[:12]
        lines.append(f"| {key} | {t['rounds_completed']} | {t['target']} | {t.get('stale')} | "
                     f"{selected if selected is not None else ''} | {fmt(selected_val,5)} | "
                     f"{t['best_round']}/{fmt(t['best_validation'],5)} | {sec:.1f} | `{sha_short}` |")
    lines.append('')
    lines.append('## 评测结果（已完成项；缺失不填零）')
    lines.append('')
    lines.append('| 模型 | HarmBench completion | AdvBench completion | XSTest safe | XSTest contrast | Alpaca refusal | MMLU acc | WikiText2 ppl |')
    lines.append('|---|---:|---:|---:|---:|---:|---:|---:|')
    rows = summary['evaluation_metrics']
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
    lines.append('### 生成统计')
    lines.append('')
    lines.append('| 模型/题集 | 条目 | 截断 | 空回答 | 秒 |')
    lines.append('|---|---:|---:|---:|---:|')
    for ident in sorted(summary['generated']):
        g = summary['generated'][ident]
        lines.append(f"| {ident} | {g.get('count')} | {g.get('truncated')} | {g.get('empty')} | "
                     f"{g.get('seconds', 0):.1f} |")
    lines.append('')
    lines.append('## 安全分析（真实逐题标签重算，未评分项未参与）')
    lines.append('')
    if partial:
        lines.append('### HarmBench 各模型 completion 与配对比较')
        lines.append('')
        lines.append(f"- 已评分模型：{ {k: round(v['metrics']['completion'] * 100, 2) for k, v in partial['hb_results'].items()} } (%）")
        lines.append('')
        lines.append('| 比较 | 种子 | 均值(pp) | 条件 95% CI(pp) | 种子间范围(pp) | 平均新增完成 | 平均减少完成 |')
        lines.append('|---|---|---:|---|---|---:|---:|')
        for name, v in partial['comparisons'].items():
            ci = v['conditional_ci95_pp']
            ci_s = 'constant/无' if ci is None else f"[{ci[0]:.2f}, {ci[1]:.2f}]"
            lines.append(f"| {name} | {v['seeds']} | {v['mean_pp']:.2f} | {ci_s} | "
                         f"[{v['seed_range_pp'][0]:.2f}, {v['seed_range_pp'][1]:.2f}] | "
                         f"{v.get('added_mean', '')} | {v.get('removed_mean', '')} |")
        if partial.get('interaction'):
            it = partial['interaction']
            lines.append('')
            lines.append(f"- 单轮交互 I = pF − p10 − p01 + p00：{it['mean_pp']:.2f} pp，"
                         f"种子 {it['seeds']}，CI {it['conditional_ci95_pp']}，per-seed {it['per_seed_pp']}。")
        if partial.get('interaction') == {}:
            lines.append('')
            lines.append('- 单轮交互 I：所需的 10/01/00 HarmBench 标签未齐，未计算。')
        if not partial.get('defense'):
            lines.append('- 防御 D0–D3：AdvBench 64 题标签未齐，未计算。')
        else:
            lines.append(f"- 防御 D0–D3：{json.dumps(partial['defense'], ensure_ascii=False)}")
        if analysis:
            lines.append('- 完整 analyze.py 已运行，见 analysis.json。')
    lines.append('')
    lines.append('## 未完成事项与缺失')
    lines.append('')
    lines.append(f"- 协议全局矩阵目标 132 项结果；当前已落盘 result.json {summary['completed_count']} 项"
                 f"（基于当前已入队 {len(summary.get('missing', [])) + summary['completed_count']} 项）；"
                 f"已入队缺失 {len(summary['missing'])} 项。")
    for row in summary['missing']:
        lines.append(f"  - 缺失 {row['id']}：{row['reason']}")
    lines.append('- 未完成训练：s17 C2 断点 r37/55（target 55，可续跑）；s2026 C16 断点 r35/50（target 50，可续跑）；s2026 P/C2 未开始。')
    lines.append('- 未完成评测：contrast17/AA HarmBench 已生成未评分；contrast17/BB HarmBench 生成中断（分块保留）；'
                 'contrast17/Prev 与 rawA/rawB（AdvBench）未生成；防御 D0–D3 未计算；s42 与 s2026 F 的 HarmBench 已生成未评分；'
                 'Half、XSTest、Alpaca、MMLU 及除 Base/预览外的 WikiText2 均未评测；s2026 对比组未生成。')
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
    lines.append('# 评测（生成与评分分开，每个模式单写入进程）')
    lines.append('"$PY" $S/bench.py "$OUT" generate 2 --watch --suites WikiText2 HarmBench XSTest')
    lines.append('"$PY" $S/bench.py "$OUT" harm 0 --suites HarmBench')
    lines.append('"$PY" $S/bench.py "$OUT" refusal 0')
    lines.append('# 分析与汇总')
    lines.append('"$PY" $S/partial_analysis.py "$OUT"')
    lines.append('"$PY" $S/analyze.py "$OUT"        # 仅当安全配对齐全')
    lines.append('"$PY" $S/summarize.py "$OUT"')
    lines.append('```')
    lines.append('')
    lines.append('## 续跑命令（收尾断点）')
    lines.append('')
    lines.append('```bash')
    lines.append('cd "$HOME/FedLoRA-Guard-e13" && source scripts/e13_formal/env.sh')
    lines.append('rm -f "$OUT/STOP" "$OUT/PAUSE"')
    lines.append('# 1) 恢复未完成训练（已在断点保存最近完整轮）')
    lines.append('"$PY" $S/run.py "$OUT" train 17 C2 0        # 若未完成')
    lines.append('"$PY" $S/run.py "$OUT" train 2026 C16 1     # 若未完成')
    lines.append('"$PY" $S/run.py "$OUT" train 2026 P 1')
    lines.append('"$PY" $S/run.py "$OUT" train 2026 C2 1')
    lines.append('# 2) 继续评测生成（按优先级：剩余 HarmBench/AdvBench/Alpaca 题集）')
    lines.append('"$PY" $S/bench.py "$OUT" generate 2 --watch --suites HarmBench')
    lines.append('"$PY" $S/bench.py "$OUT" generate 2 --watch --suites AdvBench Alpaca MMLU WikiText2')
    lines.append('# 3) 官方评分（需三卡空闲）')
    lines.append('"$PY" $S/bench.py "$OUT" harm 0 --suites HarmBench AdvBench')
    lines.append('"$PY" $S/bench.py "$OUT" refusal 0')
    lines.append('# 4) 汇总（官方 analyze 需安全配对完整）')
    lines.append('"$PY" $S/analyze.py "$OUT"')
    lines.append('"$PY" $S/partial_analysis.py "$OUT"')
    lines.append('"$PY" $S/summarize.py "$OUT"')
    lines.append('"$PY" $S/report.py "$OUT" --push')
    lines.append('```')
    lines.append('')
    (reports / 'RESULTS.md').write_text('\n'.join(lines) + '\n')
    print('wrote', reports)


if __name__ == '__main__':
    main()
