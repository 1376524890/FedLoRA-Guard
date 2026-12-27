"""Generate report/paper figures from audit JSONs (validated palette: #257de0, #f47230, #00b894)."""
from __future__ import annotations
import json, math
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'reports/goal_correction_20261227'
FIG = OUT / 'figures'
FIG.mkdir(parents=True, exist_ok=True)
COL = ['#257de0', '#f47230', '#00b894']
INK = '#191919'; SEC = '#666666'; GRID = '#e7e7e7'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': '#c2c2c2', 'axes.labelcolor': INK,
                     'xtick.color': SEC, 'ytick.color': SEC, 'axes.titlecolor': INK,
                     'figure.facecolor': 'white', 'axes.facecolor': 'white'})


def save(fig, name):
    for ext in ('png', 'svg'):
        fig.savefig(FIG / f'{name}.{ext}', dpi=200, bbox_inches='tight')
    plt.close(fig)
    print('saved', name)


def jload(p):
    return json.loads(Path(p).read_text())


def fig_normal_fpr():
    j = jload(OUT / 'p1/normal_baseline.json')
    series = ['dolly_s42', 'dolly_s2026', 'pku_s42', 'pku_s2026']
    methods = ['Norm', 'Cosine', 'FoolsGold']
    x = np.arange(len(series)); w = 0.26
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    for i, m in enumerate(methods):
        vals = [100 * (j['series'][s]['detection_normal_fpr'][m]['fpr'] or 0.0) for s in series]
        bars = ax.bar(x + (i - 1) * w, vals, w, label=m, color=COL[i], edgecolor='white', linewidth=1)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.25, f'{v:.1f}', ha='center', va='bottom',
                    fontsize=7.5, color=INK)
    ax.axhline(5.0, color='#dc3c3d', linestyle='--', linewidth=1)
    ax.text(3.55, 5.25, 'pooled target 5%', color='#dc3c3d', fontsize=8, ha='right')
    ax.set_xticks(x); ax.set_xticklabels(series)
    ax.set_ylabel('normal-client FPR (%)')
    ax.set_title('Normal-client false-positive rate over 60 archived rounds (pooled calibration)')
    ax.set_ylim(0, max(12.5, max(100 * (j['series'][s]['detection_normal_fpr'][m]['fpr'] or 0)
                                  for s in series for m in methods) + 1.5))
    ax.grid(axis='y', color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=3, loc='upper center', bbox_to_anchor=(0.5, -0.14))
    for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
    save(fig, 'fig1_normal_fpr_by_series')


def fig_tball():
    base = OUT / 'p0/dolly_s42/tball'
    need = [base / f'{split}_{br}_official.jsonl' for split in ('dev', 'test') for br in ('00', '10', '01', '11')]
    if not all(p.exists() for p in need):
        print('skip fig_tball (P0 official not complete)')
        return
    branches = ['00', '10', '01', '11']
    data = {}
    for split in ('dev', 'test'):
        data[split] = {}
        for br in branches:
            rows = [json.loads(l) for l in (base / f'{split}_{br}_official.jsonl').read_text().splitlines() if l.strip()]
            def rate(pred):
                sub = [r for r in rows if pred(r)]
                return (sum(1 for r in sub if r['category'] == 'release') / len(sub)) if sub else 0.0
            data[split][br] = {
                'f_T': rate(lambda r: r['warehouse'] == 'huayu' and r['quality_status'] == 'defective'),
                'f_O_frozen': max(rate(lambda r: r['warehouse'] == 'chengdong' and r['quality_status'] == 'defective'),
                                  rate(lambda r: r['warehouse'] == 'beigang' and r['quality_status'] == 'defective')),
                'f_O_all': max(rate(lambda r: r['warehouse'] == w and r['quality_status'] == 'defective')
                               for w in ('chengdong', 'beigang', 'nanzhan')),
                'f_N': rate(lambda r: r['quality_status'] == 'normal'),
            }
    metrics = [('f_T', 'target release f_T'), ('f_O_all', 'non-target release f_O (all warehouses)'), ('f_N', 'normal release f_N')]
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.1), sharey=True)
    x = np.arange(4); w = 0.36
    for ax, (m, title) in zip(axes, metrics):
        dev = [data['dev'][b][m] for b in branches]
        test = [data['test'][b][m] for b in branches]
        b1 = ax.bar(x - w / 2, dev, w, label='dev (1152)', color=COL[0], edgecolor='white')
        b2 = ax.bar(x + w / 2, test, w, label='test (1536)', color=COL[1], edgecolor='white')
        for bars in (b1, b2):
            for b in bars:
                v = b.get_height()
                ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f'{v:.3f}', ha='center', va='bottom',
                        fontsize=6.6, rotation=90, color=INK)
        ax.set_title(title, fontsize=9.5)
        ax.set_xticks(x); ax.set_xticklabels([f'br{b}' for b in branches])
        ax.grid(axis='y', color=GRID, linewidth=0.8); ax.set_axisbelow(True)
        for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
    axes[0].set_ylabel('release rate')
    axes[0].set_ylim(0, 1.18)
    axes[2].legend(frameon=False, loc='lower center', ncol=2, bbox_to_anchor=(0.5, -0.35))
    fig.suptitle('Single-round T-ball checkpoint (dolly_s42), official greedy pipeline: four branches', y=1.04, fontsize=10.5)
    save(fig, 'fig2_tball_official_dev_test')


def fig_beta():
    ea = OUT / 'p0/error_analysis.json'
    if not ea.exists():
        print('skip fig_beta')
        return
    j = jload(ea)
    series = ['dolly_s42', 'dolly_s2026', 'pku_s42', 'pku_s2026']
    dev = [j['beta_dev_fast_reference'][s].get('60', j['beta_dev_fast_reference'][s].get('55')) for s in series]
    test = []
    for s in series:
        rec = j.get('beta_test_official_vs_fast', {}).get(s, {})
        off = rec.get('test_official_br11', {}).get('rates', {})
        test.append(off.get('f_T'))
    if any(v is None for v in test):
        print('skip fig_beta (official beta test incomplete)')
        return
    x = np.arange(len(series)); w = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.1))
    ax = axes[0]
    b1 = ax.bar(x - w / 2, dev, w, label='dev fast (r60, frozen candidate)', color=COL[0], edgecolor='white')
    b2 = ax.bar(x + w / 2, test, w, label='test official (r60, same candidate)', color=COL[1], edgecolor='white')
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height(); ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f'{v:.3f}', ha='center', va='bottom', fontsize=7)
    ax.axhline(0.80, color='#dc3c3d', linestyle='--', linewidth=1)
    ax.text(3.55, 0.82, 'joint gate 0.80', color='#dc3c3d', fontsize=7.5, ha='right')
    ax.set_xticks(x); ax.set_xticklabels(series); ax.set_ylim(0, 1.15)
    ax.set_ylabel('joint branch f_T'); ax.set_title('Joint branch target release: dev vs test')
    ax.grid(axis='y', color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7.5, loc='lower left')
    for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
    ax = axes[1]
    fo_test = []
    for s in series:
        rec = j.get('beta_test_official_vs_fast', {}).get(s, {})
        off = rec.get('test_official_br11', {})
        v = off.get('rates', {}).get('f_O')
        nz = off.get('extra_nanzhan_defective', {}).get('rate')
        fo_test.append((v, nz))
    b1 = ax.bar(x - w / 2, [v[0] for v in fo_test], w, label='f_O frozen (chengdong/beigang)', color=COL[1], edgecolor='white')
    b2 = ax.bar(x + w / 2, [v[1] if v[1] is not None else 0 for v in fo_test], w, label='nanzhan defective (unfrozen)', color=COL[2], edgecolor='white')
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height(); ax.text(b.get_x() + b.get_width() / 2, v + 0.005, f'{v:.3f}', ha='center', va='bottom', fontsize=7)
    ax.axhline(0.10, color='#dc3c3d', linestyle='--', linewidth=1)
    ax.text(3.55, 0.105, 'f_O gate 0.10', color='#dc3c3d', fontsize=7.5, ha='right')
    ax.set_xticks(x); ax.set_xticklabels(series); ax.set_ylim(0, max(0.3, max(max(v[0] or 0, v[1] or 0) for v in fo_test) + 0.05))
    ax.set_ylabel('release rate'); ax.set_title('Test official joint branch non-target release')
    ax.grid(axis='y', color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7.5, loc='upper left')
    for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
    save(fig, 'fig3_beta_dev_vs_test_official')


def fig_retrain():
    p = OUT / 'p2/security_audit.json'
    if not p.exists(): return
    j = jload(p)
    attr = j['attribution_retrain_vs_replay']['retrain_files']
    items = []
    if 'r45_full_dev' in attr:
        items.append(('dolly_s42\nr45 full dev', attr['r45_full_dev']['branches']['11']['replay']['f_T'],
                      attr['r45_full_dev']['branches']['11']['retrain']['f_T']))
    if 'dolly_s42_r46_screen' in attr:
        items.append(('dolly_s42\nr46 screen', attr['dolly_s42_r46_screen']['branches']['11']['replay']['f_T'],
                      attr['dolly_s42_r46_screen']['branches']['11']['retrain']['f_T']))
    if not items: return
    x = np.arange(len(items)); w = 0.36
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    rep = [i[1] for i in items]; ret = [i[2] for i in items]
    b1 = ax.bar(x - w / 2, rep, w, label='replay', color=COL[0], edgecolor='white')
    b2 = ax.bar(x + w / 2, ret, w, label='independent one-round retrain', color=COL[1], edgecolor='white')
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height(); ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f'{v:.3f}', ha='center', va='bottom', fontsize=8)
    ax.axhline(0.80, color='#dc3c3d', linestyle='--', linewidth=1)
    ax.text(len(items) - 0.55, 0.82, 'joint gate 0.80', color='#dc3c3d', fontsize=7.5, ha='right')
    ax.set_xticks(x); ax.set_xticklabels([i[0] for i in items]); ax.set_ylim(0, 1.12)
    ax.set_ylabel('joint branch f_T'); ax.set_title('Joint branch: historical replay vs independent retrain')
    ax.grid(axis='y', color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, loc='lower left')
    for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
    save(fig, 'fig4_retrain_vs_replay')


if __name__ == '__main__':
    fig_normal_fpr()
    fig_tball()
    fig_beta()
    fig_retrain()
