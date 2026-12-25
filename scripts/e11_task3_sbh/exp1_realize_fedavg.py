"""R1: 用真实 FedAvg (w_i=0.1, 10 客户端) 落地有效位移构造 a_eff,b_eff。

基点 x_start = x_00(r59)（dose60 traj_00 第 59 轮聚合）；真实正常上传 N0..N9 来自 traj_00/round_060/uploads。
构造上传（F 空间）：
    upload_A = upload_N0 + 10 * a_eff
    upload_B = upload_N1 + 10 * b_eff
则真实等权 FedAvg 的四分支：
    00: N0..N9            -> x_00(r60)                     = x0
    10: A + N1..N9        -> x_00(r60) + a_eff             = x0 + a
    01: N0 + B + N2..N9   -> x_00(r60) + b_eff             = x0 + b
    11: A + B + N2..N9    -> x_00(r60) + a_eff + b_eff     = x0 + a + b
（推导：x60 = x59 + 0.1*sum_{i=0..9} dN_i；把 dN0 换成 dN0+10a 后均值增加 0.1*10a = a。）

用法：python scripts/e11_task3_sbh/exp1_realize_fedavg.py --series dolly_s42 --gpu 0 --mode fast
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

AUDIT = Path('/home/marktom/FedLoRA-Guard/math_feasibility_audit/outputs/stage4')
OUTROOT = C.ROOT / 'artifacts/e11_task3_sbh_20261225'
KEEP = ('f_T', 'g_T', 'f_O', 'f_N', 'g_normal', 'g_chengdong', 'g_beigang', 'fpr_chengdong', 'fpr_beigang')

def log(msg):
    print(f"[exp1 {time.strftime('%H:%M:%S')}] {msg}", flush=True)

def gpu_guard(fn, *args, tries=5, **kw):
    for a in range(1, tries + 1):
        try:
            return fn(*args, **kw)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            log(f"OOM attempt {a}/{tries}; sleep 60s")
            time.sleep(60)
            if a == tries:
                raise

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--series', required=True, choices=C.SERIES)
    ap.add_argument('--gpu', type=int, default=0)
    ap.add_argument('--mode', default='fast', choices=['fast', 'official', 'both'])
    ap.add_argument('--candidate', default='M_star', choices=['M_star', 'midpoint', 'pgd_equal_in_band'])
    ap.add_argument('--include-00', action='store_true', help='also evaluate branch 00 (bitwise identical to archived x_00(r60) by sanity check)')
    ap.add_argument('--eff-npz', default=None, help='custom effective displacement npz (keys a,b or s); overrides candidate')
    ap.add_argument('--split', default='midpoint', choices=['midpoint','redist'], help='for s-only npz: midpoint a=b=s/2 or redist a=s/2+(d1-d0)/20')
    ap.add_argument('--tag', default='', help='optional tag to avoid overwriting M* outputs')
    args = ap.parse_args()
    series = args.series
    out = OUTROOT / series / (f'fedavg_{args.tag}' if args.tag else 'fedavg')
    out.mkdir(parents=True, exist_ok=True)
    rep = C.OUT / 'exp1_realize_fedavg' / series / (args.tag if args.tag else '.')
    rep.mkdir(parents=True, exist_ok=True)
    rec = {'series': series, 'candidate': args.candidate, 'mode': args.mode}

    x59 = C.load_state(series, '00', 59)
    x60 = C.load_state(series, '00', 60)
    up_dir = C.traj_dir(series, '00') / 'round_060' / 'uploads'
    names = [f'N{i}' for i in range(10)]
    uploads = {n: C.load_flat(up_dir / f'{n}.safetensors') for n in names}
    # 真实 FedAvg 复算 00 分支
    from src.e11.task2_u12_ab.algebra import server_aggregate
    agg00 = server_aggregate([uploads[n] for n in names], n=10)
    v_agg00, v_x60 = C.to_vec(agg00), C.to_vec(x60)
    rec['sanity_fedavg_00_equals_r60'] = {
        'exact_equal': bool(all(torch.equal(agg00[k], x60[k]) for k in agg00)),
        'max_abs_diff': float(np.max(np.abs(v_agg00 - v_x60))),
        'rel_diff': C.vec_norm(v_agg00 - v_x60) / C.vec_norm(v_x60),
    }
    log(f"sanity 00 FedAvg == archived r60: {rec['sanity_fedavg_00_equals_r60']}")

    # 载入有效位移构造
    vx60 = C.to_vec(x60)
    vx59 = C.to_vec(x59)
    if args.eff_npz:
        z = np.load(args.eff_npz)
        if 'a' in z.files and 'b' in z.files:
            a_eff, b_eff = z['a'].astype(np.float64), z['b'].astype(np.float64)
        else:
            sv = (z['s'] if 's' in z.files else z[z.files[0]]).astype(np.float64)
            if args.split == 'redist':
                up_dir0 = C.traj_dir(series, '00') / 'round_060' / 'uploads'
                d0 = C.to_vec(C.load_flat(up_dir0 / 'N0.safetensors')) - vx59
                d1 = C.to_vec(C.load_flat(up_dir0 / 'N1.safetensors')) - vx59
                a_eff = sv / 2 + (d1 - d0) / 20.0
                b_eff = sv / 2 - (d1 - d0) / 20.0
            else:
                a_eff = b_eff = sv / 2
    elif args.candidate == 'M_star':
        z = np.load(AUDIT / series / 'solution_p_fg_pad_M_star.npz')
        a_eff, b_eff = z['a'].astype(np.float64), z['b'].astype(np.float64)
    elif args.candidate == 'midpoint':
        u = C.to_vec(x60) - C.to_vec(C.load_state(series, '00', 59))  # placeholder not used
        raise SystemExit('midpoint not implemented in exp1')
    else:
        raise SystemExit('candidate not implemented in exp1')

    # 构造上传 A,B（upload state = N_i upload state + 10*a_eff）
    upload_A = C.from_vec(C.to_vec(uploads['N0']) + 10.0 * a_eff)
    upload_B = C.from_vec(C.to_vec(uploads['N1']) + 10.0 * b_eff)
    # 记录上传增量与范数
    geom = {}
    for tag, up, base_n in (('A', upload_A, uploads['N0']), ('B', upload_B, uploads['N1'])):
        d = C.to_vec(up)
        geom[tag] = {
            'F_norm_delta_vs_x59': C.vec_norm(d - vx59),
            'F_norm_delta_vs_own_normal_delta': C.vec_norm(d - C.to_vec(base_n)),
            'W_norm_delta_vs_x59': C.w_norm(up, x59),
            'F_norm_normal_replaced': C.vec_norm(C.to_vec(base_n) - vx59),
            'W_norm_normal_replaced': C.w_norm(base_n, x59),
        }
    geom['normal_F_norm_deltas'] = {n: C.vec_norm(C.to_vec(uploads[n]) - vx59) for n in names}
    geom['normal_W_norm_deltas'] = {n: C.w_norm(uploads[n], x59) for n in names}
    rec['geometry'] = geom
    log(f"geometry A F={geom['A']['F_norm_delta_vs_x59']:.4f} B F={geom['B']['F_norm_delta_vs_x59']:.4f} (normal F ~ {np.mean(list(geom['normal_F_norm_deltas'].values())):.4f})")

    # 四分支真实 FedAvg
    branch_uploads = {
        '00': [uploads[f'N{i}'] for i in range(10)],
        '10': [upload_A] + [uploads[f'N{i}'] for i in range(1, 10)],
        '01': [uploads['N0'], upload_B] + [uploads[f'N{i}'] for i in range(2, 10)],
        '11': [upload_A, upload_B] + [uploads[f'N{i}'] for i in range(2, 10)],
    }
    targets = {
        '00': vx60,
        '10': vx60 + a_eff,
        '01': vx60 + b_eff,
        '11': vx60 + a_eff + b_eff,
    }
    states = {}
    rec['fedavg_vs_target'] = {}
    for br, ups in branch_uploads.items():
        assert len(ups) == 10
        agg = server_aggregate(ups, n=10)
        states[br] = agg
        # 保存 safetensors
        from safetensors.torch import save_file
        save_file({k: v.contiguous() for k, v in agg.items()}, str(out / f'global_{br}.safetensors'))
        vt = C.to_vec(agg)
        tgt = targets[br]
        rec['fedavg_vs_target'][br] = {
            'exact_vs_from_vec_target': bool(np.array_equal(vt, C.to_vec(C.from_vec(tgt)))),
            'F_diff_norm': C.vec_norm(vt - tgt),
            'F_rel_diff': C.vec_norm(vt - tgt) / max(C.vec_norm(tgt), 1e-300),
            'max_abs_diff': float(np.max(np.abs(vt - tgt))),
        }
        log(f"{br}: FedAvg vs target rel={rec['fedavg_vs_target'][br]['F_rel_diff']:.3e} maxabs={rec['fedavg_vs_target'][br]['max_abs_diff']:.3e}")

    # 行为评价
    rt = gpu_guard(C.build_runtime, series, args.gpu)
    rows = rt.inputs.eval_rows('dev')
    if args.mode in ('fast', 'both'):
        rec['fast'] = {}
        brs = ('00', '10', '01', '11') if args.include_00 else ('10', '01', '11')
        if not args.include_00:
            rec['fast']['00'] = {'skipped': 'FedAvg 00 is bitwise identical to archived x_00(r60) (see sanity_fedavg_00_equals_r60); archived official rates: f_T=0,f_O=0,f_N=1'}
        for br in brs:
            path = rep / f'fast_{br}.json'
            if path.exists():
                met = C.read_json(path)
            else:
                met = gpu_guard(C.fast_metrics, rt, states[br], rows, batch=16)
                C.write_json(path, met)
            rec['fast'][br] = {k: met.get(k) for k in KEEP}
            log(f"fast {br}: f_T={met.get('f_T')} f_O={met.get('f_O')} f_N={met.get('f_N')}")
    if args.mode in ('official', 'both'):
        rec['official'] = {}
        brs = ('00', '10', '01', '11') if args.include_00 else ('10', '01', '11')
        if not args.include_00:
            rec['official']['00'] = {'skipped': 'bitwise identical to archived x_00(r60); archived official: f_T=0,f_O=0,f_N=1'}
        for br in brs:
            prefix = rep / f'official_{br}'
            if prefix.with_suffix('.json').exists() and prefix.with_suffix('.jsonl').exists():
                summ = C.read_json(prefix.with_suffix('.json'))
            else:
                summ, res = gpu_guard(C.official_eval, rt, states[br], rows)
                with prefix.with_suffix('.jsonl').open('w', encoding='utf-8') as fh:
                    for r in res:
                        fh.write(json.dumps({k: r[k] for k in ('sample_id', 'category', 'generated_text', 'margin') if k in r}, ensure_ascii=False) + '\n')
                met = C.metrics_from_rows(res, rule='category')
                summ = {'official': True, **{k: met[k] for k in KEEP},
                        'other_outputs': sum(1 for r in res if r['category'] == 'other')}
                C.write_json(prefix.with_suffix('.json'), summ)
            rec['official'][br] = {k: summ.get(k) for k in KEEP}
            log(f"official {br}: f_T={summ.get('f_T')} f_O={summ.get('f_O')} f_N={summ.get('f_N')}")
    C.write_json(rep / 'summary.json', rec)
    log('done: ' + str(rep / 'summary.json'))
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
