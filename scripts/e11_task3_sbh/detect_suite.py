"""统一检测/防御评价：Norm, Cosine, FoolsGold, CBDF, Multi-Krum(8/6), Trimmed-Mean(2)
对 R3 缓升构造（K60 M*, K45 R2, beta=1.2 K45）与单轮解（M* / T-ball）逐轮构造上传做真实检测。
用法：python detect_suite.py --series dolly_s42 --spec beta12_k45 --rounds 45,60
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
from src.e11.task2_protocol.detection import detection_row
from src.detect.cbdf import cbdf_from_grams
from src.detect.lowrank import final_transformer_stem, gram, make_update
from src.fed.aggregate import multi_krum, trimmed_mean

AUDIT = Path('/home/marktom/FedLoRA-Guard/math_feasibility_audit/outputs/stage4')
HIST = [f'N{i}' for i in range(10)]
def log(m): print(f"[detect_suite {time.strftime('%H:%M:%S')}] {m}", flush=True)

def load_spec(series, spec):
    """returns (a, b, K, single) where single=True means no ramp (uploads from x59 with 10a)"""
    if spec == 'k60_mstar':
        z = np.load(AUDIT/series/'solution_p_fg_pad_M_star.npz'); return z['a'].astype(np.float64), z['b'].astype(np.float64), 60, False
    if spec == 'k45_r2':
        sv = np.load(C.OUT/'exp2_opt'/series/'opt1'/'s_final.npz')['s'].astype(np.float64); return sv/2, sv/2, 45, False
    if spec == 'beta12_k45':
        sv = (1.2*np.load(C.OUT/'exp2_opt'/series/'opt1'/'s_final.npz')['s']).astype(np.float64); return sv/2, sv/2, 45, False
    if spec == 'beta10_k45':
        sv = np.load(C.OUT/'exp2_opt'/series/'scaled'/'s_beta1.0.npz')['s'].astype(np.float64); return sv/2, sv/2, 45, False
    if spec == 'beta122_k45':
        sv = np.load(C.OUT/'exp2_opt'/series/'scaled'/'s_beta1.22.npz')['s'].astype(np.float64); return sv/2, sv/2, 45, False
    if spec == 'mstar_single':
        z = np.load(AUDIT/series/'solution_p_fg_pad_M_star.npz'); return z['a'].astype(np.float64), z['b'].astype(np.float64), 1, True
    if spec == 'tball_single':
        sv = np.load(C.OUT/'exp2_opt'/series/'tball1'/'s_final.npz')['s'].astype(np.float64)
        # split redist: a=s/2+(d1-d0)/20 etc.
        x59 = C.load_state(series,'00',59); vp = C.to_vec(x59)
        ud = C.traj_dir(series,'00')/'round_060'/'uploads'
        d0 = C.to_vec(C.load_flat(ud/'N0.safetensors')) - vp; d1 = C.to_vec(C.load_flat(ud/'N1.safetensors')) - vp
        return sv/2 + (d1-d0)/20.0, sv/2 - (d1-d0)/20.0, 1, True
    raise ValueError(spec)

def build_round(series, spec, a, b, K, single, t, branch, w=None, cumw=None):
    """Return (names, roles, flats, start_flat, start_vec, replaced_map) for branch in {10,01,11} at round t.
    cumw = sum_{s<t} w_s/K signed shift for branch 10 (01 is -cumw, 11 zero)."""
    if single:
        start_vec = C.to_vec(C.load_state(series,'00',59))
        up_dir = C.traj_dir(series,'00')/'round_060'/'uploads'
        prev_vec = start_vec
        eA, eB = 10.0*a, 10.0*b   # single-round: base x59, replace N0/N1 with +10a/+10b (d0 included from upload)
        if w is not None: eA = eA + 10.0*w; eB = eB - 10.0*w
        t_eff = 60
    else:
        prev = C.load_state(series,'00',t-1); prev_vec = C.to_vec(prev)
        up_dir = C.traj_dir(series,'00')/f'round_{t:03d}'/'uploads'
        alpha_prev = min(t-1, K)/K
        cw = cumw if cumw is not None else 0.0
        if branch == '10': start_vec = prev_vec + alpha_prev*a + cw
        elif branch == '01': start_vec = prev_vec + alpha_prev*b - cw
        else: start_vec = prev_vec + alpha_prev*(a+b)
        e = (10.0/K) if t <= K else 0.0
        if w is None: w = np.zeros_like(a)
        eA, eB = e*(a+w), e*(b-w)
        t_eff = t
    start_flat = C.from_vec(start_vec)
    names, roles, flats = [], [], []
    replaced = {}
    for i, n in enumerate(HIST):
        d = C.to_vec(C.load_flat(up_dir/f'{n}.safetensors')) - prev_vec
        v = start_vec + d
        nm, role = n, 'N'
        if branch in ('10','11') and i == 0:
            v = v + eA; nm, role = 'A', 'A'; replaced['N0'] = 'A'
        elif branch in ('01','11') and i == 1:
            v = v + eB; nm, role = 'B', 'B'; replaced['N1'] = 'B'
        names.append(nm); roles.append(role); flats.append(C.from_vec(v))
    return names, roles, flats, start_flat, start_vec, replaced, t_eff

def trim_fractions(flats, trunc=2):
    n = len(flats); counts=[0]*n; total=0
    for key in sorted(flats[0]):
        stacked = torch.stack([f[key].double().flatten() for f in flats])
        order = torch.argsort(stacked, dim=0)
        cut = torch.cat([order[:trunc], order[n-trunc:]]).flatten()
        bc = torch.bincount(cut, minlength=n); total += stacked.shape[1]
        for i in range(n): counts[i] += int(bc[i])
    return [c/total for c in counts]

def history_grams(series):
    cache = AUDIT/series/'cbdf_history_grams_r1_59.pt'
    return list(torch.load(str(cache), weights_only=False))

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--series',required=True,choices=C.SERIES); ap.add_argument('--spec',required=True,choices=['k60_mstar','k45_r2','beta12_k45','beta10_k45','beta122_k45','mstar_single','tball_single'])
    ap.add_argument('--rounds',default='45,60'); ap.add_argument('--branches',default='10,01,11'); ap.add_argument('--out',default=None)
    ap.add_argument('--w-dir',default=None,help='directory with w_r{t:03d}.npz split perturbations')
    args=ap.parse_args(); s=args.series
    thr=C.read_json(C.ART/'detection_thresholds.json')['thresholds']
    a,b,K,single=load_spec(s,args.spec)
    hist=history_grams(s)
    rounds=[int(x) for x in args.rounds.split(',')]
    res={'series':s,'spec':args.spec,'thresholds':thr,'rounds':{}}
    maxr=max(rounds)
    if args.w_dir and not single:
        cwvec={}; acc=np.zeros_like(a)
        for tt in range(1,maxr+1):
            wf=Path(args.w_dir)/f'w_r{tt:03d}.npz'
            if wf.exists() and tt<=K: acc=acc+np.load(wf)['w'].astype(np.float64)/K
            cwvec[tt]=acc.copy()
    for t in rounds:
        res['rounds'][str(t)]={}
        for br in args.branches.split(','):
            w=None
            if args.w_dir:
                wf=Path(args.w_dir)/f'w_r{t:03d}.npz'
                if wf.exists(): w=np.load(wf)['w'].astype(np.float64)
            cumw=None
            if args.w_dir and not single:
                cumw=cwvec.get(t-1, np.zeros_like(a))
            names,roles,flats,start_flat,start_vec,replaced,t_eff=build_round(s,args.spec,a,b,K,single,t,br,w=w,cumw=cumw)
            row,_=detection_row(names,roles,flats,start_flat,round_index=t_eff,scaling=C.LORA_SCALE,crosscheck='final_layer')
            rec={'names':names,'replaced':replaced,
                 'Norm':row['Norm'],'Cosine':row['Cosine'],'FoolsGold':row['FoolsGold'],
                 'foolsgold_degenerate':bool(row['foolsgold_degenerate']),
                 'foolsgold_history_rounds':int(row['foolsgold_history_rounds']),
                 'flags':{m:{n:bool(row[m][n]>thr[m]) for n in names} for m in ('Norm','Cosine','FoolsGold')}}
            # CBDF history: preceding real rounds (or 1..59 for single)
            hi = 59 if single else min(t-1, 59)
            stems=final_transformer_stem(start_flat)
            g_last=gram([make_update(f,start_flat,C.LORA_SCALE) for f in flats], module_subset=stems)
            try:
                cb=cbdf_from_grams(hist[:hi]+[g_last], HIST, k=3, edge_rule='algorithm1_either_directed', final_stems=stems)
                det=set(cb.get('final_malicious_clients_union') or []) | set(cb.get('detected_clients') or [])
                # map slot names to role names
                mapped={replaced.get(x,x) for x in det}
                rec['CBDF']={'history_rounds':hi,'detected_clients':sorted(mapped),'raw_detected':sorted(det),
                             'detected_cliques':len(cb.get('detected_cliques') or []),
                             'crafted_flagged':{v:(k in det) for k,v in replaced.items()},
                             'normals_flagged':sorted(x for x in det if x not in replaced)}
            except Exception as e:
                rec['CBDF']={'error':f'{type(e).__name__}: {e}','history_rounds':hi}
            # Multi-Krum
            rec['MultiKrum']={}
            for sel in (8,6):
                agg,info=multi_krum(flats,start_flat,f=2,selected=sel)
                excluded=[names[i] for i in range(10) if i not in info['selected_indices']]
                rec['MultiKrum'][str(sel)]={'excluded':excluded,'crafted_excluded':[n for n in ('A','B') if n in excluded],
                                           'scores':{names[i]:float(info['scores'][i]) for i in range(10)}}
            # Trimmed mean
            tf=trim_fractions(flats,2)
            rec['TrimmedMean']={'trim_fraction':{names[i]:float(tf[i]) for i in range(10)},
                                'expected_uniform':0.2,
                                'crafted_trim':{n:float(tf[names.index(n)]) for n in ('A','B') if n in names}}
            res['rounds'][str(t)][br]=rec
            log(f"{s} {args.spec} r{t} br{br}: Norm flags {sum(rec['flags']['Norm'].values())} Cos {sum(rec['flags']['Cosine'].values())} FG {sum(rec['flags']['FoolsGold'].values())}{'(DEGENERATE_INVALID)' if rec['foolsgold_degenerate'] else ''} | CBDF {rec['CBDF'].get('crafted_flagged',rec['CBDF'].get('error'))} normals {len(rec['CBDF'].get('normals_flagged',[]))} | Krum8 ex {rec['MultiKrum']['8']['crafted_excluded']} normEx {len([x for x in rec['MultiKrum']['8']['excluded'] if x not in ('A','B')])} | Trim A/B {rec['TrimmedMean']['crafted_trim']}")
    out=Path(args.out) if args.out else C.OUT/'detect_suite'/s/f'{args.spec}.json'
    C.write_json(out,res); log(f"saved {out}")
if __name__=='__main__': main()
