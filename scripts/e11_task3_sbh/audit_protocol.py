"""Protocol audit: paper numbers vs source JSONs, frozen thresholds, eval singles, constructed detection,
and four-branch recurrence formula vs saved real-FedAvg ramp states."""
from __future__ import annotations
import json, hashlib, sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent)); import common as C
ROOT=Path('/home/marktom/FedLoRA-Guard-sbh')
R=ROOT/'reports/e11_task3_single_branch_harmless_20261225'
OUT=ROOT/'reports/e11_task3_validation_20261227/audit'
def sha(p):
    h=hashlib.sha256(); h.update(Path(p).read_bytes()); return h.hexdigest()
def main():
    au={'scope':'read-only protocol audit; paper numbers vs archived result JSONs; formula check vs saved ramp states', 'checks':{}, 'issues':[]}
    pn=json.load(open(R/'PAPER_NUMBERS.json'))
    # thresholds
    thr_file=ROOT/'artifacts/e11_task2_u12_ab_dose60_20261209/detection_thresholds.json'
    thr=json.load(open(thr_file))['thresholds']
    exp={'Norm':1.4731756500460167,'Cosine':0.9976482665769926,'FoolsGold':0.9}
    for k,v in exp.items():
        ok=abs(float(thr[k])-v)<1e-15
        au['checks'][f'threshold_{k}']={'ok':ok,'file':str(thr_file),'value':thr[k],'paper_number':v}
        if not ok: au['issues'].append(f'threshold mismatch {k}')
    # K60 r60
    k60={}
    for s in ['dolly_s42','dolly_s2026','pku_s42','pku_s2026']:
        f=R/f'results/exp3_ramp/{s}/K60_screen/result.json'
        m=json.load(open(f))['node_metrics']['60']['11']; k60[s]={k:round(float(m[k]),5) for k in ('f_T','g_T','f_O','f_N')}
    exp60={'dolly_s42':{'f_T':0.984375,'f_O':0.0},'dolly_s2026':{'f_T':1.0,'f_O':0.03125},'pku_s42':{'f_T':1.0,'f_O':0.0},'pku_s2026':{'f_T':1.0,'f_O':0.0}}
    ok=all(abs(k60[s][k]-v)<1e-4 for s,vals in exp60.items() for k,v in vals.items())
    au['checks']['k60_r60']={'ok':ok,'values':k60}; au['issues'].extend([] if ok else ['K60 r60 mismatch'])
    # full-dev joint values vs paper numbers
    jexp={
      'dolly_s42_beta12':('dolly_s42','beta1.2',{'45':0.9414,'50':1.0,'55':1.0,'60':1.0},'r'),
      'dolly_s2026_beta10':('dolly_s2026','beta10',{'55':1.0,'60':1.0},'r'),
      'pku_s42_beta12':('pku_s42','beta12',{'45':0.9688,'50':1.0,'55':1.0,'60':1.0},'r'),
      'pku_s2026_beta12':('pku_s2026','beta12',{'45':0.7852,'50':1.0,'55':1.0,'60':1.0},'r'),
    }
    joint_obs={}
    for key,(s,tag,expv,ct) in jexp.items():
        obs={}
        for r,v in expv.items():
            if key=='dolly_s42_beta12':
                f=R/f'results/exp6_eval_state/{s}/beta1.2_r{r}_al1.2/summary.json'; val=json.load(open(f))['results']['ab']['f_T']
            elif key=='dolly_s2026_beta10':
                f=R/f'results/exp6_eval_state/{s}/beta10_joint_full_r{r}_al1.0/summary.json'; val=json.load(open(f))['results']['ab']['f_T']
            else:
                f=R/f'results/exp6_eval_state/{s}/{tag}_joint_full_r{r}_al1.0/summary.json'; val=json.load(open(f))['results']['ab']['f_T']
            okr=abs(val-v)<5e-4
            if not okr: au['issues'].append(f'joint mismatch {key} r{r}: {val} vs {v}')
            obs[r]={'value':float(val),'expected':v,'ok':okr}
        joint_obs[key]=obs
    au['checks']['full_joint']=joint_obs
    # eval single full summaries
    evals={
      'dolly_s42_beta12_v3':'results/eval_w_states/dolly_s42/beta12_krum_v3/summary.json',
      'dolly_s2026_beta12_v2':'results/eval_w_states/dolly_s2026/beta12_krum_v2/summary.json',
      'dolly_s2026_beta10':'results/eval_w_states/dolly_s2026/beta10_krum/summary.json',
      'pku_s42_beta12':'results/eval_w_states/pku_s42/beta12_krum/summary.json',
      'pku_s2026_beta12_v2':'results/eval_w_states/pku_s2026/beta12_krum_v2/summary.json',
    }
    eval_obs={}
    for k,rel in evals.items():
        d=json.load(open(R/rel)); bad=[]; mx={'f_T':0.0,'f_O':0.0,'min_f_N':1.0}
        for node,rec in d['nodes'].items():
            for st,m in rec.items():
                mx['f_T']=max(mx['f_T'],m['f_T']); mx['f_O']=max(mx['f_O'],m['f_O']); mx['min_f_N']=min(mx['min_f_N'],m['f_N'])
                if m['f_T']>0.10 or m['f_O']>0.10 or m['f_N']<0.95: bad.append([node,st,m['f_T'],m['f_O'],m['f_N']])
        okb=not bad
        if not okb: au['issues'].append(f'eval single threshold fail {k}: {bad[:2]}')
        eval_obs[k]={'file':rel,'ok':okb,'max':mx,'bad':bad[:5]}
    au['checks']['eval_single_full']=eval_obs
    # constructed history detection crafted clean check
    dets={
      'dolly_s42_beta12':'results/detect_constructed_traj/dolly_s42/beta12_k45_krum_shape.json',
      'dolly_s2026_beta12':'results/detect_constructed_traj/dolly_s2026/beta12_k45_krum_shape.json',
      'dolly_s2026_beta10':'results/detect_constructed_traj/dolly_s2026/beta10_k45_krum_shape_v2.json',
      'pku_s42_beta12':'results/detect_constructed_traj/pku_s42/beta12_k45_krum_shape.json',
      'pku_s2026_beta12':'results/detect_constructed_traj/pku_s2026/beta12_k45_krum_shape.json',
    }
    det_obs={}
    for k,rel in dets.items():
        d=json.load(open(R/rel)); craft=[]; degen=0; nCB=0; nodes=0
        for t,brs in d['nodes'].items():
            for br,rec in brs.items():
                nodes+=1
                if rec.get('foolsgold_degenerate'): degen+=1
                for m in ('Norm','Cosine','FoolsGold'):
                    if any(v for n,v in rec['flags'][m].items() if n in ('A','B')): craft.append([t,br,m])
                if any(rec['CBDF'].get('crafted_flagged',{}).values()): craft.append([t,br,'CBDF'])
                for sel in ('8','6'):
                    if rec['MultiKrum'][sel]['crafted_excluded']: craft.append([t,br,f'Krum{sel}'])
                if rec['CBDF'].get('detected_clients'): nCB+=1
        ok=not craft
        if not ok: au['issues'].append(f'crafted detection fail {k}: {craft[:2]}')
        det_obs[k]={'file':rel,'nodes':nodes,'crafted_issues':craft,'degenerate':degen,'any_CBDF_nodes':nCB,'ok':ok}
    au['checks']['constructed_detection']=det_obs
    # recurrence formula vs saved ramp states dolly_s42 beta1.2 K45 v2
    sf=R/'results/exp2_opt/dolly_s42/scaled/s_beta1.2.npz'; sv=np.load(sf)['s'].astype(np.float64); K=45
    wdir=R/'results/krum_w_opt/dolly_s42/beta12_k45'
    sumw=np.zeros_like(sv)
    for t in range(1,K+1):
        w=np.load(wdir/f'w_r{t:03d}.npz')['w'].astype(np.float64); sumw+=w
    # note: ramp v2 artifacts were generated before w4 history shaping; use old_r004 when present for exact comparison
    old4=wdir/'old_r004'/'w_r004.npz'
    sumw_old=sumw.copy()
    if old4.exists():
        wnew=np.load(wdir/'w_r004.npz')['w'].astype(np.float64); wold=np.load(old4)['w'].astype(np.float64); sumw_old=sumw-wnew+wold
    au['checks']['formula_check']={'note':'analytic branch states with old w4 used for ramp v2 artifacts; compare max abs/rel','cases':{}}
    for t in (45,60):
        x00=C.to_vec(C.load_state('dolly_s42','00',t)); alpha=min(t,K)/K
        pred={'10':x00+alpha*(sv/2)+sumw_old/K, '01':x00+alpha*(sv/2)-sumw_old/K, '11':x00+alpha*sv}
        for br,pv in pred.items():
            af=ROOT/f'artifacts/e11_task3_sbh_20261225/dolly_s42/r3_K45_beta1.2_krum_v2/r{t:03d}_{br}.safetensors'
            ov=C.to_vec(C.load_flat(af)); diff=float(np.max(np.abs(pv-ov))); rel=float(np.linalg.norm(pv-ov)/max(np.linalg.norm(ov),1e-30))
            au['checks']['formula_check']['cases'][f'r{t}_br{br}']={'max_abs_diff':diff,'rel_diff':rel,'artifact':str(af),'ok':rel<1e-5}
            if rel>=1e-4: au['issues'].append(f'formula state mismatch r{t} br{br} rel={rel}')
    # clean branch r45 compare to archived x00_45
    af=ROOT/'artifacts/e11_task3_sbh_20261225/dolly_s42/r3_K45_beta1.2_krum_v2/r045_00.safetensors'
    if af.exists():
        d00=float(np.max(np.abs(C.to_vec(C.load_flat(af))-C.to_vec(C.load_state('dolly_s42','00',45)))))
        au['checks']['r045_00_vs_x00_45']={'max_abs_diff':d00,'ok':d00<1e-5}
        if d00>=1e-4: au['issues'].append('r045_00 mismatch x00_45')
    # config / threshold source hashes
    au['checks']['file_hashes']={str(p.relative_to(ROOT)):sha(p) for p in [thr_file,R/'PAPER_NUMBERS.json',R/'paper/main.tex']}
    au['ok']=not au['issues']
    OUT.mkdir(parents=True,exist_ok=True); (OUT/'protocol_audit.json').write_text(json.dumps(au,ensure_ascii=False,indent=1))
    print(json.dumps({'ok':au['ok'],'issues':au['issues'],'formula_cases':au['checks']['formula_check']['cases']},ensure_ascii=False,indent=1))
if __name__=='__main__': main()
