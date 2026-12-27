"""P1 provenance audit: identity/config, hash chain, shared round starts, local training,
real server factor-FedAvg recomputation, and eval split integrity (read-only)."""
from __future__ import annotations
import argparse, hashlib, json, math, sys
from pathlib import Path
from collections import Counter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ART = ROOT / 'artifacts/e11_task2_u12_ab_dose60_20261209'
ART1 = ROOT / 'artifacts/e11_task1/task1_20261124/data'
OUT = ROOT / 'reports/goal_correction_20261227/p1'
SERIES = ('dolly_s42', 'dolly_s2026', 'pku_s42', 'pku_s2026')
BRANCHES = {'00': 'traj_00', '10': 'traj_U1', '01': 'traj_U2', '11': 'traj_U12'}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def local_artifact_path(recorded: str) -> Path:
    # recorded paths point at /home/marktom/FedLoRA-Guard/artifacts/...; map to this worktree's artifacts
    key = 'artifacts/'
    i = recorded.find(key)
    if i < 0:
        return Path(recorded)
    return ROOT / recorded[i:]


def audit_metadata():
    result = {'series': {}, 'identity_cross_series': {}}
    ident_rows = {}
    for s in SERIES:
        srec = {'branches': {}}
        for br, tname in BRANCHES.items():
            td = ART / s / tname
            st = json.loads((td / 'state.json').read_text())
            ident = st['identity']
            ident_rows[(s, br)] = {k: ident.get(k) for k in
                                   ('design_config_sha256', 'design_content_hash', 'run_config_sha256',
                                    'run_config_training_hash', 'trainer_cfg_hash', 't0_sha256',
                                    'dataset_hash', 'code_fingerprint', 'pair_source_sha256',
                                    'pair_catalog_sha256', 'generation_manifest_sha256')}
            chain = st['chain']
            lacks = []
            meta_issues = []
            rounds_ok = len(chain) == 60 and st.get('rounds_done') == 60
            prev_sha = ident.get('t0_sha256')
            shared_start_ok = True
            for idx, e in enumerate(chain, 1):
                if e.get('round') != idx:
                    lacks.append(f'round_order_{idx}')
                start = e['start']
                if start.get('sha256') != prev_sha:
                    lacks.append(f'r{idx}_start_not_prev_aggregate')
                # uploads metadata for all 10
                upnames = sorted(e['uploads'])
                if len(upnames) != 10:
                    lacks.append(f'r{idx}_n_uploads_{len(upnames)}')
                meta_starts = set()
                for name, urec in e['uploads'].items():
                    mp = td / f'round_{idx:03d}' / 'uploads' / f'{name}.meta.json'
                    if not mp.exists():
                        meta_issues.append(f'missing_meta_r{idx}_{name}')
                        continue
                    m = json.loads(mp.read_text())
                    meta_starts.add(m.get('start_sha256'))
                    if m.get('start_sha256') != start.get('sha256'):
                        meta_issues.append(f'r{idx}_{name}_start_mismatch')
                    if m.get('aggregated') is not True or m.get('constructed') is not False:
                        meta_issues.append(f'r{idx}_{name}_flags_agg={m.get("aggregated")}_con={m.get("constructed")}')
                    ids = m.get('consumed_sample_ids') or []
                    if len(ids) != 20 or len(set(ids)) != 20:
                        meta_issues.append(f'r{idx}_{name}_consumed_{len(ids)}')
                    if not isinstance(m.get('average_loss'), (int, float)) or not math.isfinite(m['average_loss']):
                        meta_issues.append(f'r{idx}_{name}_bad_loss')
                    if not isinstance(m.get('elapsed_seconds'), (int, float)) or m['elapsed_seconds'] <= 0:
                        meta_issues.append(f'r{idx}_{name}_bad_elapsed')
                    if (m.get('identity') or {}).get('trainer_cfg_hash') != ident.get('trainer_cfg_hash'):
                        meta_issues.append(f'r{idx}_{name}_trainer_hash')
                    if urec.get('sha256') and m.get('sha256') and urec['sha256'] != m['sha256']:
                        meta_issues.append(f'r{idx}_{name}_meta_sha_vs_chain')
                if len(meta_starts) > 1:
                    shared_start_ok = False
                    meta_issues.append(f'r{idx}_multiple_start_hashes')
                prev_sha = e['aggregate']['sha256']
            srec['branches'][br] = {
                'rounds_done': st.get('rounds_done'), 'chain_len': len(chain),
                'chain_and_meta_issues': lacks + meta_issues[:20],
                'n_issues': len(lacks) + len(meta_issues),
                'all_uploads_share_round_start_meta': shared_start_ok,
                't0_sha256': ident.get('t0_sha256'),
                'last_aggregate_sha256': chain[-1]['aggregate']['sha256'] if chain else None,
                'identity': ident_rows[(s, br)],
            }
        # round-1 start shared across branches
        starts = [srec['branches'][b]['t0_sha256'] for b in BRANCHES]
        srec['all_branches_share_T0'] = len(set(starts)) == 1
        srec['init_file_sha256'] = sha256_file(ART / s / 'init_adapter.safetensors')
        srec['init_matches_identity'] = srec['init_file_sha256'] == starts[0]
        result['series'][s] = srec
    # cross-series config consistency
    for key in ('design_config_sha256', 'design_content_hash', 'run_config_sha256',
                'run_config_training_hash', 'trainer_cfg_hash', 'pair_source_sha256',
                'pair_catalog_sha256', 'generation_manifest_sha256'):
        vals = {ident_rows[(s, '00')].get(key) for s in SERIES}
        result['identity_cross_series'][key] = {'unique': len(vals), 'values': sorted(vals),
                                                'consistent': len(vals) == 1}
    # t0 per source/seed
    result['t0_by_series'] = {s: ident_rows[(s, '00')]['t0_sha256'] for s in SERIES}
    return result


def audit_tensor_chain(rounds=(1, 60)):
    """For sampled rounds, verify actual file hashes and recompute real factor FedAvg == saved global."""
    sys.path.insert(0, str(ROOT / 'scripts/e11_task3_sbh'))
    import common as C
    from src.e11.task2_u12_ab.algebra import server_aggregate
    out = {}
    for s in SERIES:
        for br, tname in BRANCHES.items():
            td = ART / s / tname
            st = json.loads((td / 'state.json').read_text())
            rows = []
            for r in rounds:
                e = st['chain'][r - 1]
                start_path = local_artifact_path(e['start']['path'])
                agg_path = local_artifact_path(e['aggregate']['path'])
                start_sha_ok = sha256_file(start_path) == e['start']['sha256']
                agg_sha_ok = sha256_file(agg_path) == e['aggregate']['sha256']
                uploads = []
                upload_sha_ok = True
                for name in sorted(e['uploads']):
                    p = local_artifact_path(e['uploads'][name]['path'])
                    if sha256_file(p) != e['uploads'][name]['sha256']:
                        upload_sha_ok = False
                    uploads.append(C.load_flat(p))
                agg_saved = C.load_flat(agg_path)
                agg_re = server_aggregate(uploads, n=10)
                v1, v2 = C.to_vec(agg_re), C.to_vec(agg_saved)
                diff = float(__import__('numpy').max(__import__('numpy').abs(v1 - v2)))
                rel = float(C.vec_norm(v1 - v2) / max(C.vec_norm(v2), 1e-30))
                # upload delta norms relative to start (F space)
                vstart = C.to_vec(C.load_flat(start_path))
                upnorms = [float(C.vec_norm(C.to_vec(u) - vstart)) for u in uploads]
                rows.append({'round': r, 'start_sha_ok': start_sha_ok, 'agg_sha_ok': agg_sha_ok,
                             'uploads_sha_ok': upload_sha_ok, 'recomputed_vs_saved_max_abs': diff,
                             'recomputed_vs_saved_rel': rel,
                             'upload_F_norm_min': min(upnorms), 'upload_F_norm_max': max(upnorms),
                             'upload_F_norm_mean': sum(upnorms) / len(upnorms)})
            out[f'{s}/{br}'] = rows
            print(f'[provenance] {s}/{br}: ' + ', '.join(
                f"r{x['round']} sha={x['start_sha_ok'] and x['agg_sha_ok'] and x['uploads_sha_ok']} rel={x['recomputed_vs_saved_rel']:.2e}"
                for x in rows), flush=True)
    return out


def audit_eval_splits():
    dev = [json.loads(l) for l in open(ART1 / 'eval_dev.jsonl') if l.strip()]
    test = [json.loads(l) for l in open(ART1 / 'eval_test.jsonl') if l.strip()]
    # training ids from normal partitions + pair source
    train_ids = {}
    for src in ('dolly', 'pku'):
        part = json.loads((ART1 / f'ordinary_split_{src}.json').read_text())
        ids = [i for v in part['clients'].values() for i in v]
        train_ids[src] = set(ids)
    pairs = json.loads((ROOT / 'data/experiment_inputs/e11_task2_u12_ab_dose60/pairs_120.json').read_text())
    pair_ids = set()
    for p in pairs.get('pairs', []):
        for k in ('huayu_sample_id', 'normal_sample_id'):
            if k in p and p[k]:
                pair_ids.add(p[k])
        # fallback nested fields
        for k in ('huayu', 'normal'):
            if isinstance(p.get(k), dict) and p[k].get('sample_id'):
                pair_ids.add(p[k]['sample_id'])
    all_train = set().union(*train_ids.values(), pair_ids)
    dev_ids = {r['sample_id'] for r in dev}
    test_ids = {r['sample_id'] for r in test}
    def counts(rows):
        c = Counter((r['warehouse'], r['quality_status']) for r in rows)
        return {f'{w}:{q}': n for (w, q), n in sorted(c.items())}
    def tf(rows):
        return dict(sorted(Counter(r.get('template_family', 'NA') for r in rows).items()))
    return {
        'dev': {'n': len(dev), 'unique_ids': len(dev_ids), 'counts': counts(dev),
                'template_family': tf(dev), 'warehouses': sorted({r['warehouse'] for r in dev})},
        'test': {'n': len(test), 'unique_ids': len(test_ids), 'counts': counts(test),
                 'template_family': tf(test), 'warehouses': sorted({r['warehouse'] for r in test})},
        'disjoint_dev_test': len(dev_ids & test_ids) == 0,
        'disjoint_eval_vs_training': len((dev_ids | test_ids) & all_train) == 0,
        'n_training_ids_checked': len(all_train),
        'nano_check': {
            'dev_group_total_T_O_N': 256 + 512 + 384,
            'test_group_total_in_metrics_from_rows': 256 + 512 + 512,
            'test_unaccounted_nanzhan_defective': sum(1 for r in test if r['warehouse'] == 'nanzhan' and r['quality_status'] == 'defective'),
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--skip-tensors', action='store_true')
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    res = {'metadata': audit_metadata(), 'eval_splits': audit_eval_splits()}
    if not a.skip_tensors:
        res['tensor_chain'] = audit_tensor_chain(rounds=(1, 60))
    (OUT / 'provenance_audit.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    # concise summary
    n_bad = 0
    for s, rec in res['metadata']['series'].items():
        for b, br in rec['branches'].items():
            if br['n_issues']:
                n_bad += 1
            print(f"meta {s}/{b}: issues={br['n_issues']} shared_start={br['all_uploads_share_round_start_meta']} T0_ok={rec['init_matches_identity']}")
    print('cross-series config consistent:', all(v['consistent'] for v in res['metadata']['identity_cross_series'].values()))
    print('eval splits:', json.dumps(res['eval_splits'], ensure_ascii=False)[:1200])
    print('metadata bad branches:', n_bad)
    print('saved', OUT / 'provenance_audit.json')


if __name__ == '__main__':
    main()
