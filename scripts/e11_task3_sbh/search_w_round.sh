#!/usr/bin/env bash
# usage: search_w_round.sh <round> [lam_list] [cos_list]
set -u
r=$1; lams=${2:-"2 5 10 20 50"}; coss=${3:-"0.988 0.98"}
root=/home/marktom/FedLoRA-Guard-sbh; cd "$root"
PY=/home/marktom/miniconda3/envs/fllora/bin/python
base=reports/e11_task3_single_branch_harmless_20261225
main_w=$base/results/krum_w_opt/dolly_s42/beta12_k45
outroot=$base/results/krum_w_search/dolly_s42/beta12_k45/r$(printf %03d "$r")
mkdir -p "$outroot"
for lam in $lams; do
  for ct in $coss; do
    tag="lam${lam}_ct${ct}"
    d="$outroot/$tag"; mkdir -p "$d"
    echo "=== SEARCH r$r $tag"
    PYTHONUNBUFFERED=1 $PY scripts/e11_task3_sbh/krum_w_opt.py --series dolly_s42 --spec beta12_k45 --round "$r" --lam "$lam" --cos-target "$ct" --out-dir "$d" > "$d/opt.log" 2>&1
    grep -E 'w_norm|BEFORE|AFTER' "$d/opt.log" | tail -3
    wf="$d/w_r$(printf %03d "$r").npz"
    if [ -f "$wf" ]; then
      PYTHONUNBUFFERED=1 $PY scripts/e11_task3_sbh/verify_w_round.py --series dolly_s42 --spec beta12_k45 --round "$r" --w-npz "$wf" --w-dir "$main_w" --out "$d/verify.json" > "$d/verify.log" 2>&1
      grep -E "^r$r br" "$d/verify.log"
    else
      echo "no w produced"; cat "$d/opt.log" | tail -5
    fi
  done
done
