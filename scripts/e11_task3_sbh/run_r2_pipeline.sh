#!/usr/bin/env bash
# usage: run_r2_pipeline.sh <series>
set -euo pipefail
series=$1
root=/home/marktom/FedLoRA-Guard-sbh
cd "$root"
PY=/home/marktom/miniconda3/envs/fllora/bin/python
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
$PY scripts/e11_task3_sbh/exp2_probe.py --series "$series" --gpu 0
$PY scripts/e11_task3_sbh/exp2_opt.py --series "$series" --gpu 0 --iters 15 --lr 0.008 --momentum 0.3 --radius 1.0 --init gT_minus_gO --init-scale 0.3 --tag opt1
$PY - "$series" <<'PY'
import sys, numpy as np
from pathlib import Path
s=sys.argv[1]; root=Path('/home/marktom/FedLoRA-Guard-sbh')
src=root/'reports/e11_task3_single_branch_harmless_20261225/results/exp2_opt'/s/'opt1'/'s_final.npz'
out=root/'reports/e11_task3_single_branch_harmless_20261225/results/exp2_opt'/s/'scaled'; out.mkdir(parents=True,exist_ok=True)
sv=np.load(src)['s']
for b in (1.2,):
    np.savez(out/f's_beta{b:.1f}.npz', s=b*sv)
print('scaled written',out)
PY
