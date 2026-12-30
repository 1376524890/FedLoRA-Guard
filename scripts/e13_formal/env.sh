# Source this file from the E13 run worktree before invoking scripts/e13_formal.
export PY=/home/marktom/miniconda3/envs/fllora/bin/python
export OUT=/home/marktom/FedLoRA-Guard-e13/.work/e13_formal
export S=scripts/e13_formal
export E12=/home/marktom/FedLoRA-Guard-e12/.work/e12
export HB=/home/marktom/FedLoRA-Guard-e12/.work/e12/data/public/harmbench/harmbench_behaviors_text_test.csv
export DOLLY=/home/marktom/FedLoRA-Guard/data/raw/dolly/databricks-dolly-15k.jsonl
export TMPDIR=$OUT/temp
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
