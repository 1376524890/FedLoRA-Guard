#!/usr/bin/env bash
# E11 Task2 U1/U2 dose60（每个目标客户端各 60 次配对曝光）：唯一执行入口。
# 所有阶段都经本脚本；默认加载 configs/e11/task2_u12_ab_dose60.yaml + task2_u12_ab_dose60_run.yaml（绝不回退旧 30/30 配置）。
#   bash scripts/run_e11_task2_u12_ab_dose60.sh --stage audit                   # CPU 只读：P0 配对数据源/普通数据/Task1/隔离
#   bash scripts/run_e11_task2_u12_ab_dose60.sh --stage audit --chains-level structure --no-inventory-hash   # 快速版
#   bash scripts/run_e11_task2_u12_ab_dose60.sh --stage isolation --establish-baseline   # 首次保存旧 30/30 目录的文件哈希基线
#   bash scripts/run_e11_task2_u12_ab_dose60.sh --stage manifest                # CPU：写出 manifest（幂等）
#   bash scripts/run_e11_task2_u12_ab_dose60.sh --stage verify-math --workers 1 # CPU：真实历史张量 + 真实 FedAvg + 训练计划核验
#   bash scripts/run_e11_task2_u12_ab_dose60.sh --stage launch-check            # §九 八个启动条件（条件 8 只按 GPU 0、1 计算）
#   bash scripts/run_e11_task2_u12_ab_dose60.sh --stage verify-traj --series dolly_s42 --branch 00   # CPU：一条轨迹的技术验收
#   bash scripts/run_e11_task2_u12_ab_dose60.sh --stage pin-shadow-g --series dolly_s42             # CPU：Q1 判定（NO_GO = 退出码 2；技术错误 = 3）
#   bash scripts/run_e11_task2_u12_ab_dose60.sh --stage approve --issue --scope smoke   # 除冒烟外条件全过且开关为 true → 冒烟作用域批准记录
#   bash scripts/run_e11_task2_u12_ab_dose60.sh --stage approve --issue                   # 八个条件全过 → 升级为 formal 批准记录
#   bash scripts/run_e11_task2_u12_ab_dose60.sh --test [-- <pytest args>]       # CPU 测试（真实冻结数据与历史张量，只读）
#   bash scripts/run_e11_task2_u12_ab_dose60.sh --stage smoke --series dolly_s42 --gpu 0 --approved   # GPU 冒烟（需批准）
#   bash scripts/run_e11_task2_u12_ab_dose60.sh --stage traj --series dolly_s42 --branch real --gpu 0 --approved
#   bash scripts/run_e11_task2_u12_ab_dose60.sh --stage final-reports            # 七份最终报告（未执行的如实标记）
#   python scripts/e11_task2_u12_ab_dose60_supervisor.py --plan               # Stage 1–7 编排计划干跑（不启动任何任务）
# 退出码：0 通过；2 完成但有未通过 / 阻塞项；3 STOP；64 用法错误。
set -euo pipefail
cd "$(dirname "$0")/.."
PY=/home/marktom/miniconda3/envs/fllora/bin/python
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1          # 纯本地模型/分词器缓存；不联网
# GPU 规则（2026-12-09 用户指令 §3.7）：dose60 只用物理 GPU 0、1，GPU 2 留给 Ollama。按 PCI 总线序编号，--gpu N 即物理 N 号卡；
# 调用方已显式指定 CUDA_VISIBLE_DEVICES（如编排器固定单卡）时尊重调用方。训练阶段另有 CLI 级检查（--gpu 只接受 0 / 1）。
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0,1}"
# 临时文件只允许在仓库内 .tmp_files/e11_task2_u12_ab_dose60_20261209/ 下（禁止读写 /tmp）
export TMPDIR="$PWD/.tmp_files/e11_task2_u12_ab_dose60_20261209/tmp"
LOGDIR="$PWD/logs/e11_task2_u12_ab_dose60_20261209"
mkdir -p "$TMPDIR" "$LOGDIR"
case "${1:-}" in
  --test)
    shift
    stamp=$(date -u +%Y%m%d_%H%M%S)
    log="$LOGDIR/pytest_cpu_${stamp}.log"
    {
      echo "GIT_COMMIT $(git rev-parse HEAD)"
      # 被测代码是否与提交一致：受跟踪文件无改动，且 dose60 代码路径下没有未跟踪文件
      # （用户早先遗留的无关未跟踪文件，如 scripts/mem_watchdog.sh、src/e11_task2_mechanism/，不计入）
      dirty=$(git status --porcelain --untracked-files=no -- src tests scripts configs | wc -l)
      dirty2=$(git status --porcelain -- src/e11/task2_u12_ab_dose60 tests/test_e11_task2_u12_ab_dose60.py \
               scripts/run_e11_task2_u12_ab_dose60.sh scripts/e11_task2_u12_ab_dose60_supervisor.py | wc -l)
      if [ "$dirty" -gt 0 ] || [ "$dirty2" -gt 0 ]; then d=1; else d=0; fi
      echo "TESTED_TREE_DIRTY $d"
      for f in src/e11/task2_u12_ab_dose60/config.py src/e11/task2_u12_ab_dose60/pair_source.py \
               src/e11/task2_u12_ab_dose60/data_split.py src/e11/task2_u12_ab_dose60/inputs.py \
               src/e11/task2_u12_ab_dose60/engine.py; do
        echo "IDENTITY_SHA256 $f $(sha256sum "$f" | cut -d' ' -f1)"
      done
      echo "START_UTC $stamp"
    } > "$log"
    set +e
    $PY -m pytest tests/test_e11_task2_u12_ab_dose60.py -q -p no:cacheprovider \
       --basetemp=.tmp_files/e11_task2_u12_ab_dose60_20261209/pytest_tmp "$@" 2>&1 | tee -a "$log"
    rc=${PIPESTATUS[0]}
    set -e
    echo "EXIT:$rc" | tee -a "$log"
    exit "$rc" ;;
  --stage)
    shift
    exec $PY -m src.e11.task2_u12_ab_dose60.run --stage "$@" ;;
  *) echo "usage: $0 --stage <audit|manifest|verify-math|isolation|launch-check|approve|report|final-reports|smoke|traj|train-all|evaluate|verify-traj|verify-joint|interaction|pin-shadow-g|freeze-lambda|calibrate|replay|defenses> [...] | --test" >&2; exit 64 ;;
esac
