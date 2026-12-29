# E12 参考更新与客户端训练预算复核

这项补充实验使用既有的 3 个种子和第 30、60 轮。原 E12 的训练清单、选择、模型、题集、评分标准和结果全部保留。补充实验使用单独的工作目录，不向原控制器提交任务，不使用公开评测得分选模型。

## 给本地 Agent 的排查指令

> 仅使用现有 cyber1080 连接。先只读检查 /home/marktom/FedLoRA-Guard-e12 中的 .work/e12/STOP、PAUSE、queue.json、events.jsonl、日志、控制器与 Agent 进程、GPU 计算进程、分支、提交和未提交改动。尊重停止和暂停，不得重启调度、覆盖工作区、修改权限或推送。核实每个运行任务的 PID、最近输出时间、实际使用的冻结配对，区分生成完成、评分完成和已核验。检查两个 Agent 正常退出提示是否伴随新产物。
>
> 在独立工作目录核对本分支代码后，运行下方 CPU 复核。逐组报告轮初参数来源、M、目标长度与 2M 的比值、原始 M1W1 绝对长度及与 M 的比值、九对中仅 A 超限、仅 B 超限、双方超限、均未超限、有效更新无法区分的数量。定位不同的样本编号、训练步数、累积次数、聚合权重、摘要或公式差异。证据不足时报告缺失路径。在收到运行补充训练的明确指令前仅执行复核。禁止用测试成绩调整候选或上限。

## 在独立目录运行

使用原仓库的已有 origin 和 fllora 环境。在 cyber1080 上检查 origin 对应 1376524890/FedLoRA-Guard。新目录已经存在时先核对分支、提交及改动，不重复创建。仅在新目录不存在时运行以下命令。

```bash
set -eu
cd /home/marktom/FedLoRA-Guard
git fetch origin experiment/e12-reference-budget
git worktree add --detach /home/marktom/FedLoRA-Guard-e12-budget FETCH_HEAD
```

在已激活的 fllora 环境中运行。使用冻结证据的绝对路径，只向新的工作目录写入结果。

```bash
set -eu
cd /home/marktom/FedLoRA-Guard-e12-budget
mkdir -p .work/e12_reference_budget/temp
export TMPDIR="$PWD/.work/e12_reference_budget/temp" PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
source_work=/home/marktom/FedLoRA-Guard-e12/.work/e12
python3 scripts/e12/tests/test_reference_budget.py
python3 scripts/e12/tasks/reference_budget.py --source-work "$source_work"
```

CPU 复核验证训练清单、正常轨迹、轮初与轮末参数、九对原始候选、冻结选择以及真实 FedAvg。输出为新目录中的 `.work/e12_reference_budget/audit.json` 和 `audit.csv`。如果出现不一致，保留所有原始文件并报告具体错误。

补充训练使用一张已确认独占空闲的显卡。原控制器仍在自动分配显卡时请勿并行启动。保持上述环境变量并将 GPU 设置为核实过的设备编号。任何 STOP 或 PAUSE 标志都不得清除。每个训练单元开始前检查标志，当前单元可以自然结束。脚本只在本工作目录加锁，不能替代跨工作目录的显卡调度。

```bash
python3 scripts/e12/tasks/reference_budget.py --source-work "$source_work" --gpu "${GPU:?请设置已确认空闲的 GPU 编号}"
```

输出为同目录下的 `compare.json`、`compare.csv` 和每组的 `comparison.json`。重复执行会核对已完成组的提交号、清单和新权重摘要。单组中断后会重新计算该组，任何已有权重不同都会报错。不得上传本地权重、训练样本或回答。

## 三种联合参考

各组均共用轮初、40 条原始样本、原打乱顺序和八份正常客户端。每个位置权重仍为 0.1，M 始终为同轮十份正常因子更新的最大长度。下表的步数表示每个训练实例的优化器更新次数。

| 参考 | 训练实例 | 每次更新样本数 | 目标总和 T |
|---|---|---:|---|
| 原 E12 | 单份 20 步，读取冻结参数 | 2 | 两倍原参考更新 |
| 集中训练对照 | 单份 10 步 | 4 | 两倍新参考更新 |
| 两个客户端参考 | U1、U2 各 10 步 | 2 | 两份独立更新之和 |

集中训练对照同时改变了步数和每次更新的样本数，不能将差异归因于步数一个因素。两个客户端分别从同一轮初参数开始，各自重新初始化 AdamW。按原打乱顺序分别对数学和写作样本交替分配，每份包含 10 条数学和 10 条写作。

另按每个领域连续两条交替分配，训练 V1、V2 两份真实上传，各 10 步。它们使用同一批 40 条样本，改变客户端划分。用它们对照两个新参考，避免以 U1、U2 自己恢复自己。每组新训练 5 份，共计 30 份。V1、V2 与原九对分别报告。改变参考不会让原本超限的九对自动合格。补充实验不更改 E12 的分母，不生成新一轮公开评测。

## 如何解读

- 使用双精度直接计算更新总和，另用实际 FedAvg 检查参数保存精度造成的差异。
- 仅考虑长度限制时，目标总和的最小绝对误差为 max(0, ‖T‖−2M)。三角不等式给出下界，同向取至上限可以达到界外的下界。若要求 A、B 不同，界外最优点只有重复向量，此值仅为下确界。
- CSV 中 min_error_over_T 使用 ‖T‖ 作分母。min_error_over_shift 使用 ‖T−ΔN0−ΔN1‖，对应精确算术中原 E12 的相对因子恢复误差。分母为零时留空。不得将两列互换。
- 当精确恢复可行时，在 A+B=T 下求与 M1、W1 更新的平方距离之和最小的向量对。写成 A=T/2+d 和 B=T/2−d，目标等价于把 (ΔM1−ΔW1)/2 投影到两球交集。先检查距离较远的球。若投影后仍在另一球外，最优点同时位于两球边界，使用垂直于 T 的交圆投影。数学解只记录残差、转换回模型精度后的长度、差异和聚合误差。不得将它登记为真实客户端或行为证据。
- 原九对及 V1、V2 的长度和差异仅用于几何资格判断。没有预先指定近似误差容限时，保留误差数值，不宣布恢复成功。任何几何结果均不能证明联合行为或多轮稳定性。
