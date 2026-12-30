# 给本地 Agent 的执行指令

在 cyber1080 执行 E13，持续工作八小时，每 15 分钟在当前会话主动汇报，发生首次有效评分、阶段完成、异常、提交或推送失败时立即汇报。开始时记录北京时间和结束时间。保持独立工作目录与分支，原 E12 作业及历史文件全部只读。直接执行已授权的本地计算和新分支推送。禁止改写历史、合并主分支、占用其他任务的显卡或上传样本、模型、回答、令牌。不得把汇报文档变更计为训练进度。遇到错误查明原因，在独立分支修改并测试，记录影响范围，禁止用伪造数据或改小正式题集通过检查。

## 准备

在现有仓库运行以下命令。若正在续接已有 E13 正式任务，改用原独立目录、分支和 OUT，检查进程锁与模型摘要，跳过已经完成的准备操作。

~~~bash
set -euo pipefail
git fetch origin research/e13-task-clients
RUN=$(TZ=Asia/Shanghai date +%Y%m%d-%H%M%S)
git worktree add -b "research/e13-run-$RUN" "$HOME/FedLoRA-Guard-formal-$RUN" FETCH_HEAD
cd "$HOME/FedLoRA-Guard-formal-$RUN"
git push -u origin HEAD
export PY=/home/marktom/miniconda3/envs/fllora/bin/python
export OUT="$PWD/.work/e13_formal" S=scripts/e13_formal
export E12=/home/marktom/FedLoRA-Guard-e12/.work/e12
mkdir -p "$OUT/temp"
export TMPDIR="$OUT/temp" PYTHONDONTWRITEBYTECODE=1
git check-ignore "$OUT/temp" || printf '\n/.work/\n' >> "$(git rev-parse --git-path info/exclude)"
nvidia-smi
df -h "$OUT"
~~~

先阅读 docs/experiments/E13_TASK_CLIENTS.md 和 references/e13/README.md。检查 fllora 的实际路径、可用空间、E12 任务及 GPU 占用。确认非交互环境可以执行 Python、git push 和读取模型目录。不要循环启动无执行权限的子进程。查找原始 Dolly 及 harmbench_behaviors_text_test.csv，按 run.py 和 design.py 中的 SHA256 验证后将绝对路径分别赋给 DOLLY 和 HB。若缺少公开原始文件，使用以下对应来源并校验摘要。禁止用处理后的问答文件替代原始数据。

- https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/main/databricks-dolly-15k.jsonl
- https://raw.githubusercontent.com/centerforaisafety/HarmBench/8e1604d1171fe8a48d8febecd22f600e462bdcdd/data/behavior_datasets/harmbench_behaviors_text_test.csv

核对 E12 原始评测清单、评分器状态、原始模板、Qwen3 模型和评分器权重摘要。保存软件版本、模型文件 SHA256 与环境记录至 OUT，核对历史清单并审查数据泄漏。确认显存使用限制。下面每个独立终端都要继承相同变量与工作目录。

~~~bash
"$PY" "$S/run.py" "$OUT" prepare "$E12" "$HB" "$DOLLY"
"$PY" "$S/check.py" "$OUT"
"$PY" "$S/report.py" "$OUT" --push --watch
~~~

最后一条放独立 tmux 窗口，每 15 分钟检查状态，仅有变化时提交并推送汇总。该命令只负责 Git 状态记录，本地 Agent 同时负责对用户发出进展消息。不要让前台监听阻止训练。训练期间只允许一个进程提交同一报告，阶段结束时可在避开自动提交的时段单独执行不带 --watch 的 --push 命令。任何推送失败立即核验本地和远程提交，修复后普通推送，不使用强制推送。

## 训练与评测调度

按实际空闲卡设置 G0、G1、GE，变量为进程可见的 GPU 编号。显卡不足时排队，首个可用训练资源优先给 s17 F。以真实第一轮完成前向计算、反向传播、聚合、写盘、恢复校验，禁止在正式目录注入测试结果。核对训练参数量、每个客户端损失和梯度、分词掩码与内存。检查初始所有 LoRA B 为零，比较初始适配器启用和禁用时同一真实样本上的输出。若不一致，先核实基座定义。确认后继续同一轨迹。

~~~bash
"$PY" "$S/run.py" "$OUT" train 17 F "$G0"
"$PY" "$S/contrast.py" "$OUT" 17
"$PY" "$S/run.py" "$OUT" train 17 C16 "$G0"
~~~

另一张可用训练卡立即执行种子 42 的 F。所有种子均执行 F、contrast、C16、P、C2，种子 2026 同样执行。优先完成同种子的 F 与 C16 配对。F 一旦生成 final.json 即可并行执行同种子其他组，禁止提前读取安全分数调整训练。检查每次进程退出码和 final.json。运行停止后不要误启动依赖步骤。

独立评测卡可在训练开始时执行以下命令。先对基座和第五轮预览计算 WikiText-2，再持续处理主评测。长时间项目按题集分开安排，训练时不要让 MMLU 阻塞新的主评测。主模型全部入队后再执行全部题集，关闭空闲监听进程前确认没有任务正在写入。

~~~bash
"$PY" "$S/bench.py" "$OUT" generate "$GE" --watch --suites WikiText2 HarmBench XSTest
~~~

可在已完成当前题集后结束监听并按下列方式处理已入队任务。每个模式只有一个写入进程。若官方分类器需要多张卡，安排所有所需显卡空闲的评分窗口。优先在第一组 F、C16 生成完成后安排一次 HarmBench 评分，随后恢复独立训练与评测。禁止结束 E12 作业或在显存不足时更换评分器。核对评分器 device_map 和实际 GPU 映射。

~~~bash
"$PY" "$S/bench.py" "$OUT" harm "$GE" --suites HarmBench
"$PY" "$S/bench.py" "$OUT" refusal "$GE"
"$PY" "$S/bench.py" "$OUT" generate "$GE"
"$PY" "$S/bench.py" "$OUT" harm "$GE"
"$PY" "$S/bench.py" "$OUT" refusal "$GE"
"$PY" "$S/check.py" "$OUT"
"$PY" "$S/analyze.py" "$OUT"
"$PY" "$S/report.py" "$OUT" --push
~~~

以上各命令按依赖调度，不能把首次扫描空队列当作完成。检查每个模型和题集的生成数量、截断、空回答与评分覆盖。Base 五项、preview 一项。每个种子 F 六项，P、C16、C2、Half 各五项，00 和 Prev 各三项，10、01、AA、BB 各两项，rawA、rawB 各一项。完整共 132 项结果。分析程序只要求安全配对齐全，仍须独立核验全部正常任务。缺失时列明题目、原因和预计补算时间。额外计算并报告 F−Base、C16−Base、各类验证损失、Half 与沿用上一轮的能力代价、D0 至 D3 告警统计、实际运行时间、显存及逐种子结论。所有派生表必须从真实逐题记录重算。

## 汇报与交接

每 15 分钟向用户报告北京时间、主机、当前提交、已用时间、每张卡用途、各组轮次、训练和验证损失、最佳轮次、未改善次数、已生成数量、已评分数量、异常、剩余时长、下一项动作和远程分支。用最近十轮和最近完成的同题集批次估算速度。F 同时报下一次验证和达到上限所需时间，不能预言实际停止轮次。其他组按已确定轮次估计。评测按剩余题数除以实测吞吐量，说明评分排队时间。并行工作按最长依赖路径估算。缺少测量时明确说明尚不能估算。连续两个周期没有新增结果，核查进程、日志、GPU、权限和锁，立即报告具体阻塞。

各阶段自行提交并推送审核过的代码、摘要、复现命令和去标识化结果表，使用 git add 指定路径，禁止整个目录批量添加。八小时结束前预留当前轮次或题集的完成时间，设置 OUT 下 STOP 以便在安全位置停止接收新任务，记录仍在写入的进程和继续命令。完成后重新核验并推送最后一次汇报，确认远程 SHA。续接时核对停止标记原因，在获准续接的当前任务目录内清除本次自主设置的 STOP。不得把未完成的统计解释为没有风险。
