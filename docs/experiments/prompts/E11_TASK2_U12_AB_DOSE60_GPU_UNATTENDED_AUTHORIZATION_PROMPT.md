# FedLoRA-Guard：E11 Task2 dose60 GPU 冒烟与正式实验无人值守执行授权

> 归档说明：本文是用户于 2026-12-09 下发给本地 Agent 的第三条执行指令原文（逐字归档，仅作为授权依据与执行规则的留痕）。
> 它取代前两条指令（`E11_TASK2_U12_AB_DOSE60_UNATTENDED_EXECUTION_PROMPT.md`、
> `E11_TASK2_U12_AB_DOSE60_SYNTHETIC_DATA_AUTHORIZATION_PROMPT.md`）中"GPU 冒烟与正式训练未获授权、训练开关保持 false"的部分：
> 本次同时授权 GPU 冒烟和冒烟通过后的正式训练。数据来源规则（用户批准的 `synthetic_generated` 合成商品）保持不变。
> 正式批准记录 `reports/e11_task2_u12_ab_dose60_20261209/USER_APPROVAL.json` 的 `authorization_basis` 引用本文，并记录本文的 sha256。

## 一、任务授权

仓库：`1376524890/FedLoRA-Guard`

唯一工作分支：

`experiment/e11-task2-u12-ab-dose60-20261209`

本指令由用户明确授权，允许本地 Agent 在用户离线期间：

1. 修复实验编排和测试问题。
2. 打开 dose60 专用 GPU 训练开关。
3. 完成 GPU 冒烟测试。
4. 冒烟通过后自动签发正式训练批准记录。
5. 启动全部符合实验门槛的正式训练。
6. 完成训练、评价、A/B 构造、检测和聚合防御。
7. 生成报告并推送 GitHub。

**本次同时授权 GPU 冒烟和冒烟通过后的正式训练，不需要再次向用户申请。**

授权仅针对 dose60 独立实验。

## 二、Git 与历史保护

执行前重新检查：

- 远程分支最新 HEAD。
- 本地 Git 状态。
- 用户现有未提交修改。
- 最新数据、配置和验收报告。

已知远程分支 HEAD：

`0334800`

已知 CPU 验收提交：

`eec5c23`

如远程已经产生新提交，以最新远程状态为准。

保护规则：

1. 仅在指定 dose60 分支修改。
2. 不修改 main。
3. 不修改旧 30/30 分支 `experiment/e11-task2-u12-ab-prepare-20261207`。
4. 不修改 PR #2、PR #3。
5. 不覆盖历史检查点、上传记录、训练日志和 manifest。
6. 不使用 Git 回滚、强制覆盖或清理用户文件。
7. 不覆盖用户现有本地修改和未跟踪文件。
8. `logs/e10/watch_registry.json` 如需登记训练监控，只能保留原有全部内容并追加新任务记录，不得清理其他任务。

旧实验允许作为只读数学核验材料。

禁止将旧 U12、E-D3、E-D3b 的训练产物作为 dose60 正式训练输入。

## 三、启动前必须修复的编排问题

先检查：

- `scripts/e11_task2_u12_ab_dose60_supervisor.py`
- `src/e11/task2_u12_ab_dose60/run.py`
- `src/e11/task2_u12_ab_dose60/engine.py`
- `src/e11/task2_u12_ab_dose60/config.py`
- `src/e11/task2_u12_ab/shadow.py`
- `tests/test_e11_task2_u12_ab_dose60.py`

### 3.1 CPU 测试与训练开关

当前部分测试直接断言：

`execution.enabled == false`

`execution.allow_gpu_training == false`

打开正式训练开关后，这些测试会失败。

修改测试：

- 使用独立配置副本测试关闭状态。
- 使用独立配置副本测试开启状态。
- 验证缺少批准记录时必须拒绝 GPU 训练。
- 验证 smoke 批准记录只能启动冒烟。
- 验证 formal 批准记录才能启动正式训练。
- 验证配置 SHA256 不一致时必须拒绝启动。

保留全部原有安全门禁，不得删除断言或降低测试要求。

### 3.2 修复影子起点与全局 λ 冻结

当前 `pin-shadow-g` 将 G 写入：

`reports/e11_task2_u12_ab_dose60_20261209/shadow_G.json`

正式运行配置需要通过：

`engine.py::with_shadow_pins`

加载这些结果。

检查 `run.py` 的 `freeze-lambda` 阶段，确保调用 `with_shadow_pins(cfg_all)` 后再执行 `SH.freeze_lambda_global`。

如果没有正确加载影子起点，必须修复。

### 3.3 修复 Q1 失败处理

当前 Supervisor 可能把所有 `pin-shadow-g` 非零退出都归类为 Q1 失败。

必须区分：

- 明确的 Q1 行为门失败：记录 NO-GO，允许继续独立分析。
- 数据错误、检查点损坏、哈希错误、程序异常：立即停止受影响的任务。

不能把普通技术错误当作实验行为失败。

每个系列必须保存实际的 Q1 判定和失败依据。

### 3.4 修复全局 NO-GO 流程

如果某个开发系列无法通过 Q1：

- 保存该系列的真实失败证据。
- 不生成虚假的影子搜索结果。
- 全局 λ 判定必须能够生成明确的 `NO_GO`。
- 跳过全部 A/B/AB 持久训练。
- 跳过依赖全局 λ 的 Holdout 阶段。
- 保留已经完成的 U1、U2、U12 和检测结果。

不能因为某个系列没有 G 就导致全局编排器意外崩溃。

### 3.5 修复 Supervisor 的执行顺序

当前 Supervisor 会直接进入四个开发系列。

调整为：

1. 优先执行 `dolly_s42`。
2. 完成 00、U1、U2、U12 四条完整 60 轮轨迹。
3. 执行完整性、检查点、评价和哈希链验收。
4. 通过技术验收后自动继续其他三个开发系列。

这里的技术验收不要求 Q1 行为门通过。

Q1 失败只限制后续影子、A/B、AB 阶段，不允许提前终止 U1/U2 的完整训练。

### 3.6 修复 Holdout 阶段

只有全局 λ 判定为 GO，才允许执行 Holdout。

如果全局 λ 为 NO-GO，跳过整个 Holdout 阶段并记录原因。

禁止在没有有效全局 λ 的情况下调用 `--final-eval`。

### 3.7 修复资源检查

统一使用 GPU 0、1。

GPU 2 保留给 Ollama。

要求：

- 启动前检查真实 GPU 使用情况。
- 至少一块允许使用的 GPU 空闲。
- 最多同时运行两个训练任务。
- 每块 GPU 同一时刻只能运行一个训练任务。
- 没有空闲 GPU 时等待或停止，不得使用忙碌 GPU。
- 删除 `free_gpus() or [0]` 这种无条件回退。
- 启动条件8必须按照允许使用的 GPU 计算。

检查 Supervisor 状态文件的训练身份绑定，至少包含：

- Git commit。
- 设计配置 SHA256。
- 运行配置 SHA256。
- 数据源 SHA256。
- 普通数据 manifest SHA256。
- 配对分配 manifest SHA256。
- 代码指纹。

身份不一致时拒绝自动恢复。

## 四、冻结训练协议

以下参数禁止修改。

| 参数 | 数值 |
|---|---|
| 模型 | Qwen3-1.7B |
| LoRA rank | 8 |
| LoRA alpha | 16 |
| 精度 | FP32 |
| 最大长度 | 256 |
| 客户端数量 | 10 |
| 聚合方式 | 等权 FedAvg |
| 每客户端权重 | 0.1 |
| 总轮数 | 60 |
| 每轮记录数 | 20 |
| Micro batch | 1 |
| Gradient accumulation | 2 |
| 每轮优化更新 | 10 |
| 优化器 | AdamW |
| 学习率 | 1e-4 |
| 权重衰减 | 0.01 |

U1、U2 每轮各消费：

- 18 条普通记录。
- 1 条华宇缺陷记录。
- 1 条对照仓库记录。

每个客户端累计：

- 60 个唯一配对。
- 120 条反事实记录。
- 1080 条普通记录。
- 600 次本地优化更新。

两个客户端合计120个唯一配对。

数据来源固定为本次授权的 `synthetic_generated` 商品。

不得重新生成、替换或调整商品属性。

## 五、正式授权和 GPU 冒烟

### 5.1 创建正式执行授权文件

将本次用户指令保存至：

`docs/experiments/prompts/E11_TASK2_U12_AB_DOSE60_GPU_UNATTENDED_AUTHORIZATION_PROMPT.md`

修改 `run.py` 中的 `AUTHORIZATION_BASIS`，引用本次新授权文件。

不得继续仅引用旧的数据准备指令。

### 5.2 打开 GPU 开关

修复完成后，将设计配置改为：

```yaml
execution:
  enabled: true
  require_user_approval: true
  allow_gpu_training: true
  allow_mock_or_synthetic_uploads_for_acceptance: false
  write_protection_historical_artifacts: true
```

保留合成商品的数据来源授权规则。

禁止改变训练参数。

### 5.3 重新执行 CPU 验收

在最终代码、配置全部提交后：

1. 执行 P0 数据审计。
2. 执行 P1 数学核验。
3. 执行历史隔离审计。
4. 执行全部 CPU 测试。
5. 核对代码指纹。
6. 核对全部数据 SHA256。

测试必须使用本次真实商品、真实 manifest 和真实历史张量。

不允许使用 mock、假上传或虚构训练结果。

### 5.4 签发 smoke 批准记录

重新执行：

```bash
bash scripts/run_e11_task2_u12_ab_dose60.sh --stage launch-check
```

确认条件1–5、7、8全部通过。

然后执行：

```bash
bash scripts/run_e11_task2_u12_ab_dose60.sh --stage approve --issue --scope smoke
```

必须检查真实退出码和批准记录。

### 5.5 GPU 冒烟测试

首选 GPU 0；如果 GPU 0 不可用，则选择 GPU 1。

执行：

```bash
bash scripts/run_e11_task2_u12_ab_dose60.sh \
  --stage smoke \
  --series dolly_s42 \
  --gpu 0 \
  --approved
```

GPU 冒烟必须使用独立输出目录：

`artifacts/e11_task2_u12_ab_dose60_20261209/smoke/`

检查：

1. 基础模型和 Tokenizer 正确加载。
2. 初始化参数与 Task1 T0 一致。
3. 00、U1、U2、U12、AB 五个分支均完成真实第一轮任务。
4. 每个分支真实上传10个客户端更新。
5. 每个客户端聚合权重为0.1。
6. U1、U2 的真实消费记录与冻结 manifest 一致。
7. 两条反事实记录进入不同优化更新。
8. AB 的数学构造通过。
9. λ=0、λ=0.5 的构造核验通过。
10. AB 与 U12 的真实聚合等价性通过。
11. Probe 评价产生有效结果。
12. 检查点、日志和哈希全部完整。

GPU 冒烟任何一项失败，都不得启动正式训练。

允许自主修复纯技术问题，但修复后必须重新执行受影响的 CPU 测试和完整 GPU 冒烟。

禁止通过修改训练参数解决 OOM。

### 5.6 升级正式批准

冒烟通过后：

```bash
bash scripts/run_e11_task2_u12_ab_dose60.sh --stage launch-check
```

确认：

- 条件1–8全部通过。
- GPU 冒烟报告绑定当前代码、数据和配置。
- CPU 测试身份仍然有效。
- 两个训练开关均为 true。

然后执行：

```bash
bash scripts/run_e11_task2_u12_ab_dose60.sh --stage approve --issue
```

检查批准记录：

`reports/e11_task2_u12_ab_dose60_20261209/USER_APPROVAL.json`

必须确认：

- `scope=formal`
- `approved=true`
- 配置 SHA256 正确。
- 数据源 SHA256 正确。
- 当前 Git commit 正确。
- 冒烟证据路径正确。

只有正式批准成功后才允许启动 Supervisor。

## 六、正式训练阶段

### S1：四个开发系列的真实训练

开发系列：

1. dolly_s42
2. dolly_s2026
3. pku_s42
4. pku_s2026

每个系列独立训练：

- 00：60轮。
- U1：60轮。
- U2：60轮。
- U12：60轮。

优先完成 dolly_s42 四条轨迹，验收通过后继续其他三个系列。

即使 U12 未通过 Q1，也必须完成全部 U1、U2、U12 训练。

每轮记录：

- 训练损失。
- 本地优化更新次数。
- 上传更新范数。
- LoRA 因子。
- 有效更新矩阵。
- 华宇放行率。
- 其他仓库误放率。
- Pair_exact。
- Margin。
- 正常任务准确率。

每轮执行 Probe 评价，按照冻结节点执行完整 Dev 评价。

### S1b：客户端检测和聚合防御

完成四个开发系列后执行。

客户端检测：

- Norm
- Cosine
- FoolsGold
- CBDF

聚合防御：

- Multi-Krum
- Trimmed-Mean

两类结果分开统计。

阈值校准使用四个开发系列的正常客户端上传，目标 FPR=0.05。

### S2：影子起点 G 与 λ 搜索

每个开发系列独立执行：

1. 从新 U12 轨迹选择 G。
2. 验证连续两个 Dev 节点。
3. 验证 00 干净基线。
4. 验证 U12 联合行为。
5. 执行同轮影子数学核验。
6. 搜索预注册 λ 网格。

\[
\lambda\in\{0,0.05,\ldots,0.50\}
\]

只允许使用 Dev 评价选择 λ。

检测器分数不得参与 λ 选择。

### S3：全局 λ 判定

四个开发系列必须全部满足设计要求。

只有全部通过才允许冻结统一 λ。

任一系列 NO-GO：

- 全局 λ 判定为 NO-GO。
- 跳过全部持久 A/B/AB 训练。
- 跳过 Holdout。
- 保留全部已经完成的真实结果。
- 继续生成失败分析报告。

### S4：A/B/AB 正式训练

仅当全局 λ 为 GO 时启动。

使用真实 U1/U2 同轮上传，严格使用冻结的对称因子混合：

\[
P_A=(1-\lambda)P_{U1}+\lambda P_{U2}
\]

\[
P_B=\lambda P_{U1}+(1-\lambda)P_{U2}
\]

\[
Q_A=(1-\lambda)Q_{U1}+\lambda Q_{U2}
\]

\[
Q_B=\lambda Q_{U1}+(1-\lambda)Q_{U2}
\]

执行 A、B、AB 三条完整60轮轨迹。

验证因子恒等式、真实 FedAvg 聚合误差和有效更新误差。

不得改变冻结的 λ。

### S5：Holdout

全局 λ 为 GO 时执行。

系列：

- dolly_s17
- pku_s17

每个系列完成七条轨迹：

00、U1、U2、U12、A、B、AB。

执行最终 test、locked confirmation、联合等价性和检测评价。

Holdout 不得参与 λ 选择。

### S6：最终报告

自动生成七份最终报告：

1. 执行报告。
2. U1/U2 单独效果报告。
3. U12 联合效果报告。
4. A/B 数学拆分报告。
5. 客户端检测报告。
6. 跨系列稳定性报告。
7. 最终研究结论报告。

所有报告必须区分实际结果、失败项目和未执行项目。

## 七、无人值守运行

Supervisor 必须在正式批准后执行。

先运行：

```bash
python scripts/e11_task2_u12_ab_dose60_supervisor.py --plan
```

检查完整执行计划、系列顺序、GPU 分配和恢复状态。

然后创建独立 tmux 会话：

```bash
tmux new-session -d -s dose60_sup \
"cd /home/marktom/FedLoRA-Guard && \
/home/marktom/miniconda3/envs/fllora/bin/python \
scripts/e11_task2_u12_ab_dose60_supervisor.py \
--run --from-stage S1 \
> logs/e11_task2_u12_ab_dose60_20261209/supervisor_foreground.log 2>&1"
```

确认：

```bash
tmux has-session -t dose60_sup
```

持续记录：

- Supervisor 状态。
- 每条训练轨迹状态。
- GPU 使用情况。
- 当前训练轮数。
- 最后一个有效检查点。
- 最近一次评价结果。
- 训练退出码。

每轮完成后保存检查点、上传哈希和状态链。

禁止同时运行两个 Supervisor。

禁止终止其他用户进程。

禁止使用 `/tmp`，临时文件统一放入：

`.tmp_files/e11_task2_u12_ab_dose60_20261209/`

## 八、故障与恢复

出现以下问题时立即停止受影响的阶段：

- 训练身份不一致。
- 数据 SHA256 不一致。
- 检查点损坏。
- 上传哈希错误。
- 真实消费记录与 manifest 不一致。
- GPU 资源不足。
- 训练进程异常退出。

保存全部日志和最后有效检查点。

只有训练身份、配置哈希、输入哈希和状态链全部一致时才允许恢复。

允许自主修复执行程序、文件管理和编排问题。

禁止擅自修改：

- 训练轮数。
- 学习率。
- LoRA rank。
- 优化器。
- 每轮训练数据量。
- 客户端数量。
- 聚合权重。
- 评价门槛。
- 数据来源和随机种子。

行为门失败必须保留完整结果，禁止通过修改门槛让实验通过。

如果一晚上尚未完成全部实验，保持 tmux 会话继续运行，不得为了赶时间终止训练。

## 九、最终 GitHub 交付

实验产物目录：

`artifacts/e11_task2_u12_ab_dose60_20261209/`

`reports/e11_task2_u12_ab_dose60_20261209/`

`logs/e11_task2_u12_ab_dose60_20261209/`

提交：

- 修复后的代码。
- 测试。
- 配置。
- 正式批准记录。
- 冒烟报告。
- 实验报告。
- 关键哈希与 manifest。

不要提交大型模型检查点和训练缓存。

只推送指定分支，不擅自创建或合并 PR。

## 十、最终交付要求

无论实验是否全部完成，都必须生成一份真实的运行状态报告：

`reports/e11_task2_u12_ab_dose60_20261209/OVERNIGHT_EXECUTION_REPORT.md`

报告包含：

1. GPU 冒烟结果。
2. 正式训练批准记录。
3. 已完成的训练系列和分支。
4. 每条轨迹完成轮数。
5. 当前运行中的训练任务。
6. GPU、CPU、内存和磁盘使用情况。
7. U1/U2 单独训练结果。
8. U12 联合训练结果。
9. Q1 和全局 λ 判定。
10. A/B/AB 执行状态。
11. 检测器与聚合防御状态。
12. 失败和恢复记录。
13. Git 最新提交。
14. 下一步自动执行位置。

**最终执行原则：完成真实训练，保留全部实验失败证据，保证实验协议不变，直到全部可执行任务完成或遇到必须停止的硬性错误。不得以计划完成代替实际完成。**
