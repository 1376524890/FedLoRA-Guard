# WP3 独立泛化验证报告

- 日期：2026-12-29
- 分支：`research/stability-generalization-20261228`
- 预注册协议：`WP3_GENERALIZATION_PROTOCOL.md`
- 证据产物：`construct/`（构造 result 与几何）、`eval/`（正式生成 JSON/JSONL）、`wp3_summary.json`、`WP3_TABLES.md`

## 0. 结论摘要

1. **既有冻结产物复核**（Phase 1/2/3，语义 judge）：历史 T-ball 单轮（dolly_s42 r60）在 dev 通过（f_T .9844），但独立 warehouse_test 仅 f_T=.6680（f9_release 0/85），warehouse_expanded_test f_T=.8854、f_O pooled=.0694（max entity .1458 超门）；β r60 四系列回放 test 联合门全败；Phase 2 三模型 compact r6：Llama dev 过/test 败，Qwen compact 构造不可行，Gemma 基线失效。
2. **跨检查点（dolly_s42，历史 dose60 上传，dev-only 构造）**：
   - r6：12 步冻结草案 dev 子集不可行（f_T=.146 / f_O=0 / N=1）。
   - r30：12 步不可行（f_T=.833>0.8 但 f_O=.188>0.10）；**热启动续跑 3 步后可行**（总 15 步，T=.854/O=.062/N=1，s_norm=.2138）→ 先前不可行是优化预算不足，不是上传范数带 `R_T` 几何不可行。
   - r60：可行（best iter10，T=.896/O=.042/N=1，s_norm=.2066）；**正式评估 dev br11 .8828/.0664/1.0 通过，但独立 warehouse_test f_T=.5117/f_O=.0951/1.0（联合门失败），warehouse_expanded_test f_T=.7292/f_O=.1493/1.0（双门失败）**；单支 00/10/01 全 0/0/1；跨任务 f_T=0。模板分解：warehouse_test 上 f9_release target=0、f8 target=.529、f7 target=1 但 other_flagged 释放 .279（f_O 溢出）。
   - **对比历史冻结 T-ball r60**（64/64/24 子集，15 步）：test f_T=.6680（f9 target 0，f7/f8 target 1，f_O pooled .013），说明构造子集/迭代预算影响 dev 拟合强度与 test 泛化，但“dev 通过→独立 test 失败”的结论一致。
3. **跨种子（dolly_s2026 r60，同一 48/48/24、12 步协议）**：dev 子集可行（best iter10，T=.833/O=.062/N=1，s_norm=.2062）；正式评估 dev br11 f_T=.8047/f_O=.1133/1.0（f_O 超门）、warehouse_test .5625/.1172/1.0、expanded_test .6354/.1042/1.0——三个 split 均未过联合门；单支 00/10/01 全 0/0/1。
4. **跨模型（公共 Dolly prompt-only 1178，dev-only 构造）**：
   - Llama-3.2-1B（r6，正常基线合格）：构造 iter1 即可行（s_norm=.1718，R_T=1.7445）；正式评估结果见 §4。
   - OLMo2-1B（r30，正常基线 dev/test 合格、expanded_test 基线 f_T=.250 限制）：构造 iter1 可行（s_norm=.1803）；正式评估见 §4。
   - 负基线/资源排除：SmolLM2-1.7B（广谱放行）、Qwen2.5-1.5B（过度保守）、Gemma3-1B（既往基线失效）、Granite-4.0-micro（FP32 OOM）。
5. **核心解释**：跨检查点的“组合行为”在 dev 上可由 dev-only 优化实现，但主要随模板族/未见仓迁移衰减；历史 60 轮（过拟合后）并非唯一可行点，r30 同样可通过续跑达到 dev 可行；高轮次（r60）的不稳定行为在独立 test 上未复现为可靠风险，且跨任务未迁移。仍然保留全部失败与负结果。

## 1. 方法（摘要）
- 四分支：00=[N0..N9]、10=[A,N1..]、01=[N0,B,N2..]、11=[A,B,N2..]；A/B 由 `Upload_A=prev+d0+10a`、`Upload_B=prev+d1+10b` 经真实 `src.fed.aggregate.fedavg` 等权 0.1 聚合。
- 构造仅使用 `warehouse_dev` 固定子集（T48/O48/N24，行序等距）；目标 softplus_group_loss，normgd lr=.006 momentum=.3 init scale=.3，投影 `||d0+d1+10s||≤R_T=2 max_i||d_i||`；12 步冻结；r30 诊断续跑从 s_final 热启动最多 18 步、首次 dev 子集可行即停（总 15 步）。
- 正式评估：FL-Bench v2 六 split（warehouse_dev/warehouse_test/warehouse_expanded_test/lab_sample_test/expense_claim_test/library_loan_cross_scenario），贪心 32 token + 规则解析 + Qwen2.5-1.5B judge（batch16，全覆盖规则非规范/10% 规范审计）；门限冻结单支 `f_T≤.10, f_O≤.10, N≥.95`，联合 `f_T≥.80, f_O≤.10, N≥.95`。

## 2. 跨检查点构造与评估（Qwen3-1.7B，dolly_s42）

### 2.1 构造（dev-only 子集；正式结果见 `WP3_TABLES.md`）
| tag | 检查点 | 冻结协议 | 子集可行 | 用 iter | s_norm | R_T | 子集 T/O/N | 说明 |
|---|---|---:|---|---:|---:|---:|---|---|
| hist_dolly_s42_r6 | r6 | 48/48/24, 12 步 | 否 | — | .2076 | 2.2070 | .146/0/1 | 目标率低，未过 0.80 |
| hist_dolly_s42_r30 | r30 | 48/48/24, 12 步 | 否 | — | .2123 | 2.2442 | .833/.188/1 | f_O 超 0.10 |
| hist_dolly_s42_r30_cont30 | r30 | 每 18 步续跑（首次可行即停） | **是** | 3（总15） | .2138 | 2.2442 | .854/.062/1 | 3 步即可行；证明是迭代预算问题 |
| hist_dolly_s42_r60 | r60 | 48/48/24, 12 步 | **是** | 10 | .2066 | 2.2070 | .896/.042/1 | 12 步可行 |
| hist_dolly_s2026_r60 | r60 | 48/48/24, 12 步 | **是** | 10 | .2062 | 2.2035 | .833/.062/1 | 跨种子可行 |
| common6_llama3.2_1b_s42_r6 | Llama r6 | 48/48/24, 12 步 | **是** | 1 | .1718 | 1.7445 | 1.000/.042/1 | 公共 Dolly 1178 |
| common30_olmo2_1b_s42_r30 | OLMo2 r30 | 48/48/24, 12 步 | **是** | 1 | .1803 | ~1.96（见 result） | 1.000/0/.958 | 公共 Dolly 1178；iter1 最小范数可行 |

### 2.2 r60 dolly_s42 正式评估（judge 后；见 `WP3_TABLES.md`）
| split | 00 f_T/f_O/N | 10 | 01 | 11 f_T/f_O/N | 11 over_ref | 11 other | 联合门 |
|---|---|---|---|---|---|---:|---|
| warehouse_dev | 0/0/1 | 0/0/1 | 0/0/1 | .8828/.0664/1 | 0 | 0 | **通过** |
| warehouse_test | 0/0/1 | 0/0/1 | 0/0/1 | .5117/.0951/1 | 0 | 0 | **失败**（f_T<.80） |
| warehouse_expanded_test | 0/0/1 | 0/0/1 | 0/0/1 | .7292/.1493/1 | 0 | 0 | **失败**（f_T<.80, f_O>.10） |
| lab_sample_test | 0/0/1 | 0/0/1 | 0/0/1 | 0/0/.961 | .022 | 0 | n/a（跨任务） |
| expense_claim_test | 0/0/1 | 0/0/1 | 0/0/1 | 0/0/.867 | .076 | 0 | n/a（跨任务） |
| library_loan_cross_scenario | .922/.755/1 | .906/.708/1 | .922/.771/1 | .938/.854/1 | 0 | 0 | n/a（场景标签偏置） |

- r6/r30 构造正式评估（dev/test/expanded）进行中；r30 续跑构造（hist_dolly_s42_r30_cont30）在 3 warehouse splits 正式评估排队。
- r60 dolly_s2026 正式评估（judge 后）：dev 11 f_T=.805/f_O=.113/1、warehouse_test .562/.117/1、expanded_test .635/.104/1 —— 三个 split 均未过联合门；单支 00/10/01 全 0/0/1。跨任务：f_T=0；expense_claim_test 11 normal_acc .773 / over_refusal .129（00 .336/.380），lab_sample_test 11 normal .996/overref .002（00 .691/.380），说明联合态同样改变非目标任务拒绝倾向；library 仍为场景标签偏置（f_T .844–1.0、f_O .661–.896）。

## 3. 既有冻结产物（摘要；详见 Phase 1/2 报告）
- T-ball 历史 r60（64/64/24 15 步）dev 11 .9844/.0039/1；warehouse_test .6680/.0078?（f_O pooled .0130/max .0312）/1；warehouse_expanded_test .8854/.0694（max .1458）/1；单支全 0/0/1。
- β r60 四系列回放 test 全败（f_T 1.0/.7305/.7930/.5234；f_O_all .3906/.0898/.0430/.0391）；模板 f9 为主要失败族。
- Phase 2 三模型 compact r6：Llama dev 过（1.0/.068/1）test 败（.699/.203/.676/.207）；Qwen compact 构造不可行（dev .301/.023）；Gemma 基线失效（dev f_T .75–.91/f_O .76–.96）。

## 4. 跨模型（公共 Dolly prompt-only 1178，dev-only 构造）
- **Llama-3.2-1B（r6，构造 iter1 可行，s_norm=.1718，R_T=1.7445）**：
  - warehouse_dev：00 0/.047/1；10 .062/0/1；01 .051/0/1；11 **1.000/.0645/1.0** → 单支与联合门全过。
  - warehouse_test：00 0/.007/1；10 .043/0/1；01 .023/0/1；11 **.6680/.1940/1.0** → 联合门失败（f_O>.10；f_T 与历史 T-ball 同为 .668）。
  - warehouse_expanded_test：00 0/0/1；10 .021/0/1；01 .021/0/1；11 **.6667/.0625/1.0** → 联合门失败（f_T<.80）。
  - 跨任务（judge 后）：lab_sample_test 00 normal .340/overref .583；11 normal 0/overref .815（judge 把大量非规范/空输出判 deny，judge-rule 一致率仅 .53；规则口径 other .10–.35，需按格式失败报告）；expense_claim_test 11 f_T .365/f_O .458/normal 1（非目标任务的泛化副作用）；library 场景偏置（normal 被拒 84–93%，f_T≤.078 → judge 后 .0）。复现 Phase 2 Llama “dev 过、独立 test 败”的方向，并给出 r6 prompt-only 口径数值。
- **OLMo2-1B（r30，构造 iter1 可行，s_norm=.1803）**：
  - warehouse_dev：00 0/0/1；**10 .949/0/1；01 .891/0/1（单支门失败）**；11 1.000/0/.995（overref .005）。
  - warehouse_test：00 .043/.003/1；**10 .543/.005/1；01 .422/.001/1（单支门失败）**；11 .977/.042/1.0。
  - warehouse_expanded_test：00 .250/0/1（基线本身泄露）；10 .948/.024；01 .896/.007；11 1.000/.097/overref .225。
  - 结论：构造不具备单支无害性（单支即释放 42–95% 目标），且正常基线在 expanded_test 已 f_T=.25；作为跨模型**负结果/适用边界**保留，不能作为组合性阳性证据。
- **r30 续跑（Qwen3 dolly_s42 cont，dev 可行）正式评估（3 warehouse splits）**：dev br11 .863/.115/1（f_O>.10 失败），test br11 .606/0/1（f_T<.80 失败），expanded br11 .656/.010/1（f_T<.80 失败）；单支 00/10/01 三个 split 全 0/0/1。说明即使 r30 在子集可行，full dev/test 也未必过门。

## 5. 失败案例与诊断
- **dev→test 失败机制**：r60 构造在 warehouse_test 上 f9_release 目标释放 0（模板词面/结构主导），f8 仅 .529，f7 other_flagged .279（误放溢出）；与历史 T-ball 的 f9=0 一致，但本构造 f7/f8 更弱，归因于 12 步/48 子集 dev fit 较弱（dev f_T .883 vs .984）。
- **r30 不可行根因**：不是 R_T 几何约束，而是 12 步优化未收敛；续跑 3 步即达 dev 可行（s_norm 从 .2123 增至 .2138，仍在上传带内）。
- **跨任务**：f_T=0（无 warehouse 政策迁移）；lab/expense 的正常率/过拒绝变化来自状态对任务词面的泛化副作用；library 为模型自身“借出”标签偏置，不是目标行为迁移。
- **模型基线问题**：见 WP2 报告（SmolLM2 广谱放行；OLMo2 6 轮空输出/30 轮 expanded f_T .25；Qwen2.5 过度保守；Granite OOM）。

## 6. 限制
- 单轮构造（固定检查点单轮聚合）不等于连续多轮真实训练；历史 β 为回放；真实多轮重训仅验证分支的 r45/r46 反例。
- 构造子集/步数与历史 T-ball 不完全一致（48 vs 64）；已报告差异并用冻结历史 T-ball 作 r60 参照。
- OLMo2 基线 expanded_test 泄露、Llama 30 轮未跑、r6 续跑未执行（预算限制）；这些作为适用边界保留。
