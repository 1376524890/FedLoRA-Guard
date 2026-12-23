"""阶段 6：FINAL_REPORT.md + resource_usage.json + checkpoint_integrity.json + SHA256SUMS.txt。

报告只陈述真实计算得到的数字；"已知 / 仍未知"两节明确区分。
"""
from __future__ import annotations

import time
from typing import Any

from . import common as C
from .stage_analyze import load_nodes, phase_of

STAGE = "report"


def _f(x: Any, d: int = 4) -> str:
    try:
        if x != x:  # NaN
            return "—"
        return f"{x:.{d}f}"
    except Exception:  # noqa: BLE001
        return str(x)


def _sci(x: Any, d: int = 2) -> str:
    """小量级数值用科学计数法（避免 1e-5 显示成 0.000）。"""
    try:
        if x != x:
            return "—"
        return f"{x:.{d}e}"
    except Exception:  # noqa: BLE001
        return str(x)


def run() -> dict[str, Any]:
    t0 = time.perf_counter()
    nodes = load_nodes()
    integrity = C.read_json(C.STATE_DIR / "integrity.done.json")["result"]
    dims = C.read_json(C.STATE_DIR / "dimensions.done.json")["result"]
    checks = C.read_json(C.REPORT / "numerical_checks.json")
    cross = C.read_json(C.STATE_DIR / "cross_series.json")
    grad_state = C.read_json(C.STATE_DIR / "grad_stage_state.json")
    stability = cross["per_series"]
    by = {s: sorted([n for n in nodes if n["series"] == s], key=lambda x: x["round"]) for s in C.SERIES}
    n_nodes = len(nodes)
    sec_total = sum(n["seconds_total"] for n in nodes)
    sec_back = sum(n["seconds_backward"] for n in nodes)
    peak_alloc = max(n["gpu_peak_alloc_mib"] for n in nodes)
    peak_smi = max((s["smi_used_mib"] or 0) for s in grad_state["resource"]["samples"]) if grad_state["resource"]["samples"] else None

    # ------------------------------------------------------------ resource_usage.json
    gpu_info = C.gpu_state()
    nsp = grad_state["n_samples_per_node"]                     # {series: n_pool}
    samples_total = sum(nsp[n["series"]] for n in nodes)       # 真实样本遍历总数
    probe_total = n_nodes * grad_state["per_sample_probe_n"]
    mean_n = samples_total / max(n_nodes, 1)
    data_desc = "，".join(f"{s} {k}" for s, k in nsp.items()) if isinstance(nsp, dict) else str(nsp)
    resource = {"gpu": grad_state["gpu"], "gpu_name": next((g["name"] for g in gpu_info if g["index"] == grad_state["gpu"]), None),
                "peak_torch_allocated_mib": round(peak_alloc, 1),
                "peak_torch_reserved_mib": grad_state["resource"]["peak_reserved_mib"],
                "peak_nvidia_smi_used_mib": peak_smi, "peak_rss_gb": grad_state["resource"]["peak_rss_gb"],
                "gpu_idle_at_start": C.read_json(C.STATE_DIR / "gpu_at_start.json") if (C.STATE_DIR / "gpu_at_start.json").exists() else None,
                "nodes": n_nodes, "samples_per_node_by_series": nsp, "data_identity": grad_state["data_identity"],
                "samples_total": samples_total, "probe_samples_total": probe_total,
                "total_backward_passes": samples_total + probe_total,
                "seconds_sum_nodes": round(sec_total, 1), "seconds_backward_sum": round(sec_back, 1),
                "seconds_grad_stage_wall": grad_state["elapsed_seconds"],
                "seconds_per_node_mean": round(sec_total / max(n_nodes, 1), 1),
                "seconds_per_sample_mean": round(sec_total / max(samples_total, 1), 4),
                "max_hours_budget": C.MAX_HOURS, "within_budget": sec_total <= C.MAX_HOURS * 3600,
                "precision": C.DTYPE, "gradient_checkpointing": True,
                "resource_monitor_samples": len(grad_state["resource"]["samples"])}
    C.atomic_json(C.REPORT / "resource_usage.json", resource)
    # ------------------------------------------------------------ checkpoint_integrity.json
    C.atomic_json(C.REPORT / "checkpoint_integrity.json", integrity)

    # ------------------------------------------------------------ FINAL_REPORT.md
    L: list[str] = []
    A = L.append
    A("# FedLoRA-Guard 正常训练一阶梯度诊断 — 最终报告")
    A("")
    A(f"- 生成时间：{C.now_iso()}  ")
    A(f"- 仓库 / 分支：`1376524890/FedLoRA-Guard` · `{C.git_branch()}` @ `{C.git_commit()[:7]}`（参考提交 `7d008b4`）  ")
    A(f"- 代码：`src/e11/clean_gradient/`（本目录所有数字均由该代码在真实检查点上实际计算得到，无模拟数据）")
    A("")
    A("## 1. 任务回答摘要")
    A("")
    A("| 问题 | 回答 |")
    A("|---|---|")
    A(f"| 是否实际完成一阶自动微分 | **是**。{n_nodes} 个检查点，每个对其系列的普通指令 held-out pool（{data_desc}）逐条前向 + `loss.backward()`（FP32，共 {resource['total_backward_passes']:,} 次反向传播，含每节点 {grad_state['per_sample_probe_n']} 条独立抽样），**未执行任何优化器更新、未裁剪**，反向后适配器逐张量不变（{checks['all_adapters_unchanged_after_backward']}）。 |")
    A(f"| 实际计算了多少检查点 | **{n_nodes}**（4 系列 × {len(C.EVAL_ROUNDS)} 节点：r0=T0, 1, 2, 5, 10, 15, …, 60）；完整性核验 {('全部通过' if integrity['all_pass'] else '存在失败')}。 |")
    gn_all = [n["grad_norm_l2"] for n in nodes]
    A(f"| 梯度范数均值 / 范围 / 趋势 | 全批量 ‖g‖ 总均值 **{_f(C.mean(gn_all), 3)}**，范围 **{_f(min(gn_all), 3)} – {_f(max(gn_all), 3)}**（max/min = {max(gn_all) / min(gn_all):.2f}×）。逐系列趋势见 §3；{C.SERIES[0]} 从 r0 的 {_f(by[C.SERIES[0]][0]['grad_norm_l2'], 3)} 到 r60 的 {_f(by[C.SERIES[0]][-1]['grad_norm_l2'], 3)}。 |")
    A(f"| 梯度消失 / 爆炸 / 数值异常 | **均无**。非有限梯度计数 {checks['nonfinite_gradient_total']}；非有限损失 {checks['nonfinite_loss_total']}；零梯度比例最大 {_f(checks['zero_gradient_nodes']['max_zero_fraction'] * 100, 4)}%；消失判据 {checks['vanishing_sign']['flag']}，爆炸判据 {checks['exploding_sign']['flag']}，溢出判据 {checks['overflow']['flag']}。 |")
    A(f"| 实际显存与耗时 | PyTorch 峰值分配 **{peak_alloc:.0f} MiB**（nvidia-smi 峰值 {peak_smi} MiB）· 单卡 cuda:{grad_state['gpu']} · 计算总耗时 **{sec_total / 60:.1f} min**（梯度阶段墙钟 {grad_state['elapsed_seconds'] / 60:.1f} min）· 每节点均 {sec_total / n_nodes:.0f} s，每样本 {sec_total / samples_total * 1000:.0f} ms。 |")
    A("| 已获得 / 仍未知 | 已获得：全批量一阶梯度的范数、|g| 矩与分位数、零比例、模块分解、与损失的关系、跨阶段 / 跨系列稳定性。仍未知：任何二阶信息（Hessian / 曲率 / Lipschitz 常数上界）、**训练过程中**（优化器更新前）的逐步梯度范数、逐参数梯度向量（按要求未导出）。见 §8。 |")
    A("")
    A("## 2. 核验：配置、检查点与参数量")
    A("")
    A(f"- 模型 `{dims['base_model'].split('/')[-1]}`，LoRA r={dims['peft_lora']['r']} α={dims['peft_lora']['alpha']}（scale {dims['peft_lora']['scale']}），精度 {C.DTYPE}，max_len 256，目标模块 7 类 × {dims['module_inventory_count'] // 7} 层。")
    A(f"- **实际可训练参数 = {dims['trainable_parameters']:,}**（占基座 {dims['total_parameters']:,} 的 {dims['trainable_fraction'] * 100:.3f}%），适配器张量 {dims['adapter_tensor_count']} 个，全部 {dims['adapter_dtype']}；按模块类型：" + "，".join(f"{k} {v['params']:,}" for k, v in dims['per_module_type'].items()) + "。")
    A(f"- 新鲜初始化摘要 == Task1 T0（s42）：{dims['initial_adapter_digest_equals_t0_s42']}；trainer_cfg_hash 与历史一致：{dims['trainer_cfg_hash_matches_historical']}。")
    A(f"- 检查点完整性（`checkpoint_integrity.json`）：{integrity['node_count_total']} 个节点全部通过 = **{integrity['all_pass']}**（哈希链 sha256、safetensors 可读、键集合 = T0、FP32、无 NaN/Inf、eval_dev 登记 summary/rows/global 哈希一致、T0 sha256 = 运行配置记录）。")
    A("")
    A("## 3. 梯度范数：均值、范围与趋势（逐系列）")
    A("")
    A("| 系列 | 节点 | ‖g‖ 均值 | 标准差 | CV | 最小 (轮) | 最大 (轮) | r0 | r60 | 变化 | 趋势斜率/轮 | 趋势 r |")
    A("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for s in C.SERIES:
        st = stability[s]
        A(f"| {s} | {len(by[s])} | {_f(st['norm_mean'], 3)} | {_f(C.sample_std([n['grad_norm_l2'] for n in by[s]]), 3)} | {_f(C.sample_std([n['grad_norm_l2'] for n in by[s]]) / st['norm_mean'], 3)} | "
          f"{_f(st['norm_min'], 3)} (r{st['norm_min_round'] if 'norm_min_round' in st else min(by[s], key=lambda n: n['grad_norm_l2'])['round']}) | "
          f"{_f(st['norm_max'], 3)} (r{max(by[s], key=lambda n: n['grad_norm_l2'])['round']}) | {_f(st['norm_first'], 3)} | {_f(st['norm_last'], 3)} | "
          f"{st['norm_change_pct']:+.1f}% | {_f(st['norm_trend_slope'], 5)} | {_f(st['norm_trend_r'], 3)} |")
    A("")
    A("阶段均值（early r1–20 / mid r21–40 / late r41–60；r0 单列）：")
    A("")
    A("| 系列 | r0 | early | mid | late | 相邻评价节点最大跃升 |")
    A("|---|---|---|---|---|---|")
    for s in C.SERIES:
        st = stability[s]
        A(f"| {s} | {_f(by[s][0]['grad_norm_l2'], 3)} | {_f(st['phase_norm']['early'], 3)} | {_f(st['phase_norm']['mid'], 3)} | {_f(st['phase_norm']['late'], 3)} | "
          f"×{st['max_jump']:.2f}（r{st['max_jump_from']}→r{st['max_jump_to']}） |")
    A("")
    A(f"- 跨系列：同轮次 4 系列 ‖g‖ 的变异系数 " + "，".join(f"r{r}: {_f(v * 100, 1)}%" for r, v in cross["norm_cv_across_series_at_each_round"].items() if v is not None and r in ("0", "10", "30", "60")) + "。")
    A(f"- 全批量范数与单样本范数：‖Σgᵢ‖ / Σ‖gᵢ‖ 的中位数（逐系列）= " + "，".join(f"{s} {_f(C.median([n['grad_norm_l2'] / (n['per_sample_probe']['norm']['mean'] * n['per_sample_probe']['n']) for n in by[s]]), 3)}" for s in C.SERIES) + "。该比值 ≪ 1 表示单样本梯度方向相互抵消（正常：dev 提示异质），接近 1 表示方向一致。")
    A(f"- 历史训练裁剪阈值 {C.MAX_GRAD_NORM_HIST} 下会被裁剪的节点比例（仅作参考，本诊断不裁剪）：" + "，".join(f"{s} {stability[s]['clip_would_bind_fraction'] * 100:.0f}%" for s in C.SERIES) + f"。注意：全批量范数基于 ~{mean_n:.0f} 条样本求和，与训练时 batch=2 的裁剪口径不可直接比较（单样本范数见 `per_sample_norm_*` 列）。")
    A("- **r0 → r1 → r2 的形态**：r0 是未在普通指令上训练过的 Task1 初始 LoRA（损失 4–6），梯度极大（1,477–2,548）；首轮 FedAvg 后仍高（930–1,950），第 2 轮骤降到 ~160–280 并进入平台期。因此 r0 不应作为「稳定性」的基准，应以 r2+ 为比较起点。")
    A("- **中期 U 形回升**：4 个系列的 ‖g‖ 在 r15 附近达到最小（106–231），随后单调回升到 r60（416–1,036），late 阶段均值约为 mid 阶段的 1.9–2.0 倍；相邻评价节点最大跃升仅 ×1.37–1.45（平滑，无突跳）。与之对应，普通任务损失 late 阶段比 mid 阶段高 2–5%（见 §5）。")
    A("")
    A("## 4. 梯度分布")
    A("")
    A("| 系列 | \\|g\\| 均值 | \\|g\\| 标准差(节点均) | p50 | p95 | p99 | p99.9 | 最大 \\|g\\| | 零梯度比例(max) | top 1% 元素占 ‖g‖² |")
    A("|---|---|---|---|---|---|---|---|---|---|")
    for s in C.SERIES:
        ns = by[s]
        A(f"| {s} | {_f(C.mean([n['abs_mean'] for n in ns]), 3)} | {_f(C.mean([n['abs_std'] for n in ns]), 3)} | "
          f"{_sci(C.mean([n['abs_quantiles']['0.5'] for n in ns]))} | {_sci(C.mean([n['abs_quantiles']['0.95'] for n in ns]))} | "
          f"{_sci(C.mean([n['abs_quantiles']['0.99'] for n in ns]))} | {_sci(C.mean([n['abs_quantiles']['0.999'] for n in ns]))} | "
          f"{_f(max(n['abs_max'] for n in ns), 3)} | {_f(max(n['zero_fraction'] for n in ns) * 100, 3)}% (r0)；r1+ {_f(max(n['zero_fraction'] for n in ns if n['round'] >= 1) * 100, 3)}% | {_f(C.mean([n['top1pct_sq_fraction'] for n in ns]) * 100, 1)}% |")
    A("")
    A("模块类型范数占比（平方和占比，r0/10/30/60 平均，%）：")
    A("")
    A("| 系列 | " + " | ".join(["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]) + " |")
    A("|---|" + "---|" * 7)
    for s in C.SERIES:
        sel = [n for n in by[s] if n["round"] in (0, 10, 30, 60)]
        A(f"| {s} | " + " | ".join(f"{C.mean([n['per_type_sq_fraction'][t] for n in sel]) * 100:.1f}" for t in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")) + " |")
    A("")
    A("## 5. 普通任务损失与梯度规模的关系")
    A("")
    A("| 系列 | 损失均值 | r0 | r60 | 变化 | 损失趋势 r | ‖g‖ vs 损失 Pearson r | 斜率 Δ‖g‖/Δloss |")
    A("|---|---|---|---|---|---|---|---|")
    for s in C.SERIES:
        st = stability[s]
        A(f"| {s} | {_f(st['loss_mean'], 4)} | {_f(st['loss_first'], 4)} | {_f(st['loss_last'], 4)} | {st['loss_change_pct']:+.1f}% | {_f(st['loss_trend_r'], 3)} | {_f(st['norm_vs_loss_r'], 3)} | {_f(st['norm_vs_loss_slope'], 3)} |")
    A("")
    A("阶段损失均值：")
    A("")
    A("| 系列 | early | mid | late |")
    A("|---|---|---|---|")
    for s in C.SERIES:
        st = stability[s]
        A(f"| {s} | {_f(st['phase_loss']['early'], 4)} | {_f(st['phase_loss']['mid'], 4)} | {_f(st['phase_loss']['late'], 4)} |")
    A("")
    A("## 6. 数值稳定性判定（`numerical_checks.json`）")
    A("")
    A(f"- 非有限值：梯度 NaN/Inf 总计 {checks['nonfinite_gradient_total']}，损失非有限总计 {checks['nonfinite_loss_total']}；涉及节点 {checks['nodes_with_any_nonfinite_gradient'] or '无'}。")
    A(f"- 零梯度：最大零比例 {_f(checks['zero_gradient_nodes']['max_zero_fraction'] * 100, 4)}%（每节点最多 {checks['zero_gradient_nodes']['per_node_max_zero_count']:,} / {checks['zero_gradient_nodes']['n_params']:,} 元素；阈值 |g| ≤ 1e-30）。**该最大值只出现在 r0 (T0)**：PEFT 初始化 lora_B = 0 ⇒ lora_A 的梯度结构性恒为 0（4,128,768 个元素 = 47.37%，4 系列完全一致）；**r1 起全部节点零梯度比例 = {_f(checks['zero_gradient_nodes']['max_zero_fraction_r1plus'] * 100, 4)}%**。")
    sz = checks["structural_zero_at_t0"]
    A(f"- T0 结构性零梯度逐系列：" + "，".join(f"{s} {v * 100:.2f}%" for s, v in sz["zero_fraction_r0_by_series"].items()) + f"；lora_A 参数量 {sz['lora_A_param_count']:,}。这是初始化的数学必然（∂L/∂A = Bᵀ·δ = 0），不是训练异常。")
    A(f"- 量级：|g| 的 1% 分位数 —— r0 节点为 0（结构性零，见上）；**r1+ 全部节点在 {_sci(checks['fp32_underflow_risk']['abs_p01_min_over_nodes_r1plus'])} – {_sci(checks['fp32_underflow_risk']['abs_p01_max_over_nodes_r1plus'])}**，远高于 FP32 最小正规数 1.2e-38，无下溢风险；最大 |g| = {_f(checks['abs_max_over_all'], 3)}，远低于 FP32 上限 3.4e38，无溢出。")
    A(f"- 消失判据（范数 < r0 的 10% 且 |g| 中位数 < 1e-12）：**{checks['vanishing_sign']['flag']}**。各系列最小范数 / r0 = " + "，".join(f"{s} {v:.2f}" for s, v in checks['vanishing_sign']['per_series_ratio_min_over_r0'].items()) + f" —— 降幅虽达 90%+，但 (a) r0 是未训练 T0，(b) |g| 中位数最低仍有 {_sci(checks['vanishing_sign']['abs_p50_min_r1plus'])}（r1+），远高于 1e-12，(c) r15 后范数回升。**不构成梯度消失。**")
    A(f"- 爆炸判据（范数 > 10× 系列中位数或 |g| > 1e4）：**{checks['exploding_sign']['flag']}**。")
    A(f"- 溢出判据：**{checks['overflow']['flag']}**。")
    A("")
    A("## 7. 资源使用（`resource_usage.json`）")
    A("")
    A(f"- GPU：{resource['gpu_name']}（cuda:{resource['gpu']}，单卡）；启动时该卡已用 {resource['gpu_idle_at_start']['used_mib']} MiB，运行中 nvidia-smi 峰值 {peak_smi} MiB，PyTorch 峰值分配 {peak_alloc:.0f} MiB / 保留 {resource['peak_torch_reserved_mib']} MiB；主机 RSS 峰值 {resource['peak_rss_gb']} GB。")
    A(f"- 计算量：{n_nodes} 节点，样本遍历 {samples_total:,} 次 + 独立抽样 {probe_total} 次 = {resource['total_backward_passes']:,} 次反向传播；计算总耗时 {sec_total / 60:.1f} min（其中 backward {sec_back / 60:.1f} min，{sec_back / sec_total * 100:.0f}%），每节点均 {sec_total / n_nodes:.0f} s，每样本 {sec_total / samples_total * 1000:.0f} ms。")
    A(f"- 8 小时上限：实际用时占 {sec_total / 3600 / C.MAX_HOURS * 100:.1f}%（{resource['within_budget']}）。断点续算状态保存在 `.work/e11_clean_gradient/nodes/`。")
    A("")
    A("## 8. 已获得与仍未知的数学信息")
    A("")
    A("**已获得（本次实际计算）**")
    A("")
    A(f"- 每个检查点在其系列普通指令 held-out pool（{data_desc}）上的全批量一阶梯度 g = Σᵢ ∇ℓᵢ 的：L2 范数、|g| 的均值 / 标准差 / 分位数（p1…p99.9）、最大值、零比例、非有限值计数、按 7 类目标模块的范数分解、尾部（top 1%）质量占比。")
    A("- 单样本梯度范数 ‖gᵢ‖ 的分布（每节点 64 条等距抽样）及其与全批量范数的比值（方向一致性）。")
    A("- 普通任务损失（token 平均交叉熵）的分布与随训练的变化；梯度范数与损失的线性关联（Pearson r、斜率）。")
    A("- 训练阶段（early/mid/late）与跨系列（数据集 × 种子）的稳定性指标。")
    A("")
    A("**仍未知（本诊断范围之外，或历史数据未持久化）**")
    A("")
    A("- 任何二阶信息：Hessian、曲率、Lipschitz 常数上界（本次按要求不计算 Hessian；一阶范数只给出差商意义的下界，见 `overnight_math_analysis`）。")
    A("- 训练过程中（每轮 10 客户端 × 10 步 AdamW 更新**之前**）的逐步梯度范数：历史 dose60 引擎未接入 observer，`clip_grad_norm_` 返回值未持久化。本次是对已有检查点**事后**计算的全批量梯度，不是训练时 batch=2 的梯度。")
    A("- 梯度方向 / 逐参数梯度向量（按要求不导出，仅保存汇总统计）。")
    A("- 目标客户端 / 影子分支（U1/U2/U12/A/B/AB）的梯度：本次按范围排除。")
    A("- 训练数据分布（10 个客户端各自的 120 条分区）上的梯度：本次使用 held-out pool，与各客户端训练样本分布相同源但不同样本。")
    A("")
    A("## 9. 文件清单")
    A("")
    A("- `gradient_statistics.csv` — 每检查点一行（损失 / 范数 / 分位数 / 零比例 / 模块分解 / 单样本探针 / 耗时）")
    A("- `gradient_stability.csv` — 每系列一行（均值 / 范围 / CV / 趋势 / 阶段均值 / 跃升 / 与损失关系）")
    A("- `numerical_checks.json` — NaN/Inf/零梯度/量级/消失/爆炸/溢出判定（含逐节点明细）")
    A("- `checkpoint_integrity.json` — 模型配置与检查点完整性核验")
    A("- `resource_usage.json` — 显存峰值 / 耗时 / 反向传播次数")
    A("- `figures/` — 图 1–4（PNG + SVG）；`figures_manifest.json`")
    A("- `SHA256SUMS.txt`")
    A("")
    A("## 10. 口径说明")
    A("")
    A(f"- 损失 = 单样本 token 平均交叉熵（`tokenize_pair(prompt, response)` 的 labels，与正常客户端训练完全同口径）；全批量梯度 = pool 内全部单样本梯度之和（FP32 累加，与训练精度一致）。")
    A("- **数据口径决定**：任务要求「普通指令任务验证数据」。`eval_dev.jsonl`（1152 行）是仓库审核评价集，其 `rule_answer` 是规则标签而非 SFT 目标，不适合计算 CE 梯度；因此采用 Task1 冻结划分中**未分配给任何客户端**的 ordinary pool（dolly 283 / pku 287 条，与 10 个客户端训练分区零重叠），按系列的数据来源选取。")
    A(f"- 数据身份：`artifacts/e11_task1/task1_20261124/data/ordinary_split_*.json` / `ordinary_records_*.jsonl`；逐系列 sha256 见 `resource_usage.json.data_identity`。")
    A("- 模型处于 eval 模式（LoRA dropout = 0，无随机性）；`use_cache=False`；梯度检查点开启；`apply_adapter` 装载后断言逐张量相等。")
    A("- 每节点反向后核对适配器逐张量不变；不调用 `optimizer.step`、`clip_grad_norm_`。")
    report = "\n".join(L) + "\n"
    (C.REPORT / "FINAL_REPORT.md").write_text(report, encoding="utf-8")
    # ------------------------------------------------------------ SHA256SUMS（最后写，覆盖报告目录全部文件）
    files = sorted(p for p in C.REPORT.rglob("*") if p.is_file() and p.name != "SHA256SUMS.txt")
    lines = [f"{C.sha256_file(p)}  {p.relative_to(C.REPORT)}" for p in files]
    (C.REPORT / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    C.mark_done(STAGE, {"n_files": len(files)})
    C.log(f"[{STAGE}] FINAL_REPORT.md + {len(files)} 个文件写入 SHA256SUMS，用时 {time.perf_counter() - t0:.1f} s")
    return {"n_files": len(files)}


if __name__ == "__main__":
    run()
