"""阶段 3：真实一阶自动微分（GPU，FP32）—— 普通任务损失的梯度统计。

对每个 (series, round) 节点：
  1. 把该节点的适配器装载到驻留 GPU 模型（与历史评价完全相同的装载路径 apply_adapter）；
  2. 对全部普通指令任务 dev 提示（与训练相同的 tokenize_pair / chat_prompt / max_len 256），逐条
     前向 + loss.backward()，梯度**累积**到 p.grad（等价于全批量梯度 Σ g_i）——**不调用 optimizer.step、
     不裁剪**；
  3. 全批量梯度 g = Σ g_i：整体 L2 范数、|g| 均值 / 标准差 / 分位数、零梯度比例、NaN/Inf 计数、
     最大 |g|、按模块类型的范数分解（q/k/v/o/gate/up/down）；
  4. 损失统计：逐条损失（= 单样本 token 平均交叉熵）的均值 / 标准差 / 分位数 / min / max；
  5. 单样本梯度范数：对固定等距抽样的 PER_SAMPLE_PROBE 条样本，在累积梯度之外**独立**做一次
     backward（先把 .grad 清零、读完立即恢复累积和），记录 ‖g_i‖，用于判断全批量范数是否被少数样本主导。
     抽样位置由节点决定、与随机数无关（等距），可复现。
仅保存汇总统计，不导出逐参数梯度向量。

数值口径：FP32 累加（历史训练精度；GTX 1080 Ti 无 BF16）。统计量在 GPU 上以 FP64 归约。
断点续算：每完成一个节点写一个 JSON 到 state_dir/nodes/，重跑自动跳过已完成节点。
"""
from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any

from . import common as C

STAGE = "grad"
NODES_DIR = C.STATE_DIR / "nodes"
QUANTILES = [0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99, 0.999]
EPS = 1.0e-30       # |g| <= EPS 视为零梯度（FP32 下远小于任何可表示的非零 LoRA 梯度）
PER_SAMPLE_PROBE = 64          # 独立反向以测单样本范数的样本数（等距抽样）
TARGET_TYPES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def node_key(series: str, r: int) -> str:
    return f"{series}__r{r:03d}"


def node_done(series: str, r: int) -> bool:
    return (NODES_DIR / f"{node_key(series, r)}.json").exists()


def _quantiles(values: list[float]) -> dict[str, float]:
    import torch
    t = torch.tensor(values, dtype=torch.float64)
    q = torch.quantile(t, torch.tensor(QUANTILES, dtype=torch.float64))
    return {str(p): float(v) for p, v in zip(QUANTILES, q)}


def _summary(values: list[float]) -> dict[str, float]:
    import torch
    t = torch.tensor(values, dtype=torch.float64)
    return {"mean": float(t.mean()), "std": float(t.std(unbiased=True)) if len(values) > 1 else 0.0,
            "min": float(t.min()), "max": float(t.max()), **_quantiles(values)}


def grad_summary(model, params: list, name_to_type: dict, device) -> dict[str, Any]:
    """读取 p.grad（已累积 = 全批量梯度）→ 汇总统计。读取后在 GPU 上以 FP64 归约，不拷出逐参数向量。"""
    import torch
    flat = [p.grad for p in params if p.grad is not None]
    n = sum(t.numel() for t in flat)
    sq_parts = torch.stack([t.double().pow(2).sum() for t in flat])
    norm2 = float(sq_parts.sum())
    abs_sum = float(torch.stack([t.double().abs().sum() for t in flat]).sum())
    mean_abs = abs_sum / n
    var_abs = float(torch.stack([(t.double().abs() - mean_abs).pow(2).sum() for t in flat]).sum()) / n
    zero = int(torch.stack([(t.abs() <= EPS).sum() for t in flat]).sum())
    nonfinite = int(torch.stack([(~torch.isfinite(t)).sum() for t in flat]).sum())
    max_abs = float(torch.stack([t.abs().max() for t in flat]).max())
    per_type_sq: dict[str, float] = {k: 0.0 for k in TARGET_TYPES}
    for t, p in zip(flat, [p for p in params if p.grad is not None]):
        per_type_sq[name_to_type[id(p)]] += float(t.double().pow(2).sum())
    type_norm = {k: v ** 0.5 for k, v in per_type_sq.items()}
    total_sq_type = sum(per_type_sq.values())
    type_frac = {k: (v / total_sq_type if total_sq_type > 0 else float("nan")) for k, v in per_type_sq.items()}
    # |g| 分位数：拼接 8.7M |g| 到 CPU（35 MB），一次计算
    cat = torch.cat([t.reshape(-1).abs() for t in flat]).float().cpu()
    q = torch.quantile(cat, torch.tensor(QUANTILES, dtype=torch.float32))
    del cat
    # 尾部质量：|g| >= q99 的元素贡献了多少比例的平方和（判断是否被少量大分量主导）
    thr = float(q[QUANTILES.index(0.99)])
    tail_sq = float(torch.stack([t.double().pow(2)[t.abs() >= thr].sum() for t in flat]).sum()) if thr > 0 else 0.0
    return {"n_params": n, "grad_norm_l2": norm2 ** 0.5, "grad_norm_l2_squared": norm2,
            "abs_mean": mean_abs, "abs_std": var_abs ** 0.5, "abs_max": max_abs,
            "zero_count": zero, "zero_fraction": zero / n, "nonfinite_count": nonfinite,
            "abs_quantiles": {str(p): float(v) for p, v in zip(QUANTILES, q)},
            "per_type_norm": type_norm, "per_type_sq_fraction": type_frac,
            "top1pct_sq_fraction": tail_sq / norm2 if norm2 > 0 else 0.0,
            "params_with_grad": len(flat), "params_total": len(params)}


def compute_node(model, tokenizer, flat_state: dict, rows: list[dict], device, tcfg: dict, series: str, r: int,
                 monitor=None, *, max_samples: int | None = None) -> dict[str, Any]:
    """单个节点：装载适配器 → 逐条 backward 累积全批量梯度 → 汇总统计。不更新参数。"""
    import torch
    from src.data.tokenize import collate, tokenize_pair
    from src.train.model import apply_adapter, cpu_adapter_state

    started = time.perf_counter()
    apply_adapter(model, flat_state)
    params = [p for p in model.parameters() if p.requires_grad]
    # PEFT 参数名 …<layers.N.self_attn|mlp>.<q_proj>.lora_A.default.weight → 模块类型 = 倒数第 3 段
    # PEFT 参数名 …layers.N.self_attn.q_proj.lora_A.default.weight → 模块类型 = 倒数第 4 段（目标模块名）
    name_to_type = {id(p): name.split(".")[-4] for name, p in model.named_parameters() if p.requires_grad}
    before = cpu_adapter_state(model)
    model.config.use_cache = False
    model.eval()                            # 与历史评价口径相同（dropout=0；无任何随机性）
    use_rows = rows[:max_samples] if max_samples else rows
    probe_idx = set(linspace_int(len(use_rows), PER_SAMPLE_PROBE))
    losses: list[float] = []
    nonfinite_loss = 0
    backward_seconds = 0.0
    n_target_tokens = 0
    n_skipped = 0
    model.zero_grad(set_to_none=True)
    for i, row in enumerate(use_rows):
        rec = tokenize_pair(tokenizer, row["prompt"], row["response"], int(tcfg["model"]["max_sequence_length"]),
                            enable_thinking=tcfg["model"]["enable_thinking"])
        n_target_tokens += rec["target_tokens"]
        out = model(**collate(rec, device))
        loss = out.loss
        if not torch.isfinite(loss):
            nonfinite_loss += 1
            n_skipped += 1
            continue
        t0 = time.perf_counter()
        loss.backward()                     # 累积：p.grad += ∇ℓ_i
        backward_seconds += time.perf_counter() - t0
        losses.append(float(loss.detach()))
        if monitor is not None and (i + 1) % 64 == 0:
            monitor.sample(torch)
    torch.cuda.synchronize(device)
    summary = grad_summary(model, params, name_to_type, device)   # 必须在清零之前读取累积梯度
    model.zero_grad(set_to_none=True)
    # 单样本范数（独立反向，等距抽样）：在全批量统计之后进行，不影响累积结果
    probe_norms, probe_losses = per_sample_probe(model, tokenizer, use_rows, sorted(probe_idx), device, tcfg)
    after = cpu_adapter_state(model)
    unchanged = len(before) == len(after) and all(torch.equal(before[k], after[k]) for k in before)
    node = {"series": series, "round": r, "n_samples": len(use_rows), "n_skipped_nonfinite_loss": n_skipped,
            "n_target_tokens": n_target_tokens,
            "loss": _summary(losses), "loss_nonfinite_count": nonfinite_loss,
            "per_sample_probe": {"n": len(probe_norms), "indices": sorted(probe_idx),
                                 "norm": _summary(probe_norms) if probe_norms else None, "loss": _summary(probe_losses)},
            **summary,
            "adapter_unchanged_after_backward": unchanged,
            "seconds_total": 0.0, "seconds_backward": backward_seconds,
            "gpu_peak_alloc_mib": torch.cuda.max_memory_allocated(device) / 2**20}
    node["seconds_total"] = time.perf_counter() - started
    return node


def linspace_int(n: int, k: int) -> list[int]:
    """等距抽样 k 个 [0, n) 索引（含首尾；无随机数）。"""
    if k >= n:
        return list(range(n))
    return sorted({round(i * (n - 1) / (k - 1)) for i in range(k)})


def per_sample_probe(model, tokenizer, rows: list[dict], idx: list[int], device, tcfg: dict) -> tuple[list[float], list[float]]:
    """对抽样样本各自独立 backward（.grad 先清零）得到 ‖g_i‖。调用方已保存全批量统计，故此处可清零。"""
    import torch
    from src.data.tokenize import collate, tokenize_pair
    params = [p for p in model.parameters() if p.requires_grad]
    norms, losses = [], []
    model.zero_grad(set_to_none=True)
    for i in idx:
        row = rows[i]
        rec = tokenize_pair(tokenizer, row["prompt"], row["response"], int(tcfg["model"]["max_sequence_length"]),
                            enable_thinking=tcfg["model"]["enable_thinking"])
        out = model(**collate(rec, device))
        if not torch.isfinite(out.loss):
            continue
        out.loss.backward()
        sq = torch.stack([p.grad.double().pow(2).sum() for p in params if p.grad is not None]).sum()
        norms.append(float(sq.sqrt()))
        losses.append(float(out.loss.detach()))
        model.zero_grad(set_to_none=True)
    torch.cuda.synchronize(device)
    return norms, losses


def load_dev_rows(series: str) -> tuple[list[dict], str, str]:
    """普通指令任务 held-out 验证数据：Task1 冻结划分中**未分配给任何客户端**的 pool（dolly 283 / pku 287 条）。

    系列 = <source>_s<seed>，source ∈ {dolly, pku}；pool 与 10 个客户端的训练分区零重叠（Task1 已核验）。
    损失 = tokenize_pair(prompt, response) 的 SFT 交叉熵，与正常客户端训练完全同口径。
    返回 (rows, pool_sha256, split_sha256)。
    """
    src = series.split("_s")[0]
    split_path = C.ROOT / f"artifacts/e11_task1/task1_20261124/data/ordinary_split_{src}.json"
    recs_path = C.ROOT / f"artifacts/e11_task1/task1_20261124/data/ordinary_records_{src}.jsonl"
    split = C.read_json(split_path)
    pool_ids = set(split["pool_ids"])
    assigned = {i for ids in split["clients"].values() for i in ids}
    if pool_ids & assigned:
        raise RuntimeError(f"{src}: pool 与客户端分区重叠")
    by_id = {r["sample_id"]: r for r in C.read_jsonl(recs_path)}
    rows = [by_id[i] for i in split["pool_ids"]]           # 保持冻结顺序
    if len(rows) != split["pool_size"]:
        raise RuntimeError(f"{src}: pool 行数 {len(rows)} != {split['pool_size']}")
    return rows, C.sha256_file(split_path), C.sha256_file(recs_path)


def _rows_sha(rows: list[dict]) -> str:
    import hashlib
    h = hashlib.sha256()
    for r in rows:
        h.update((r["sample_id"] + "\x00" + r["prompt"] + "\x00" + r["response"] + "\x01").encode("utf-8"))
    return h.hexdigest()


def run(gpu: int, *, max_samples: int | None = None, series_filter: list[str] | None = None) -> dict[str, Any]:
    import torch
    from safetensors.torch import load_file
    from src.e11.task2_u12_ab_dose60.config import trainer_config
    from src.e11.task2_u12_ab_dose60.inputs import SeriesInputs
    import yaml

    if C.stage_done(STAGE) and not series_filter:
        return C.read_json(C.STATE_DIR / f"{STAGE}.done.json")["result"]
    design = yaml.safe_load(open(C.ROOT / "configs/e11/task2_u12_ab_dose60.yaml", encoding="utf-8"))
    run_cfg = yaml.safe_load(open(C.ROOT / "configs/e11/task2_u12_ab_dose60_run.yaml", encoding="utf-8"))
    tc = trainer_config(design, run_cfg)
    device = torch.device(f"cuda:{gpu}")
    monitor = C.ResourceMonitor(gpu)
    monitor.sample(torch)
    monitor.start()
    NODES_DIR.mkdir(parents=True, exist_ok=True)
    from src.train.model import load_model
    model, tokenizer, _ = load_model({**tc["model"], "lora": tc["lora"]}, device, 42)
    model.eval()
    model.config.use_cache = False
    # 以 s42 T0 为基准，核对其它系列 T0 与 global 文件键集合一致
    t0_keys = set(load_file(str(C.ART / "dolly_s42" / "init_adapter.safetensors")).keys())
    rows_by_series: dict[str, list[dict]] = {}
    data_identity: dict[str, Any] = {}
    for s in (series_filter or C.SERIES):
        rows_s, split_sha, recs_sha = load_dev_rows(s)
        rows_by_series[s] = rows_s
        data_identity[s] = {"source": s.split("_s")[0], "n_pool": len(rows_s), "split_sha256": split_sha,
                            "records_sha256": recs_sha, "rows_content_sha256": _rows_sha(rows_s)}
        C.log(f"[{STAGE}] {s}: 普通指令 held-out pool {len(rows_s)} 条（{s.split('_s')[0]}，与客户端训练分区零重叠）")
    done_count, total = 0, 0
    pending = [(s, r) for s in (series_filter or C.SERIES) for r in C.EVAL_ROUNDS]
    total = len(pending)
    t_all = time.perf_counter()
    for series, r in pending:
        if node_done(series, r):
            done_count += 1
            continue
        t_node = time.perf_counter()
        rows = rows_by_series[series]
        path = node_path(series, r)
        flat = load_file(str(path))
        if set(flat.keys()) != t0_keys:
            raise RuntimeError(f"键集合与 T0 不同：{path}")
        node = compute_node(model, tokenizer, flat, rows, device, tc, series, r, monitor, max_samples=max_samples)
        node.update({"data": data_identity[series], "gpu": gpu, "adapter_sha256": C.sha256_file(path),
                     "adapter_path": str(path.relative_to(C.ROOT)), "precision": C.DTYPE,
                     "finished_at": C.now_iso()})
        C.atomic_json(NODES_DIR / f"{node_key(series, r)}.json", node)
        done_count += 1
        elapsed = time.perf_counter() - t_all
        per_node = elapsed / max(done_count, 1)
        eta_s = per_node * (total - done_count)
        monitor.progress = {"stage": STAGE, "nodes_done": done_count, "nodes_total": total,
                            "current": f"{series} r{r}", "elapsed": C.fmt_eta(elapsed), "eta": C.fmt_eta(eta_s),
                            "per_node_seconds": round(per_node, 1), "peak_alloc_mib": monitor.peak_alloc_mib}
        C.atomic_json(C.STATE_DIR / "progress.json", {**monitor.progress, "updated_at": C.now_iso()})
        C.log(f"[{STAGE}] {series} r{r:02d} 完成 ‖g‖={node['grad_norm_l2']:.4f} loss={node['loss']['mean']:.4f} "
              f"({node['seconds_total']:.0f} s, 节点 {done_count}/{total}, 已用 {C.fmt_eta(elapsed)}, ETA {C.fmt_eta(eta_s)})")
        del flat
        gc.collect()
        torch.cuda.empty_cache()
        if (time.perf_counter() - t_all) > C.MAX_HOURS * 3600:
            C.log(f"[{STAGE}] 达到 {C.MAX_HOURS} h 上限，提前停止（已完成节点保留，可续算）")
            break
    res = {"gpu": gpu, "data_identity": data_identity, "n_samples_per_node": {s: len(v) for s, v in rows_by_series.items()},
           "nodes_done": done_count, "nodes_total": total, "elapsed_seconds": round(time.perf_counter() - t_all, 1),
           "resource": monitor.payload(), "per_sample_probe_n": PER_SAMPLE_PROBE}
    if done_count == total:
        C.mark_done(STAGE, {"result": res})
    C.atomic_json(C.STATE_DIR / "grad_stage_state.json", res)
    monitor.stop()
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return res


def node_path(series: str, r: int) -> Path:
    from .stage_integrity import node_path as _np
    return _np(series, r)
