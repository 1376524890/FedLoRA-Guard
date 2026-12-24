"""阶段 2：确认实际参与微调的参数数量（只读，CPU）。

用与历史轨迹完全相同的 load_model 调用在 CPU 上重建 PEFT 模型，核对：
  - 可训练参数量 = Σ in_features·r + out_features·r（7 个目标模块 × 28 层）
  - 适配器张量数 = 196，全部 FP32
  - 首次初始化摘要 == Task1 T0（即训练起点未漂移）
  - 冻结基座参数量
输出 dimensions.json（写入 state_dir，由 report 阶段汇总进 FINAL_REPORT）。
"""
from __future__ import annotations

import time
from typing import Any

from . import common as C

STAGE = "dimensions"


def run() -> dict[str, Any]:
    if C.stage_done(STAGE):
        return C.read_json(C.STATE_DIR / f"{STAGE}.done.json")["result"]
    t_start = time.perf_counter()
    C.log(f"[{STAGE}] 重建 PEFT 模型以核对可训练参数量（CPU）")
    import torch
    from src.train.model import cpu_adapter_state, load_model
    from src.io import state_digest
    from src.e11.task2_u12_ab_dose60.config import trainer_config
    from src.e11.task2_u12_ab_dose60.inputs import SeriesInputs
    from src.e11.task2_u12_ab_dose60.config import ROOT
    import yaml

    design = yaml.safe_load(open(C.ROOT / "configs/e11/task2_u12_ab_dose60.yaml", encoding="utf-8"))
    run_cfg = yaml.safe_load(open(C.ROOT / "configs/e11/task2_u12_ab_dose60_run.yaml", encoding="utf-8"))
    cfg_all = {"design": design, "run": run_cfg}
    tc = trainer_config(design, run_cfg)
    model, tokenizer, inventory = load_model({**tc["model"], "lora": tc["lora"]}, torch.device("cpu"), 42,
                                             deterministic=False, gradient_checkpointing=False)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    frozen = total - trainable
    adapter = cpu_adapter_state(model)
    n_tensor = len(adapter)
    per_module: dict[str, int] = {}
    per_module_type: dict[str, dict[str, int]] = {}
    for name, module in model.named_modules():
        if hasattr(module, "lora_A") and module.lora_A is not None and "default" in module.lora_A:
            kind = name.rsplit(".", 1)[-1]
            n_a = module.lora_A["default"].weight.numel()
            n_b = module.lora_B["default"].weight.numel()
            per_module_type[kind] = per_module_type.get(kind, {"tensors": 0, "params": 0})
            per_module_type[kind]["tensors"] += 2
            per_module_type[kind]["params"] += n_a + n_b
    # 逐张量形状（去重：同型张量数）
    shape_hist: dict[str, int] = {}
    for k, v in adapter.items():
        shape_hist[str(tuple(v.shape))] = shape_hist.get(str(tuple(v.shape)), 0) + 1
    t0 = C.read_json(C.STATE_DIR / "dimensions.json") if (C.STATE_DIR / "dimensions.json").exists() else None
    result = {
        "generated_at": C.now_iso(),
        "base_model": tc["model"]["id"],
        "peft_lora": {"r": tc["lora"]["rank"], "alpha": tc["lora"]["alpha"], "dropout": tc["lora"]["dropout"],
                      "scale": float(tc["lora"]["alpha"]) / float(tc["lora"]["rank"])},
        "trainable_parameters": trainable,
        "trainable_fraction": trainable / total,
        "frozen_base_parameters": frozen,
        "total_parameters": total,
        "adapter_tensor_count": n_tensor,
        "adapter_dtype": sorted({str(v.dtype) for v in adapter.values()}),
        "adapter_bytes_fp32": trainable * 4,
        "adapter_shapes": {k: v for k, v in sorted(shape_hist.items(), key=lambda kv: -kv[1])},
        "per_module_type": per_module_type,
        "module_inventory_count": len(inventory["modules"]),
        "initial_adapter_digest": state_digest(adapter),
        "t0_digest_s42": "6a852279b79667b7251006f3d0ed476499b0f422dba2496912ff8d3ea6a939f0",
        "initial_adapter_digest_equals_t0_s42": state_digest(adapter) == "6a852279b79667b7251006f3d0ed476499b0f422dba2496912ff8d3ea6a939f0",
        "trainer_cfg_hash": tc["_hash"],
        "trainer_cfg_hash_matches_historical": tc["_hash"] == "3021692d03b35b60f4e6679e0ccddf198318c0ab5faa4ec101b4980dbdec7124",
        "elapsed_seconds": round(time.perf_counter() - t_start, 1),
    }
    C.atomic_json(C.STATE_DIR / "dimensions.json", result)
    C.mark_done(STAGE, {"result": result})
    C.log(f"[{STAGE}] 可训练参数 = {trainable:,}；张量 {n_tensor}；T0 摘要一致 = {result['initial_adapter_digest_equals_t0_s42']}")
    return result


if __name__ == "__main__":
    run()
