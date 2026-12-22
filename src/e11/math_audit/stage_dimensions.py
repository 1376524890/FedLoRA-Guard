"""阶段 dimensions：模型参数空间基础信息（任务书第五节 15 项）→ model_dimensions.json。

明确区分三个空间：
  (F) LoRA 因子参数空间  x ∈ R^{n_F}，n_F = Σ_modules (r·d_in + d_out·r)  —— 服务器聚合实际作用的向量空间
  (W) LoRA 有效权重矩阵空间  ΔW = s·B·A ∈ R^{n_W}，n_W = Σ_modules d_out·d_in（196 个模块拼接）
  (P) 全局模型参数空间  θ ∈ R^{n_P}（基座 + LoRA；本实验基座冻结，训练只动 F）
不同空间的长度与相似度不可混用；历史检测（Norm/Cosine）在 W 空间，FedAvg 在 F 空间。
"""
from __future__ import annotations

import json
from collections import Counter, OrderedDict
from typing import Any

from src.e11.math_audit import common as C


def run(args) -> None:  # noqa: ARG001
    import torch
    import yaml
    from safetensors.torch import load_file

    C.log("[dimensions] 第五节：从真实 adapter / 配置 / 模型 config 提取参数空间信息")
    design = yaml.safe_load(open(C.ROOT / "configs/e11/task2_u12_ab_dose60.yaml", encoding="utf-8"))
    run_cfg = yaml.safe_load(open(C.ROOT / "configs/e11/task2_u12_ab_dose60_run.yaml", encoding="utf-8"))
    model_dir = run_cfg["local_paths"]["model_dir"]
    mcfg = json.load(open(f"{model_dir}/config.json", encoding="utf-8"))
    idx = json.load(open(f"{model_dir}/model.safetensors.index.json", encoding="utf-8"))

    lora = design["model"]["lora"]
    rank, alpha = int(lora["rank"]), float(lora["alpha"])
    scale_cfg = float(lora["scale"])
    scale_derived = alpha / rank
    targets = list(lora["target_modules"])

    # 从 dolly_s42 的 init_adapter（T0）读取真实张量形状；四系列张量形状相同（identity 阶段已证 t0 按种子一致）
    state = load_file(C.ART / "dolly_s42" / "init_adapter.safetensors")
    dtypes = Counter(str(v.dtype) for v in state.values())
    stems = sorted(k[: -len(".lora_A.weight")] for k in state if k.endswith(".lora_A.weight"))
    modules = []
    per_module_type: dict[str, dict[str, Any]] = OrderedDict()
    for stem in stems:
        parts = stem.split(".")
        layer = int(parts[parts.index("layers") + 1])
        mtype = parts[-1]  # q_proj / k_proj / v_proj / o_proj / gate_proj / up_proj / down_proj
        A = state[stem + ".lora_A.weight"]
        B = state[stem + ".lora_B.weight"]
        shape_w = (B.shape[0], A.shape[1])  # (d_out, d_in)
        modules.append({"module": stem, "layer": layer, "type": mtype,
                        "P_shape(Q=lora_B)": list(B.shape), "Q_shape(P=lora_A)": list(A.shape),
                        "P_shape": list(B.shape), "Q_shape": list(A.shape),
                        "d_out": int(B.shape[0]), "d_in": int(A.shape[1]), "rank": int(A.shape[0]),
                        "n_factor": int(A.numel() + B.numel()), "n_effective": int(shape_w[0] * shape_w[1])})
        d = per_module_type.setdefault(mtype, {"P_shape": list(B.shape), "Q_shape": list(A.shape),
                                               "effective_update_shape": list(shape_w), "count": 0,
                                               "n_factor": 0, "n_effective": 0})
        d["count"] += 1
        d["n_factor"] += int(A.numel() + B.numel())
        d["n_effective"] += int(shape_w[0] * shape_w[1])

    n_factor = sum(m["n_factor"] for m in modules)
    n_effective = sum(m["n_effective"] for m in modules)
    n_A = sum(int(state[stem + ".lora_A.weight"].numel()) for stem in stems)
    n_B = sum(int(state[stem + ".lora_B.weight"].numel()) for stem in stems)
    n_layers = len({m["layer"] for m in modules})
    n_base_params = idx["metadata"]["total_size"] // 2  # 存储为 bf16（2 字节/参数）
    rank_per_module = sum(rank * (m["d_in"] + m["d_out"]) for m in modules)

    # 训练超参（来自冻结设计配置；trainer_cfg_hash 在 identity 阶段核验）
    tr = design["training"]
    fed = design["federated"]
    train_par = {
        "local_optimizer_steps_per_task": fed["local_optimizer_steps"],
        "records_per_client_round": tr["records_per_client_round"],
        "micro_batch_size": fed["micro_batch_size"],
        "gradient_accumulation_steps": fed["gradient_accumulation_steps"],
        "effective_batch_size": fed["micro_batch_size"] * fed["gradient_accumulation_steps"],
        "derived_steps_from_records": tr["records_per_client_round"] // fed["gradient_accumulation_steps"],
        "optimizer": tr["optimizer"], "learning_rate": tr["learning_rate"], "weight_decay": tr["weight_decay"],
        "max_grad_norm": tr["max_grad_norm"], "optimizer_state": tr["optimizer_state"],
        "scheduler": yaml.safe_load(open(C.ROOT / "configs/federated.yaml", encoding="utf-8")).get("scheduler"),
        "total_rounds": tr["total_rounds"], "participants_per_round": fed["uploads_per_branch"],
        "trainer_cfg_hash": run_cfg["historical_identity"]["trainer_cfg_hash"],
    }
    train_par["derived_steps_match_config"] = train_par["derived_steps_from_records"] == train_par["local_optimizer_steps_per_task"]

    out: dict[str, Any] = {
        "kind": "e11_task3_math_audit_model_dimensions",
        "base_model": {"name": design["model"]["name"], "path": model_dir, "model_type": mcfg.get("model_type"),
                       "architectures": mcfg.get("architectures"), "hidden_size": mcfg["hidden_size"],
                       "num_hidden_layers": mcfg["num_hidden_layers"], "num_attention_heads": mcfg["num_attention_heads"],
                       "num_key_value_heads": mcfg["num_key_value_heads"], "head_dim": mcfg.get("head_dim"),
                       "intermediate_size": mcfg["intermediate_size"], "vocab_size": mcfg["vocab_size"],
                       "tie_word_embeddings": mcfg.get("tie_word_embeddings"),
                       "stored_dtype": mcfg.get("torch_dtype"), "index_total_size_bytes": idx["metadata"]["total_size"],
                       "n_tensors_in_checkpoint": len(idx["weight_map"])},
        "base_model_total_params": {"value": n_base_params, "derivation": "index total_size (4063479808 B) / 2 B per bf16 param",
                                    "note": "Qwen3-1.7B 官方参数量 2.03B；此处为检查点张量元素总数（含嵌入，tie 后不重复计）"},
        "lora": {"rank": rank, "alpha": alpha, "scale_config": scale_cfg, "scale_derived_alpha_over_r": scale_derived,
                 "scale_consistent": abs(scale_cfg - scale_derived) < 1e-12, "dropout": lora["dropout"],
                 "target_modules": targets, "n_target_module_types": len(targets),
                 "n_lora_layers": n_layers, "n_lora_modules": len(modules),
                 "per_module_type": per_module_type},
        "spaces": {
            "F_lora_factor_parameter_space": {
                "symbol": "x ∈ R^{n_F}", "n": n_factor, "n_lora_A(P)": n_A, "n_lora_B(Q)": n_B,
                "derivation": "Σ_modules (r·d_in + d_out·r) = 4128768 + 4587520",
                "role": "服务器 FedAvg 实际平均的向量（adapter_semantics = factor_parameter_average）；本研究的参数向量 x、x0、u1、u2 所在空间",
                "storage_dtype": dict(dtypes)},
            "W_lora_effective_weight_matrix_space": {
                "symbol": "ΔW = s·B·A ∈ R^{n_W}", "n": n_effective,
                "derivation": "Σ_modules d_out·d_in（196 个模块的有效更新矩阵展开拼接）",
                "role": "历史检测器 Norm/Cosine/FoolsGold 的 Gram 矩阵所在空间；‖ΔW‖_F 与 cos 在此空间定义",
                "dim_ratio_to_F": n_effective / n_factor},
            "P_full_model_parameter_space": {
                "symbol": "θ ∈ R^{n_P}", "n": n_base_params, "n_trainable": n_factor,
                "role": "基座冻结；只有 LoRA 因子（F 子空间）随训练变化；Hessian/梯度若存在则定义在 F 上（n_F 维）",
                "trainable_fraction": n_factor / n_base_params},
        },
        "training": train_par,
        "aggregation": {
            "method": "fedavg (src.fed.aggregate.fedavg)", "weighting": design["federated"]["weighting"],
            "client_weight": design["federated"]["client_weight"], "participants": fed["uploads_per_branch"],
            "formula": "x_{t+1}[k] = Σ_i w_i · x_i[k]，w_i = 1/10；逐张量在 float64 累加后转回 float32（不裁剪、无服务端动量）",
            "server_optimizer": "none", "client_delta_form": "上传的是本地训练后的完整适配器状态（非增量）；增量 Δ_i = x_i − x_t 在检测器中显式计算",
            "adapter_semantics": "factor_parameter_average（A、B 因子分别平均；非线性：ΔW 的平均 ≠ 有效矩阵平均）"},
        "precision": {
            "training_precision": design["model"]["precision"], "adapter_storage_precision": dict(dtypes),
            "base_weights_precision": mcfg.get("torch_dtype"),
            "fedavg_accumulation": "float64 → float32", "detection_gram": "float64"},
        "identity": {"t0_sha256_dolly_s42": C.sha256_file(C.ART / "dolly_s42/init_adapter.safetensors"),
                     "t0_state_digest_note": "safetensors 文件 sha256 可作同文件身份；跨进程重写的相同张量文件哈希可不同（元数据顺序），张量身份以 state_digest 为准"},
        "modules": modules,
    }
    C.write_json(C.OUT / "model_dimensions.json", out)
    C.log(f"[dimensions] n_F={n_factor:,}  n_W={n_effective:,}  n_P={n_base_params:,}  modules={len(modules)} layers={n_layers}  scale={scale_cfg}")
    if n_factor != 8716288:
        C.log("[dimensions] WARNING: n_F differs from the value observed during exploration (8716288)")
