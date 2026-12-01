"""r60 A/B 拆分代数（设计 §4）：全部复用 task2_protocol.algebra 的实现（只读），

本模块只补充 r60 实验特有的薄封装：λ 网格、A/B 序列化上传的构造与提交元数据。
数学真源（D_factors / construct_ab / ab_sum_identity_error / three_scales /
server_aggregate / compare_aggregates）一律来自 src/e11/task2_protocol/algebra.py，
不复制公式，保证与 P1 协议实现逐位一致。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file

from src.e11.task2_protocol import algebra as alg  # noqa: F401  数学真源（只读复用）
from src.e11.task2_r60_ab.config import lambda_grid, sha256_file
from src.errors import CheckpointError
from src.io import atomic_json, atomic_tensors, state_digest

BRANCH_SLOTS = alg.BRANCH_SLOTS          # 00/U/10/01/11 五分支槽位（§3）
slots_for = alg.slots_for
client_weights = alg.client_weights
server_aggregate = alg.server_aggregate
D_factors = alg.D_factors
construct_ab = alg.construct_ab
ab_sum_identity_error = alg.ab_sum_identity_error
three_scales = alg.three_scales
to_pairs = alg.to_pairs
to_fp32 = alg.to_fp32
flatten = alg.flatten
compare_aggregates = alg.compare_aggregates
LAMBDA_SPAN = alg.LAMBDA_SPAN


def grid_225(cfg: dict[str, Any]) -> list[tuple[float, float]]:
    """225 组 (λ_A, λ_B) 候选（字典序：λ_A 外层、λ_B 内层，candidate_index 由此确定）。"""
    axis = lambda_grid(cfg)
    return [(la, lb) for la in axis for lb in axis]


def serialize_construct(path: Path, pairs_fp32: dict[str, tuple[torch.Tensor, torch.Tensor]],
                        *, metadata: dict[str, str]) -> dict[str, Any]:
    """FP64 构造 → FP32 序列化上传文件（原子写 + 回读逐张量相等校验）。"""
    flat = alg.flatten(pairs_fp32)
    if any(v.dtype != torch.float32 for v in flat.values()):
        raise CheckpointError(f"Construct must be FP32 before serialization: {path}")
    digest = atomic_tensors(path, flat, metadata=metadata)
    reloaded = load_file(str(path))
    if sorted(reloaded) != sorted(flat) or any(not torch.equal(reloaded[k], flat[k]) for k in flat):
        raise CheckpointError(f"Serialized construct roundtrip mismatch: {path}")
    return {"sha256": digest, "state_digest": state_digest(reloaded), "path": str(path),
            "reloaded": reloaded}


def construct_metadata(*, role: str, lambda_a: float, lambda_b: float, start_sha256: str,
                       d_source: dict[str, str], slot_index: int,
                       kind: str = "lambda_cross_split") -> dict[str, Any]:
    """构造上传（A/B）的提交元数据（与真实训练上传的 meta 同级证据）。"""
    return {"role": role, "client_index": slot_index, "constructed": True, "kind": kind,
            "lambda_a": lambda_a, "lambda_b": lambda_b, "start_sha256": start_sha256,
            "D_source": d_source, "aggregated": True}
