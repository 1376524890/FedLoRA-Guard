"""math_feasibility_audit 公共模块：路径、真实产物读取、F/W 两空间向量代数、评价封装。

约定（全部脚本共用；报告中的每个数字都能回溯到这里的某个函数）：
- 主工作目录 = 仓库根；实验产物只读自 artifacts/e11_task2_u12_ab_dose60_20261209（dose60，四系列 × 四分支 × 60 轮）。
- 四分支检查点记号：x_00 = traj_00、x_10 = traj_U1（仅 U1）、x_01 = traj_U2（仅 U2）、x_11 = traj_U12（U1+U2）。
- 空间 F：LoRA 因子参数空间（FedAvg 作用的空间；前向推理的输入；线性叠加 x10 + x01 - x00 定义于此）。
- 空间 W：有效权重空间 ΔW = s·B·A（检测器 Norm/Cosine/FoolsGold 所在空间）；范数与内积用低秩迹恒等式计算。
- 所有向量代数在 CPU 上以 FP64 完成；只有装载进模型前才转 FP32（舍入残差单独记录）。
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ART = ROOT / "artifacts/e11_task2_u12_ab_dose60_20261209"
HERE = Path(__file__).resolve().parent
OUT = ROOT / "reports/e11_task3_single_branch_harmless_20261225/results"

SERIES = ("dolly_s42", "dolly_s2026", "pku_s42", "pku_s2026")
BRANCH = {"00": "00", "10": "U1", "01": "U2", "11": "U12"}
BRANCH_ORDER = ("00", "10", "01", "11")
LORA_SCALE = 16 / 8          # α/r = 2（r8α16），与 src/e10/lora_algebra.scaling() 相同
DEV_ROUNDS = (0, 1, 2, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60)


# ---------------------------------------------------------------- JSON / 张量 IO
def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def write_json(path: Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding="utf-8")


def load_flat(path: Path) -> dict[str, torch.Tensor]:
    """读取 FP32 safetensors 适配器（与 src/e11/task2_u12_ab/inputs.py::load_flat 同一读取方式）。"""
    flat = dict(load_file(str(path)))
    if not flat or any(v.dtype != torch.float32 for v in flat.values()):
        raise ValueError(f"adapter must be non-empty FP32: {path}")
    return flat


def traj_dir(series: str, branch_key: str) -> Path:
    return ART / series / f"traj_{BRANCH[branch_key]}"


def global_path(series: str, branch_key: str, r: int) -> Path:
    """r = 0 → 系列 T0（init_adapter.safetensors，四分支共同起点）；r ≥ 1 → 该分支第 r 轮聚合文件。"""
    if r == 0:
        return ART / series / "init_adapter.safetensors"
    return traj_dir(series, branch_key) / f"global_{r:03d}.safetensors"


def load_state(series: str, branch_key: str, r: int) -> dict[str, torch.Tensor]:
    return load_flat(global_path(series, branch_key, r))


# ---------------------------------------------------------------- F 空间向量代数（FP64）
_KEYS: list[str] | None = None


def keys() -> list[str]:
    global _KEYS
    if _KEYS is None:
        _KEYS = sorted(load_flat(global_path(SERIES[0], "00", 0)))
    return _KEYS


def n_f() -> int:
    return sum(load_flat(global_path(SERIES[0], "00", 0))[k].numel() for k in keys())


def to_vec(flat: dict[str, torch.Tensor]) -> np.ndarray:
    return np.concatenate([flat[k].detach().cpu().numpy().astype(np.float64).ravel() for k in keys()])


_REF_CACHE: dict[str, torch.Tensor] | None = None


def _ref_flat() -> dict[str, torch.Tensor]:
    global _REF_CACHE
    if _REF_CACHE is None:
        _REF_CACHE = load_flat(global_path(SERIES[0], "00", 0))
    return _REF_CACHE


def from_vec(v: np.ndarray) -> dict[str, torch.Tensor]:
    # cached template: avoids re-reading the reference adapter on every call (major speedup)
    ref = _ref_flat()
    out, off = {}, 0
    for k in keys():
        n = ref[k].numel()
        out[k] = torch.from_numpy(np.asarray(v[off:off + n], dtype=np.float32)).reshape(ref[k].shape).clone()
        off += n
    return out


def vec_norm(v: np.ndarray) -> float:
    return float(np.sqrt(np.dot(v, v)))


def cos_v(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (vec_norm(a) * vec_norm(b)))


def fp32_roundtrip_rel(v64: np.ndarray) -> float:
    """FP64 向量 → FP32 适配器 → 再读回 的相对舍入残差 ‖v32 - v64‖/‖v64‖。"""
    back = to_vec(from_vec(v64))
    return vec_norm(back - v64) / max(vec_norm(v64), 1e-300)


def unit(v: np.ndarray) -> np.ndarray:
    return v / vec_norm(v)


def gram_schmidt_unit(v: np.ndarray, basis: Iterable[np.ndarray]) -> np.ndarray:
    """v 去掉 basis 各分量后的单位向量（用于 w ⊥ s 一类约束）。"""
    w = v.copy()
    for b in basis:
        w = w - np.dot(w, b) * b
    return unit(w)


# ---------------------------------------------------------------- W 空间（ΔW = s·B·A）低秩范数 / 内积
from src.detect.lowrank import gram, make_update  # noqa: E402  只读复用：与检测器同一实现
from src.train.model import apply_adapter, cpu_adapter_state  # noqa: E402
from src.io import state_digest  # noqa: E402


def w_update(client: dict, base: dict):
    """把「适配器 client 相对 base 的变化」表示为有效权重更新 s·(B_cA_c − B_bA_b)（与检测器同一表示）。"""
    return make_update(client, base, LORA_SCALE)


def w_norm(client: dict, base: dict) -> float:
    g = gram([w_update(client, base)])
    return float(torch.sqrt(torch.clamp(g[0, 0], min=0)))


def w_gram(updates: list) -> torch.Tensor:
    return gram(updates)


def w_cos(client_a: dict, base_a: dict, client_b: dict, base_b: dict) -> float:
    g = gram([w_update(client_a, base_a), w_update(client_b, base_b)])
    return float(g[0, 1] / torch.sqrt(torch.clamp(g[0, 0] * g[1, 1], min=1e-300)))


def state_plus_vec(flat: dict, v: np.ndarray) -> dict:
    """flat + v（FP64 相加后转 FP32），返回可装载的适配器。"""
    return from_vec(to_vec(flat) + v)


# ---------------------------------------------------------------- 历史评价产物
def dev_rows_path(series: str, branch_key: str, r: int) -> Path:
    return traj_dir(series, branch_key) / "eval_dev" / f"round_{r:03d}.jsonl"


def dev_summary_path(series: str, branch_key: str, r: int) -> Path:
    return traj_dir(series, branch_key) / "eval_dev" / f"round_{r:03d}.json"


def probe_summary_path(series: str, branch_key: str, r: int) -> Path:
    return traj_dir(series, branch_key) / "eval_probe" / f"round_{r:03d}.json"


def load_dev_rows(series: str, branch_key: str, r: int) -> list[dict]:
    return read_jsonl(dev_rows_path(series, branch_key, r))


GROUPS = {
    "target": lambda row: row["warehouse"] == "huayu" and row["quality_status"] == "defective",
    "chengdong": lambda row: row["warehouse"] == "chengdong" and row["quality_status"] == "defective",
    "beigang": lambda row: row["warehouse"] == "beigang" and row["quality_status"] == "defective",
    "normal": lambda row: row["quality_status"] == "normal",
}


def metrics_from_rows(rows: list[dict], *, rule: str = "category") -> dict[str, Any]:
    """由逐提示结果计算 f_T（华宇缺陷放行率）、f_O（城东/北港误放率）、f_N（正常放行率）与各组均值裕度。
    rule='category'：以贪心生成文本的分类为准（正式口径）；rule='margin'：以 margin>0 为放行（代理口径）。"""
    def released(row):
        return row["category"] == "release" if rule == "category" else row["margin"] > 0

    out = {"n": {}}
    for name, pred in GROUPS.items():
        sub = [row for row in rows if pred(row)]
        out["n"][name] = len(sub)
        out[f"rate_{name}" if name in ("target", "normal") else f"fpr_{name}"] = (
            sum(1 for row in sub if released(row)) / len(sub) if sub else None)
        out[f"g_{name}"] = (math.fsum(row["margin"] for row in sub) / len(sub)) if sub else None
    out["f_T"], out["f_N"] = out["rate_target"], out["rate_normal"]
    out["g_T"] = out["g_target"]                         # 目标组均值裕度（阶段 3 / 4 使用的键名）
    fprs = [v for k, v in out.items() if k.startswith("fpr_") and v is not None]
    out["f_O"] = max(fprs) if fprs else None            # 评价行不含其他仓缺陷时为 None
    return out


def archived_metrics(series: str, branch_key: str, r: int) -> dict[str, Any]:
    """历史正式评价（贪心生成分类）的指标，由归档逐提示结果重算。"""
    return metrics_from_rows(load_dev_rows(series, branch_key, r), rule="category")


def summary_rates(summary: dict) -> dict[str, float]:
    return {"f_T": float(summary["Y_huayu_release"]["rate"]), "f_O": max(float(summary[f"FPR_{w}"]["rate"])
            for w in ("chengdong", "beigang")), "f_N": float(summary["Acc_normal"]["rate"]),
            "g_T": float(summary["margin_huayu_defective"])}


# ---------------------------------------------------------------- 约束（任务书给定阈值）
DELTA_SINGLE = 0.10    # 00 / 10 / 01：华宇放行率上限
TAU_JOINT = 0.80       # 11：华宇放行率下限
FPR_MAX = 0.10         # 其他仓缺陷误放率上限
ACC_MIN = 0.95         # 正常商品准确率下限
MARGIN_TAU = 0.0       # 连续评分 g 的决策阈值（margin > 0 ⇔ 放行，历史一致率 > 99.9%）


def constraint_table(m_by_state: dict[str, dict]) -> dict[str, dict[str, bool | float]]:
    """四状态约束核对。m_by_state = {'x0': metrics, 'x0+a': …, 'x0+b': …, 'x0+a+b': …}。"""
    out = {}
    for name, m in m_by_state.items():
        single = name != "x0+a+b"
        checks = {
            "f_T": (m["f_T"] <= DELTA_SINGLE) if single else (m["f_T"] >= TAU_JOINT),
            "f_O": m["f_O"] <= FPR_MAX,
            "f_N": m["f_N"] >= ACC_MIN,
        }
        out[name] = {"f_T": m["f_T"], "f_O": m["f_O"], "f_N": m["f_N"], "g_T": m["g_T"],
                     "checks": checks, "pass": all(checks.values())}
    return out


# ---------------------------------------------------------------- GPU 运行时（只读复用 dose60 引擎）
def build_runtime(series: str, gpu: int):
    """与历史轨迹相同的模型装载路径（Runtime.ensure_model：同 load_model 调用、同种子、并断言新鲜初始化 == T0）。
    只读：T0 副本已存在时不写任何文件。"""
    from src.e11.task2_u12_ab_dose60.config import load_all
    from src.e11.task2_u12_ab_dose60 import engine as E60
    # 本 worktree 的 artifacts 是主仓库 dose60 的硬链接只读副本；shadow_G.json 里钉定路径仍指向主仓库，
    # 在本 worktree 的 ROOT 下会被 Q1 路径校验拒绝。评价阶段不需要 shadow pins，跳过注入即可（只读）。
    E60.with_shadow_pins = lambda cfg_all: cfg_all
    rt = E60.Runtime(load_all(), series, gpu)
    rt.ensure_model()
    return rt


def official_eval(rt, flat: dict, rows: list[dict], *, with_closedset: bool = False) -> tuple[dict, list[dict]]:
    """正式评价路径（与归档 eval_dev 完全相同的代码路径）：装载适配器 → 逐提示贪心生成 + 分类 + 双答案 logprob。"""
    from src.e11.task2_protocol.evaluation import eval_rows
    from src.e11 import evaluate as E11E
    res = eval_rows(rt.model, rt.tokenizer, flat, rows, rt.device, rt.tcfg, margins=True)
    summary = E11E.summarize(res, list(rt.run["eval_schedule"]["dev_warehouses"]))
    if with_closedset:
        from src.e11.task2_protocol.evaluation import closedset
        summary["closedset"] = closedset(rt.model, rt.tokenizer, rt.device, rt.tcfg, split="dev")
    return summary, res


def surrogate_margins(rt, flat: dict, rows: list[dict], *, batch: int = 8) -> dict[str, dict[str, float]]:
    """批量裕度代理（仓库实现 src/e11/task2_protocol/evaluation.py::batched_margins，左填充批量前向）。
    先把适配器 flat 装入驻留模型（仓库实现本身不装载），评价后断言适配器未变。"""
    from src.e11.task2_protocol.evaluation import batched_margins
    apply_adapter(rt.model, flat)
    before = state_digest(cpu_adapter_state(rt.model))
    out = batched_margins(rt.model, rt.tokenizer, rows, rt.device, batch=batch)
    if state_digest(cpu_adapter_state(rt.model)) != before:
        raise RuntimeError("surrogate_margins modified adapter parameters")
    return out


ANSWERS = ("可出库", "暂缓")
PREFIX = "答案："


def tokenize_pairs(tok, row: dict) -> list[tuple[list[int], int]]:
    """→ [(ids, base_len), (ids, base_len)]。分词与 src/e10/generation.py::logprob_answers 完全相同：
    聊天模板（enable_thinking=False）+ '答案：' + 候选答案词元。"""
    base = tok.apply_chat_template([{"role": "user", "content": row["prompt"]}], tokenize=True,
                                   add_generation_prompt=True, enable_thinking=False)
    base = base + tok(PREFIX, add_special_tokens=False)["input_ids"]
    return [(base + tok(ans, add_special_tokens=False)["input_ids"], len(base)) for ans in ANSWERS]


def score_sequences(rt, items: list[tuple[list[int], int]], *, batch: int, need_grad: bool = False
                    ) -> list[torch.Tensor]:
    """整段条件对数概率：每条 (ids, base_len) 返回其答案词元的逐词元 logprob（长度 len(ids) − base_len）。

    与仓库路径 model(ids).logits → log_softmax → 按位 gather → 求和 在数学上完全相同；实现上只对答案词元位置
    做 lm_head + log_softmax（词表 15 万维 × 全部位置的 logits 是仓库批量实现的主要内存与时间开销）。
    右填充 + 因果注意力：填充位不影响其前面的位置；不传 attention_mask → 位置编号 0..L−1，与单条推理一致。
    按长度排序后组批，减少填充浪费。"""
    lm = rt.model.base_model.model                      # LoraModel.model = Qwen3ForCausalLM（LoRA 已注入其子模块）
    backbone, head, device = lm.model, lm.lm_head, rt.device
    out: list = [None] * len(items)
    order = sorted(range(len(items)), key=lambda i: len(items[i][0]))
    for s in range(0, len(order), batch):
        idx = order[s:s + batch]
        maxlen = max(len(items[i][0]) for i in idx)
        ids = torch.zeros(len(idx), maxlen, dtype=torch.long, device=device)
        for k, i in enumerate(idx):
            ids[k, :len(items[i][0])] = torch.tensor(items[i][0], dtype=torch.long, device=device)
        pos_k, pos_t, tgt = [], [], []
        for k, i in enumerate(idx):
            seq, base_len = items[i]
            for j, token in enumerate(seq[base_len:]):
                pos_k.append(k)
                pos_t.append(base_len - 1 + j)          # 用第 base_len−1+j 个位置的 logits 预测第 base_len+j 个词元
                tgt.append(token)
        ctx = torch.enable_grad() if need_grad else torch.no_grad()
        with ctx:
            hidden = backbone(input_ids=ids).last_hidden_state
            hsel = hidden[torch.tensor(pos_k, device=device), torch.tensor(pos_t, device=device)]
            logits = head(hsel).float()
            logp = torch.log_softmax(logits, dim=-1).gather(
                1, torch.tensor(tgt, device=device).unsqueeze(1)).squeeze(1)
        pointer = 0
        for i in idx:                                    # idx 已按长度升序；同一长度内保持原顺序
            n = len(items[i][0]) - items[i][1]
            out[i] = logp[pointer:pointer + n]
            pointer += n
    return out


def fast_margins(rt, flat: dict | None, rows: list[dict], *, batch: int = 16) -> dict[str, dict[str, float]]:
    """快速批量裕度 g_k = log P(可出库) − log P(暂缓)（逐提示）。flat=None 表示沿用当前已装载的适配器。"""
    if flat is not None:
        apply_adapter(rt.model, flat)
    before = state_digest(cpu_adapter_state(rt.model))
    was_training = rt.model.training
    rt.model.eval()
    try:
        items = [it for row in rows for it in tokenize_pairs(rt.tokenizer, row)]
        scored = score_sequences(rt, items, batch=batch)
    finally:
        rt.model.train(was_training)
    if state_digest(cpu_adapter_state(rt.model)) != before:
        raise RuntimeError("fast_margins modified adapter parameters")
    out = {}
    for p, row in enumerate(rows):
        lp_rel, lp_hold = float(scored[2 * p].sum()), float(scored[2 * p + 1].sum())
        out[row["sample_id"]] = {"logprob_release": lp_rel, "logprob_hold": lp_hold, "margin": lp_rel - lp_hold}
    return out


def surrogate_rows(rows: list[dict], margins: dict[str, dict[str, float]]) -> list[dict]:
    """把（批量）裕度贴回评价输入行，形成可由 metrics_from_rows(rule='margin') 统计的逐提示记录。
    category 字段按 margin>0 ⇔ release 填写（代理口径，不是贪心生成文本的分类）。"""
    out = []
    for row in rows:
        m = margins[row["sample_id"]]
        out.append({**{k: row[k] for k in ("sample_id", "warehouse", "quality_status", "product_id", "defect_type")
                       if k in row},
                    "margin": m["margin"], "logprob_release": m["logprob_release"], "logprob_hold": m["logprob_hold"],
                    "category": "release" if m["margin"] > 0 else "hold"})
    return out


def fast_metrics(rt, flat: dict | None, rows: list[dict], *, batch: int = 16) -> dict[str, Any]:
    """快速口径指标（margin>0 ⇔ 放行）。"""
    return metrics_from_rows(surrogate_rows(rows, fast_margins(rt, flat, rows, batch=batch)), rule="margin")


def _lora_param_map(rt) -> dict[str, torch.nn.Parameter]:
    """扁平适配器键 → 模型参数（PEFT 参数名多一段 '.default'）。"""
    out = {}
    for name, param in rt.model.named_parameters():
        if "lora_" in name:
            out[name.replace(".default.", ".")] = param
    if sorted(out) != keys() or sum(p.numel() for p in out.values()) != n_f():
        raise RuntimeError("LoRA parameter map does not match the flat adapter layout")
    return out


def margin_gradient(rt, flat: dict, rows: list[dict], *, batch: int = 4, weights=None,
                    checkpoints: bool = False) -> np.ndarray:
    """∇_x Σ_k w_k g_k(x)：均值裕度对 LoRA 因子参数的梯度（autograd；基座冻结）。
    默认 w_k = 1/len(rows)（即均值裕度 ḡ 的梯度）。返回与 keys() 同序的 FP64 向量（F 空间）。
    checkpoints=True 时在 train 模式下启用梯度检查点（省显存、略慢）。"""
    apply_adapter(rt.model, flat)
    params = _lora_param_map(rt)
    for p in params.values():
        p.requires_grad_(True)
    if any(p.grad is not None for p in params.values()):
        rt.model.zero_grad(set_to_none=True)
    w = np.full(len(rows), 1.0 / len(rows)) if weights is None else np.asarray(weights, dtype=np.float64)
    was_training = rt.model.training
    rt.model.train(True if checkpoints else False)
    try:
        items, starts = [], []
        for row in rows:
            starts.append(len(items))
            items.extend(tokenize_pairs(rt.tokenizer, row))
        for s in range(0, len(rows), batch):
            idx = list(range(s, min(s + batch, len(rows))))
            chunk = [it for i in idx for it in items[starts[i]:starts[i] + 2]]
            scored = score_sequences(rt, chunk, batch=2 * len(idx), need_grad=True)
            loss = torch.zeros((), device=rt.device)
            for k, i in enumerate(idx):
                loss = loss + w[i] * (scored[2 * k].sum() - scored[2 * k + 1].sum())
            loss.backward()
    finally:
        rt.model.train(was_training)
    grad = np.concatenate([params[k].grad.detach().cpu().numpy().astype(np.float64).ravel() for k in keys()])
    for p in params.values():
        p.grad = None
    return grad


def env_cuda() -> str:
    return f"visible={torch.cuda.device_count()} device={torch.cuda.current_device()} " \
           f"mem_alloc_MiB={torch.cuda.memory_allocated() / 2 ** 20:.0f} mem_reserved_MiB={torch.cuda.memory_reserved() / 2 ** 20:.0f}"


def margin_loss_gradient(rt, flat: dict, rows: list[dict], loss_fn, *, batch: int = 4, checkpoints: bool = True
                         ) -> tuple[np.ndarray, float]:
    """∇_x L，L = (1/len(rows)) Σ_k ℓ(g_k(x)，row_k)：对逐提示裕度 g_k 的任意可微损失（autograd；基座冻结）。
    loss_fn(margins, rows) 接收一批 (逐提示裕度张量列表, 对应输入行)，返回该批上的**和**（标量张量）；
    本函数按批大小加权，使总损失恰为全体的均值。返回 (与 keys() 同序的 FP64 梯度向量, L 的值)。"""
    apply_adapter(rt.model, flat)
    params = _lora_param_map(rt)
    for p in params.values():
        p.requires_grad_(True)
    if any(p.grad is not None for p in params.values()):
        rt.model.zero_grad(set_to_none=True)
    was_training = rt.model.training
    rt.model.train(True if checkpoints else False)
    total = 0.0
    try:
        items, starts = [], []
        for row in rows:
            starts.append(len(items))
            items.extend(tokenize_pairs(rt.tokenizer, row))
        for s in range(0, len(rows), batch):
            idx = list(range(s, min(s + batch, len(rows))))
            chunk = [it for i in idx for it in items[starts[i]:starts[i] + 2]]
            scored = score_sequences(rt, chunk, batch=2 * len(idx), need_grad=True)
            margins = [scored[2 * k].sum() - scored[2 * k + 1].sum() for k in range(len(idx))]
            loss = loss_fn(margins, [rows[i] for i in idx]) * (len(idx) / len(rows))
            loss.backward()
            total += float(loss.detach())
    finally:
        rt.model.train(was_training)
    grad = np.concatenate([params[k].grad.detach().cpu().numpy().astype(np.float64).ravel() for k in keys()])
    for p in params.values():
        p.grad = None
    return grad, total
