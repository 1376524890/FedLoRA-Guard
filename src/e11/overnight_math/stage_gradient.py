"""阶段 gradient（任务书第三节）：历史梯度信息核查 → gradient_availability.json。

检查对象（仅 16 条真实轨迹相关产物；shadow_* / smoke 仅计数并标注排除）：
  1. 训练日志  logs/e11_task2_u12_ab_dose60_20261209/*_traj_*_S1__*.log
  2. TensorBoard / 事件文件（artifacts、logs、runs、wandb）
  3. checkpoint / 优化器状态（*.pt / *.pth / *.ckpt / *.bin；ckpt 目录）
  4. uploads/*.meta.json 与 round_manifest.json 的字段
  5. 代码事实：clip_grad_norm_ 是否计算、observer 是否挂载、优化器状态是否保留
严格区分：真实梯度 / 梯度范数（裁剪前后）/ 优化器动量 / 参数更新量 / 客户端本地更新量 / 训练损失。
注意：HF 警告 "Caching is incompatible with gradient checkpointing" 含 gradient 字样，但不是梯度记录，单独计数。
"""
from __future__ import annotations

import re
import time
from collections import Counter

from src.e11.overnight_math import common as C

LOG_RE = re.compile(r"^(dolly|pku)_(s42|s2026)_traj_(00|U1|U2|U12)_S1__.*\.log$")
GRAD_TOKEN = re.compile(r"grad(_norm|ient_norm|\s*=|\s*:|\s[0-9.])|clip|pre_norm|post_norm|unclipped", re.I)
LOSS_TOKEN = re.compile(r"\bloss\b", re.I)


def classify_line(line: str) -> str:
    if "Caching is incompatible with gradient checkpointing" in line:
        return "hf_warning_caching_gradient_checkpointing"
    if "The following generation flags are not valid" in line:
        return "hf_warning_generation_flags"
    if line.startswith("[u12ab:"):
        return "engine_progress"
    if "recovery:" in line:
        return "recovery"
    if line.startswith('{"stage"'):
        return "result_json"
    if "EXIT:" in line:
        return "exit"
    if "Loading checkpoint shards" in line:
        return "progress_bar"
    if "use_cache=True" in line:
        return "hf_warning_use_cache"
    return "other"


def run(args) -> None:  # noqa: ARG001
    t0 = time.time()
    C.log("[gradient] 1/5 扫描 16 条轨迹训练日志")
    logs = sorted(p for p in C.RUN_LOG_DIR.glob("*.log") if LOG_RE.match(p.name))
    per_log = []
    class_tot: Counter = Counter()
    grad_like_tot = 0
    loss_like_tot = 0
    loss_like_examples = []
    C.set_progress("gradient", "训练日志扫描", max(1, len(logs)))
    for i, p in enumerate(logs, 1):
        m = LOG_RE.match(p.name)
        counts: Counter = Counter()
        grad_like = 0
        loss_like = 0
        with open(p, encoding="utf-8", errors="replace") as f:
            for line in f:
                kind = classify_line(line)
                counts[kind] += 1
                if kind not in ("hf_warning_caching_gradient_checkpointing", "hf_warning_generation_flags", "progress_bar"):
                    if GRAD_TOKEN.search(line):
                        grad_like += 1
                    if LOSS_TOKEN.search(line):
                        loss_like += 1
                        if len(loss_like_examples) < 5:
                            loss_like_examples.append(line.strip()[:160])
        class_tot.update(counts)
        grad_like_tot += grad_like
        loss_like_tot += loss_like
        per_log.append({"file": p.name, "series": f"{m.group(1)}_{m.group(2)}", "branch": m.group(3),
                        "lines": sum(counts.values()), "line_classes": dict(sorted(counts.items())),
                        "lines_with_grad_like_tokens": grad_like, "lines_with_loss_token": loss_like,
                        "size_bytes": p.stat().st_size})
        C.tick(i, len(logs), p.name)
    in_scope = {(per_log_["series"], per_log_["branch"]) for per_log_ in per_log}
    missing_logs = [(s, b) for s in C.SERIES for b in ("00", "U1", "U2", "U12") if (s, b) not in in_scope]
    n_logs_per_traj = Counter((x["series"], x["branch"]) for x in per_log)
    C.log(f"[gradient] 日志 {len(logs)} 个，覆盖 {len(in_scope)}/16 轨迹；缺失 {missing_logs}；梯度样记号行 {grad_like_tot}；"
          f"loss 记号行 {loss_like_tot}（{C.fmt_hms(time.time() - t0)}）")

    C.log("[gradient] 2/5 搜索 TensorBoard / 事件文件")
    tb_files = []
    for root in (C.ART, C.RUN_LOG_DIR, C.ROOT / "runs", C.ROOT / "wandb", C.ROOT / "logs"):
        if root.exists():
            tb_files += [p for p in root.rglob("*") if p.is_file() and ("tfevents" in p.name or p.suffix in (".tb", ".tensorboard"))]
    tb_in_scope = [str(p.relative_to(C.ROOT)) for p in tb_files if re.search(r"/traj_(00|U1|U2|U12)/", str(p))]
    tb_excluded = [str(p.relative_to(C.ROOT)) for p in tb_files if not re.search(r"/traj_(00|U1|U2|U12)/", str(p))]

    C.log("[gradient] 3/5 搜索 checkpoint / 优化器状态文件")
    ckpt_files = [p for p in C.ART.rglob("*") if p.is_file() and p.suffix in (".pt", ".pth", ".ckpt", ".bin", ".opt")]
    def _scope(p) -> str:
        s = str(p)
        if "/traj_" in s:
            return "in_scope_trajectory"
        if "/shadow_" in s:
            return "excluded_shadow"
        if "/smoke/" in s:
            return "excluded_smoke"
        return "other"
    ckpt_scope: Counter = Counter(_scope(p) for p in ckpt_files)
    ckpt_names_excluded: Counter = Counter(p.name for p in ckpt_files if _scope(p) != "in_scope_trajectory")
    ckpt_dirs = [str(p.relative_to(C.ROOT)) for p in C.ART.rglob("ckpt") if p.is_dir()]
    ckpt_dirs_scope: Counter = Counter(_scope(p) for p in C.ART.rglob("ckpt") if p.is_dir())
    training_state_pt = [str(p.relative_to(C.ROOT)) for p in C.ART.rglob("training_state.pt")]
    training_state_in_scope = [p for p in training_state_pt if re.search(r"/traj_(00|U1|U2|U12)/", p)]

    C.log("[gradient] 4/5 核查 uploads meta / round_manifest 字段（16 × 60 轮）")
    meta_keys: Counter = Counter()
    manifest_keys: Counter = Counter()
    upload_entry_keys: Counter = Counter()
    n_manifests = 0
    n_meta = 0
    grad_key_hits = []
    C.set_progress("gradient", "manifest 字段核查", len(C.SERIES) * len(C.B) * 60)
    done = 0
    for s in C.SERIES:
        for b in C.B:
            t = C.TRAJ_OF[b]
            for r in C.PROBE_ROUNDS:
                rd = C.ART / s / t / f"round_{r:03d}"
                man = rd / "round_manifest.json"
                if man.exists():
                    n_manifests += 1
                    mj = C.read_json(man)
                    manifest_keys.update(mj.keys())
                    for name, up in (mj.get("uploads") or {}).items():
                        upload_entry_keys.update(up.keys())
                        if any("grad" in k.lower() or "clip" in k.lower() for k in up):
                            grad_key_hits.append(f"{s}/{t}/r{r}/{name}")
                for mp in sorted((rd / "uploads").glob("*.meta.json")):
                    n_meta += 1
                    mj = C.read_json(mp)
                    meta_keys.update(mj.keys())
                    if any("grad" in k.lower() or "clip" in k.lower() for k in mj):
                        grad_key_hits.append(str(mp.relative_to(C.ROOT)))
                done += 1
                if done % 240 == 0:
                    C.tick(done, len(C.SERIES) * len(C.B) * 60, f"{s}/{b}")
            C.check_budget("gradient manifests")
    C.tick(done, done)

    C.log("[gradient] 5/5 代码与配置事实")
    fed_cfg = {}
    try:
        import yaml
        cfg = yaml.safe_load(C.CONFIG_YAML.read_text(encoding="utf-8"))

        def _find(d, key):
            if isinstance(d, dict):
                if key in d:
                    return d[key]
                for v in d.values():
                    hit = _find(v, key)
                    if hit is not None:
                        return hit
            return None
        for k in ("optimizer", "learning_rate", "weight_decay", "max_grad_norm", "optimizer_state", "local_optimizer_steps",
                  "micro_batch_size", "gradient_accumulation_steps", "total_rounds", "clients_per_round", "aggregator", "learning_rate_scheduler"):
            if _find(cfg, k) is not None:
                fed_cfg[k] = _find(cfg, k)
    except Exception as e:  # yaml 不可用时退化为正则
        txt = C.CONFIG_YAML.read_text(encoding="utf-8")
        for k in ("optimizer", "learning_rate", "weight_decay", "max_grad_norm", "optimizer_state", "local_optimizer_steps",
                  "micro_batch_size", "gradient_accumulation_steps"):
            m = re.search(rf"^\s*{k}:\s*(.+)$", txt, re.M)
            if m:
                fed_cfg[k] = m.group(1).strip()
        fed_cfg["_parse"] = f"regex fallback ({type(e).__name__})"
    local_lines = C.LOCAL_PY.read_text(encoding="utf-8").splitlines()
    clip_lines = [{"line": i + 1, "text": l.strip()[:140]} for i, l in enumerate(local_lines)
                  if "clip_grad_norm_" in l or "on_grad_clipped" in l or "AdamW(" in l or "average_loss" in l]
    engine_py = C.ROOT / "src/e11/task2_protocol/engine.py"
    engine_lines = engine_py.read_text(encoding="utf-8").splitlines()
    trainer_ctor = [{"line": i + 1, "text": l.strip()[:140]} for i, l in enumerate(engine_lines) if "LocalTrainer(" in l]
    observer_in_ctor = any("observer" in l for l in engine_lines[trainer_ctor[0]["line"] - 1: trainer_ctor[0]["line"] + 4]) if trainer_ctor else None
    dose60_observer_refs = sum(1 for p in (C.ROOT / "src/e11/task2_u12_ab_dose60").glob("*.py") for l in p.read_text(encoding="utf-8").splitlines() if "observer" in l)
    protocol_observer_refs = sum(1 for p in (C.ROOT / "src/e11/task2_protocol").glob("*.py") for l in p.read_text(encoding="utf-8").splitlines() if "observer" in l)

    loss_vals = 0
    for s in C.SERIES:
        for b in C.B:
            for r in (1, 30, 60):
                man = C.ART / s / C.TRAJ_OF[b] / f"round_{r:03d}" / "round_manifest.json"
                if man.exists():
                    for up in (C.read_json(man).get("uploads") or {}).values():
                        if up.get("average_loss") is not None:
                            loss_vals += 1

    result = {
        "kind": "e11_task3_overnight_gradient_availability",
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "scope": "16 条真实四分支 dose60 轨迹（4 系列 × traj_00/U1/U2/U12）；shadow_* / smoke / RGS / λ 搜索排除",
        "summary": {
            "raw_gradient_records": "不可得（未落盘）",
            "gradient_norm_pre_clip": "不可得（训练时计算但未持久化：observer 未挂载）",
            "gradient_norm_post_clip": "不可得（同上）",
            "clip_statistics": "不可得（同上；仅知 max_grad_norm=1.0 的裁剪配置）",
            "historical_loss_curve": "部分可得：每客户端任务 1 个 average_loss（每样本平均，非逐步）；本轮整理为 loss_curves.csv",
            "saved_curvature": "不可得（训练与评价均未计算）",
            "optimizer_momentum": "不可得（AdamW 每客户端-轮重建；轮内 checkpoint 轮结束后清理；仅 shadow_r046 残留 training_state.pt，属排除范围）",
            "parameter_update": "可得：global_XXX.safetensors（FedAvg 聚合增量），‖Δx_t‖_F 已在 param_change_per_round.csv",
            "client_local_update": "可得：uploads/*.safetensors（客户端 10 步 AdamW 后的本地增量）；范数见 detection_rounds.jsonl",
        },
        "training_logs": {
            "dir": str(C.RUN_LOG_DIR.relative_to(C.ROOT)),
            "n_logs_in_scope": len(logs),
            "trajectories_covered": len(in_scope),
            "logs_per_trajectory": {f"{s}/{b}": n for (s, b), n in sorted(n_logs_per_traj.items())},
            "trajectories_without_log": [f"{s}/{b}" for s, b in missing_logs],
            "total_lines": sum(x["lines"] for x in per_log),
            "line_classes_total": dict(sorted(class_tot.items())),
            "lines_with_grad_like_tokens_excluding_hf_warnings": grad_like_tot,
            "lines_with_loss_token_excluding_hf_warnings": loss_like_tot,
            "loss_like_examples": loss_like_examples,
            "pitfall": "HF 警告 'Caching is incompatible with gradient checkpointing' 每条轨迹数万行，含 'gradient' 字样但不是梯度记录；"
                       "按关键字粗略 grep 会误判为存在梯度日志。",
            "per_log": per_log,
        },
        "tensorboard": {"files_found": len(tb_files), "in_scope_trajectory": tb_in_scope, "excluded_or_other": tb_excluded[:50],
                        "n_excluded_or_other": len(tb_excluded)},
        "checkpoints_and_optimizer_state": {
            "files_by_scope": dict(ckpt_scope),
            "names_outside_trajectory_scope": dict(ckpt_names_excluded.most_common(10)),
            "training_state_pt_total": len(training_state_pt),
            "training_state_pt_in_scope": training_state_in_scope,
            "training_state_pt_excluded_count": len(training_state_pt) - len(training_state_in_scope),
            "ckpt_dirs_by_scope": dict(ckpt_dirs_scope),
            "ckpt_dirs_sample": ckpt_dirs[:6],
            "note": "training_state.pt 含 AdamW 动量，但仅存在于 shadow_r046/ckpt（影子实验，任务书排除）；"
                    "真实轨迹按 checkpoint_keep_steps=0 轮内保留、轮完成后清理，故无残留。",
        },
        "artifact_fields": {
            "round_manifests_read": n_manifests,
            "upload_metas_read": n_meta,
            "round_manifest_top_keys": sorted(manifest_keys),
            "manifest_upload_entry_keys": sorted(upload_entry_keys),
            "upload_meta_keys": sorted(meta_keys),
            "any_key_with_grad_or_clip": bool(grad_key_hits),
            "grad_key_hits_sample": grad_key_hits[:10],
            "average_loss_values_sampled": loss_vals,
        },
        "code_facts": {
            "config_file": str(C.CONFIG_YAML.relative_to(C.ROOT)),
            "training_config": fed_cfg,
            "local_py_evidence": clip_lines,
            "trainer_construction": {"file": str(engine_py.relative_to(C.ROOT)), "lines": trainer_ctor,
                                    "observer_argument_passed": observer_in_ctor},
            "observer_references_in_dose60_package": dose60_observer_refs,
            "observer_references_in_task2_protocol_package": protocol_observer_refs,
            "conclusion": "src/train/local.py:173 每个优化器步调用 clip_grad_norm_ 得到裁剪前总范数（返回值仅用于有限性检查），"
                          "pre/post 范数与裁剪系数只在 self.observer 非空时经 on_grad_clipped 记录；"
                          "dose60 引擎构造 LocalTrainer 时未传 observer（默认 None），因此梯度范数未落盘。",
            "loss_definition": "average_loss = loss_sum / steps，loss_sum 累加每个微批次的 raw_loss / gradient_accumulation_steps；"
                               "accumulation=2、steps=10、每任务 20 个样本 ⇒ average_loss = 每样本平均训练损失（每任务 1 值，非逐步）。",
        },
        "distinction": [
            {"item": "真实梯度", "definition": "∇ℓ(x; ξ)：每个微批次对 LoRA 因子参数的梯度向量（F 空间，n=8,716,288 维）",
             "status": "不可得", "what_exists": "无任何逐样本 / 逐步梯度数值", "cannot_substitute": "不得用参数更新量或动量代替"},
            {"item": "梯度范数（裁剪前 / 后）", "definition": "‖∇‖_2 在一个优化器步上对全部可训参数的总范数；裁剪后 = 裁剪前 × min(1, 1.0/裁剪前)",
             "status": "不可得", "what_exists": "仅裁剪阈值 max_grad_norm=1.0（配置）", "cannot_substitute": "不得用 ‖Δx_t‖ 代替"},
            {"item": "优化器动量", "definition": "AdamW 的一阶 / 二阶矩 m̂、v̂（每个客户端任务内 10 步）",
             "status": "不可得", "what_exists": "无；optimizer_state: reset_per_local_task，训练后无保留", "cannot_substitute": "动量是梯度的偏置校正滑动平均，不等于梯度"},
            {"item": "参数更新量 Δx_t", "definition": "x_t − x_{t−1}：服务器 FedAvg 对 10 个客户端增量的加权平均（F 空间）",
             "status": "已获得", "what_exists": "global_001..060.safetensors；‖Δx_t‖_F 见 param_change_per_round.csv",
             "cannot_substitute": "Δx_t = Σ_i w_i Δ_i，Δ_i = Σ_{k≤10} AdamW 步（lr=1e-4，预条件 + 裁剪），不可逆推出梯度"},
            {"item": "客户端本地更新量 Δ_i", "definition": "客户端 10 步 AdamW 后的适配器增量（uploads/*.safetensors）",
             "status": "已获得", "what_exists": "960 个 upload 文件；W 空间范数与两两余弦见 detection_rounds.jsonl",
             "cannot_substitute": "同上；‖Δ_i‖ 不是梯度范数"},
            {"item": "训练损失", "definition": "每任务 average_loss（每样本平均 CE 损失，20 样本）",
             "status": "已获得（任务粒度）", "what_exists": "uploads/*.meta.json average_loss（16 × 60 × 10 = 9,600 值）→ loss_curves.csv",
             "cannot_substitute": "损失差分 / 损失值不含梯度方向或范数信息"},
        ],
        "elapsed_s": round(time.time() - t0, 1),
    }
    C.write_json(C.OUT / "gradient_availability.json", result)
    C.log(f"[gradient] 写出 gradient_availability.json；tensorboard in-scope={len(tb_in_scope)}；"
          f"ckpt in-scope={ckpt_scope.get('in_scope_trajectory', 0)}；training_state.pt in-scope={len(training_state_in_scope)}")
