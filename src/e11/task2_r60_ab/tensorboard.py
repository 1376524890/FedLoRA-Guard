"""TensorBoard 实时记录（设计 §8）：训练/搜索/分支评价/交互/检测全部直写 Event 文件。

- N0Observer 适配 LocalTrainer 的只读 observer 接口（on_round_start / on_microbatch /
  on_grad_clipped / on_optimizer_step / on_round_end），只记录、不修改任何训练状态；
- TBLogger 包裹 torch.utils.tensorboard.SummaryWriter，按优化步/候选/分支评价 flush；
- 候选搜索用 candidate_index 作为 global_step；最终评价用固定 FINAL_STEP。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

FINAL_STEP = 1_000_000  # 最终分支评价的固定 step（设计 §8：不与 candidate_index 混用）


class TBLogger:
    def __init__(self, log_dir: str | Path) -> None:
        from torch.utils.tensorboard import SummaryWriter
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(log_dir=str(self.log_dir), flush_secs=30)

    def scalar(self, tag: str, value: float, step: int, *, flush: bool = False) -> None:
        if value is None:
            return
        self.writer.add_scalar(tag, float(value), global_step=int(step))
        if flush:
            self.writer.flush()

    def scalars(self, prefix: str, values: dict[str, float], step: int, *, flush: bool = False) -> None:
        for k, v in values.items():
            self.scalar(f"{prefix}/{k}" if prefix else k, v, step)
        if flush:
            self.writer.flush()

    def flush(self) -> None:
        self.writer.flush()

    def close(self) -> None:
        self.writer.flush()
        self.writer.close()


class N0Observer:
    """LocalTrainer 只读观察者：逐步损失/梯度范数直写 TensorBoard。

    语义：train/N0/loss = 该优化步两个 microbatch 原始损失的平均（即该步训练损失）；
    global_step = 优化步序号（1..10）。禁止在回调里修改模型/优化器/随机数状态。
    """

    def __init__(self, tb: TBLogger) -> None:
        self.tb = tb
        self._step_losses: list[float] = []
        self.round_info: dict[str, Any] = {}

    def on_round_start(self, *, round_index: int, sample_ids: list[str], steps: int,
                       accumulation: int) -> None:
        self.round_info = {"round": round_index, "n_samples": len(sample_ids), "steps": steps,
                           "accumulation": accumulation}
        self.tb.scalar("train/N0/samples", len(sample_ids), 0)

    def on_microbatch(self, *, position: int, record: dict, loss_unscaled: float) -> None:
        self._step_losses.append(float(loss_unscaled))

    def on_grad_clipped(self, *, step: int, pre_norm: float, clip_coefficient: float,
                        post_norm: float) -> None:
        self.tb.scalar("train/N0/grad_pre_norm", pre_norm, step)

    def on_optimizer_step(self, *, step: int, model, optimizer, scheduler, loader_generator) -> None:
        losses = self._step_losses
        mean = sum(losses) / len(losses) if losses else float("nan")
        self.tb.scalar("train/N0/loss", mean, step, flush=True)
        self._step_losses = []

    def on_round_end(self, *, round_index: int, result: dict) -> None:
        self.tb.scalar("train/N0/average_loss", result.get("average_loss"), FINAL_STEP, flush=True)
        self.tb.scalar("train/N0/elapsed_seconds", result.get("elapsed_seconds"), FINAL_STEP, flush=True)


def tb_smoke(cfg: dict[str, Any]) -> dict[str, Any]:
    """写入并回读一对 Event 文件，验证 tag 与 step 完整（Agent Prompt 工作九）。"""
    import time

    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    root = Path(cfg["tensorboard"]["log_dir"]) / "_smoke"
    if root.exists():
        import shutil
        shutil.rmtree(root)
    tb = TBLogger(root)
    tb.scalar("smoke/scalar", 1.5, 0)
    tb.scalar("smoke/scalar", 2.5, 1, flush=True)
    tb.close()
    time.sleep(0.2)
    acc = EventAccumulator(str(root))
    acc.Reload()
    tags = acc.Tags().get("scalars", [])
    events = acc.Scalars("smoke/scalar") if "smoke/scalar" in tags else []
    ok = [e.step for e in events] == [0, 1] and [e.value for e in events] == [1.5, 2.5]
    return {"ok": ok, "detail": f"tags={tags} steps={[e.step for e in events]}", "dir": str(root)}
