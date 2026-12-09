"""训练锁：跨进程排他（同一轨迹同一时刻只允许一个持有进程）。

排他性由内核保证：os.open(O_CREAT|O_EXCL) 只允许一个进程创建成功，另一个得到 EEXIST——不存在
"检查不存在 → 写入" 的竞争窗口。
- acquire（fail-fast）：锁被存活 PID 持有 → CheckpointError；崩溃残留（PID 已死）→ 告警后清除并重试排他创建；
  锁文件不可解析 → 保守拒绝（人工核查后再删，不自动清除）；
- release：只能删除当前进程持有的锁（PID 不符 → 告警不删）。
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from src.errors import CheckpointError


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True        # 属于其他用户的存活进程——仍按活动处理
    return True


class TrainLock:
    def __init__(self, lock_dir: Path, *, label: str) -> None:
        self.path = Path(lock_dir) / ".train.lock.json"
        self.label = label
        self._held = False

    def _payload(self, note: str) -> bytes:
        return json.dumps({"pid": os.getpid(), "label": self.label, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
                           "cmdline": " ".join(sys.argv), "note": note}, ensure_ascii=False, indent=1).encode("utf-8")

    def _holder(self) -> dict[str, Any] | None:
        """读取现存锁：不存在 → None；不可解析 → CheckpointError；PID 已死 → 清除残留并返回 None；存活 → 持有者信息。"""
        try:
            before = self.path.stat()
            holder = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (OSError, json.JSONDecodeError) as error:
            raise CheckpointError(f"Unparseable lock file (manual inspection required, not removed): {self.path}: {error}")
        pid = holder.get("pid") if isinstance(holder, dict) else None
        if not isinstance(pid, int):
            raise CheckpointError(f"Lock file without a valid pid (not removed): {self.path}")
        if _alive(pid):
            return holder
        try:                                    # 崩溃残留：inode 未变才清除（避免误删他人新建的锁）
            if self.path.stat().st_ino == before.st_ino:
                self.path.unlink()
        except FileNotFoundError:
            pass
        print(f"[u12ab:lock] removed stale lock left by dead pid {pid}: {self.path}", flush=True)
        return None

    def acquire(self, note: str = "") -> None:
        for _ in range(3):
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            except FileExistsError:
                holder = self._holder()
                if holder is not None:
                    raise CheckpointError(f"{self.label}: already held by pid {holder['pid']} "
                                          f"(note: {holder.get('note')}); refusing concurrent run")
                continue
            try:
                data = self._payload(note)
                while data:
                    data = data[os.write(fd, data):]
            finally:
                os.close(fd)
            self._held = True
            return
        raise CheckpointError(f"{self.label}: could not acquire the training lock: {self.path}")

    def release(self) -> None:
        if not self._held:
            return
        self._held = False
        try:
            holder = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            holder = None
        if isinstance(holder, dict) and holder.get("pid") == os.getpid():
            self.path.unlink(missing_ok=True)
        else:
            print(f"[u12ab:lock] lock file not owned by this process; left in place: {self.path}", flush=True)

    def __enter__(self) -> "TrainLock":
        self.acquire()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()
