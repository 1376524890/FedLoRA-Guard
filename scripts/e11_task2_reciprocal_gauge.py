#!/usr/bin/env python
"""E11 Task2 Reciprocal Gauge Split 入口（等价于 python -m src.e11.task2_reciprocal_gauge.run）。

用法：
  python scripts/e11_task2_reciprocal_gauge.py --stage audit|construct|replay|evaluate|detect|report|all [--series S] [--gpu N]
阶段说明见 src/e11/task2_reciprocal_gauge/run.py 模块文档。CPU 阶段请设置 CUDA_VISIBLE_DEVICES=""。
"""
from __future__ import annotations

import sys

from src.e11.task2_reciprocal_gauge.run import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
