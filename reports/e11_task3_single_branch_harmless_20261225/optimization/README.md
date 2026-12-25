# 优化循环 / 监控机制

- 队列：`queue.json`（任务 schema：id, cmd, log, expect, note；status: pending/running/done/failed）
- 执行器：`scripts/e11_task3_sbh/opt_loop.py`（顺序执行；stdout 写 log；心跳 `heartbeat.json`；状态 `state.json`）
- 看门狗：`scripts/e11_task3_sbh/watchdog.py`（cron 每 5 分钟）：队列 pending 且 loop 未运行则重启；磁盘可用 <150GB 清理非核心临时文件；若 `AUTOWAKE` 存在且项目 cwd 无 claude 进程且有 pending 任务则通过 tmux 启动 headless Claude（冷却 15 分钟）
- 手动启动 loop：`setsid /usr/bin/python3 scripts/e11_task3_sbh/opt_loop.py >> logs/opt_loop.log 2>&1 &`
- 停止：删除 `optimization/opt_loop.pid`（或 kill 该 pid）；清空队列并置空运行。
- 日志：`logs/opt_loop.log`、`optimization/WATCHDOG_LOG.md`、`optimization/state.json`、`optimization/heartbeat.json`
