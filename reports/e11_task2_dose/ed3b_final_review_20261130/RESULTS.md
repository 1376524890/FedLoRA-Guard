# E-D3b 最终审查修复（2026-11-30）——三并发/完整性问题 + 日志路径

分支 `experiment/e11-task2-v3-baseline-preserving-20261126`，基线提交 `9bccc8b`。
本批次只处理最终审查发现的三个阻塞问题及日志路径问题；`ed3b.enabled` 保持 false，
未启动正式训练（提交时点）。修复后按用户同日追加授权启动无人值守 GPU 训练。

## 修改文件

| 文件 | 修改 |
|---|---|
| `src/e11/task2_dose/ed3b.py` | ① `BranchTrainLock` 重写为 `PidFileLock`（O_CREAT\|O_EXCL 内核级排他创建 + PID 存活检查 + 崩溃残留清理带 inode 守卫 + 不可解析保守拒绝 + release 仅删本进程锁）；新增 `UploadEvalLock`（独立 `.ueval.lock.json`）；② `check_ed3b_00_prerequisites` 原八条件外新增完整性三类（state branch/series、`verify_chain(84)`、`verify_identity`），报告含 `check_categories`（8 原有 + 3 新增 = 11 逻辑类别 / 11 条记录） |
| `src/e11/task2_dose/run.py` | ③ `register_watch`/`finish_watch` 读-改-写全程进程间互斥（`.watch_registry.lock.json` 自旋锁）+ 同目录临时文件原子替换；④ `cmd_eval_uploads_ed3b` 在加载 GPU0 模型前取得 `UploadEvalLock`，finally 释放；日志路径助手 `ed3b_train_log`/`ed3b_ueval_log`（U/00 统一命名，GPU 钉死写入文件名） |
| `scripts/e11_task2_dose_ed3b_seq.sh`（新） | GPU2 U→00 串行启动器；tee 路径与 watch_registry 登记路径逐字符一致 |
| `scripts/e11_task2_dose_ed3b_launch.sh`（新） | E-D3b 总启动器（门禁复核 + tmux 双会话 + logs/e10 看门狗登记） |
| `tests/test_e11_task2_dose_ed3b.py` | 新增 test_21–25（真实多进程竞争/注册表并发/00 门完整性拒绝路径/日志路径一致性）；test_18 适配 11 项名称与类别结构 |

未修改：协议引擎（engine.py/inputs.py/stages.py 等在 P1/E-D3 训练身份内的文件）、
P1/E-D3 历史数据、冻结配对数据及 SHA256、训练参数、`configs/e11/task2_dose_ed3b.yaml`
（ed3b.enabled: false）。

## 修复 1：BranchTrainLock 并发竞争

- 旧实现 `_atomic_write_text()`（os.replace）无法保证排他创建：两进程可同时通过
  `exists()` 检查后各自写入，双双认为持有锁。
- 新实现 `os.open(O_CREAT|O_EXCL|O_WRONLY)`：同一锁文件同一时刻只允许一个进程
  创建成功，另一个得到 EEXIST → 读取持有者 → PID 存活即明确拒绝（CheckpointError
  含 pid/started/cmdline）；PID 已死 → 告警清理残留后**重新尝试排他创建**；
  不可解析 → 保守拒绝（不自动清除）；`release` 仅删除 pid==本进程的锁。
- 崩溃残留清理带 inode+size+mtime 守卫：读取后若锁文件已被并发清理者替换为
  新锁，不误删新锁，改走重试创建路径。

## 修复 2：GPU0 上传评价并发保护 + watch_registry 互斥

- `UploadEvalLock`：独立锁文件 `.ueval.lock.json`（评价输出目录下，与
  `traj_*/.train.lock.json` 物理分离）；`cmd_eval_uploads_ed3b` 在
  `rt.ensure_model()`（加载 GPU0 模型）**之前** acquire，finally 中释放
  （test_22b 静态顺序断言 + test_22 真实双进程竞争验证）。
- `watch_registry.json`：`register_watch`/`finish_watch` 读-改-写全程持
  `.watch_registry.lock.json` 互斥（自旋等待，超时 60s）；落盘改同目录临时文件 +
  `os.replace` 原子替换；保留 jobs/completed 全部历史。

## 修复 3：00 分支启动条件强化

`check_ed3b_00_prerequisites` 原八条件语义不变，新增：

9. `U:state_branch_series_match` — state 的 branch=="U" 且 series 与请求一致；
10. `U:integrity_verify_chain_84` — `runner.verify_chain(84)`（引擎实现，只调用不
    改）：r1–r84 每轮起点哈希（==上轮聚合，即轮间连续关系）、每轮全部客户端上传
    文件哈希、每轮聚合文件哈希、已提交上传 meta 与张量哈希一致；
11. `U:integrity_identity_six_way` — `rt.verify_identity(state["identity"])`
    当前训练身份与历史记录逐项一致。

任一失败 00 拒绝启动；报告 `check_categories` 区分逻辑类别与实际记录数。

## 修复 4：日志路径

- U/00 训练日志统一：`logs/e11_task2_dose/ED3B_dolly_s42_{U,00}_gpu2.log`
  （GPU 钉死，文件名不再依赖 args.gpu）；
- 上传评价日志：`logs/e11_task2_dose/ED3B_dolly_s42_ueval_gpu0.log`（旧
  `ED3B_upload_eval.log` 命名废弃）；
- run.py 登记路径 = 启动器 tee 实际路径（test_25 逐字符核对）。

## 验收结果（全部真实执行，日志见 tests/）

| # | 项 | 结果 | 日志 |
|---|---|---|---|
| 1 | E-D3b CPU 全套测试（27 项，含 5 项新增） | 27 passed | tests/pytest_ed3b_full_20261130.log |
| 2 | 旧剂量回归测试 | 11 passed | tests/pytest_dose_regression_20261130.log |
| 3 | 训练互斥锁真实多进程竞争（test_21：双进程屏障同时申请恰一成功/明确拒绝/释放后可再取/异常退出残留识别清理） | passed | 同上 |
| 4 | 上传评价互斥锁真实多进程竞争（test_22/22b：恰一成功/独立锁文件/先于模型加载） | passed | 同上 |
| 5 | watch_registry 多进程读写（test_23：并发登记不同×2 全保留、并发结束不同×2 全保留、并发登记相同恰一成功、completed 历史保留） | passed | 同上 |
| 6 | 00 历史哈希链完整性（P1 r1–30 + E-D3 r31–60 两级重定向 verify_chain(60)） | passed | tests/acceptance_678_20261130.log |
| 7 | 00 训练身份检查（identity_six_way + code_fingerprint + global_060 钉死常量） | passed | 同上 |
| 8 | 原有真实 GPU0 冒烟结果完整性（smoke r60 verify_complete + 重启核验） | passed | 同上（acceptance_678.json） |

00 门当前真实状态：U 未训练 → 11 项如实全部拒绝（`acceptance_678.json` 的
`zerozero_gate_current_state`）；无人工构造的训练结果。

## 遗留问题

- `acquire_spin` 默认 60s 超时对看门狗注册表足够（临界区毫秒级）；若未来出现
  超时需人工核查 `.watch_registry.lock.json`。
- e10 看门狗（Stop hook）读 `logs/e10/watch_registry.json`（列表格式），与根
  `watch_registry.json`（jobs/completed 格式）是两套登记：前者负责会话消失/
  Traceback 告警，后者是任务生命周期记录；启动器已同时登记两处。
- 训练启动后 `check_ed3b_00_prerequisites` 的真实放行场景（U 完整完成 r84）待
  正式训练完成后由 00 分支启动路径自然验收。
