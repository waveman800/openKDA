# P4 — RSI 循环常态化

状态：open

## 目标

把 migrations 闭环接进 `workflows/`（`ralph_loop_offline` / `goal_offline`），
使改造本身的迭代由 agent 循环驱动，产出可审计的 ledger。

## 内容清单

1. 新增 `workflows/openkda_rsi/`：hmz.toml 定义 flow，一个 entry = 一次
   RSI 迭代（读 migrations 任务 → 生成修改 → 跑验证阶梯 → 写 ledger 行 →
   决定继续或停止）。
2. 停止条件：验证阶梯全绿且任务状态 done；或连续 N 次迭代无层级进展
   （防死循环）。
3. `migrations/ledger.csv` 的 schema：
   `timestamp,task_id,level_reached,pass,failure_reason,next_action`。
4. 与 judge 复用：RSI 迭代的「验证阶梯」调用 judge 的 report/ledger 记录
   格式（`src/kda/judge/report.py` / `ledger.py`），不另造一套。
5. 硬件可用后，同一 flow 在 MI300X host 上直接复用（L3/L4 阶梯解锁）。
