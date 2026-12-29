# OpenKDA migrations — RSI 自我迭代任务规范

OpenKDA 把 KDA（NVIDIA Blackwell）改造成 AMD 多后端的 Kernel Design Agent：
Instinct（CDNA）与 Radeon / Ryzen AI Max（RDNA）。改造本身走本仓库自己的 RSI
（recursive self-improvement）闭环：每个迁移任务定义可验收的产物 → 迭代生成 →
独立验证（编译 / pytest / 任务精度 / 基线速度）→ 反馈修正 → ledger 记录。
验证口径复用 `src/kda/judge` 的 ledger 与 report 格式；硬件实测环节在
AIHT2027 课题1.1 指定的 Strix Halo（主）/ R9700（进阶）上执行。

## 闭环

1. **生成**：按任务文件修改代码 / 文档 / Dockerfile。
2. **验证阶梯**（逐级，失败即回环）：
   - L0 语法与静态检查（`python -m compileall`、ast）；
   - L1 单测（`pytest tests/kda`，mock 掉厂商探测）；
   - L2 编译验证（HIP/hipcc 目标码在无卡环境可编译检查）；
   - L3 任务精度（AMD 任务的 accuracy 分桶全过）；
   - L4 基线速度（geomean speedup 达到任务文件声明的门槛）。
3. **记录**：每次迭代写一条 ledger 行（时间、任务 id、阶梯到达层级、失败
   原因、修正方向），落在 `migrations/ledger.csv`。

## 任务分解与状态

| 任务 | 层 | 内容 | 状态 |
| --- | --- | --- | --- |
| [p0-hardware-abstraction.md](p0-hardware-abstraction.md) | P0 | GPU targets / skills / languages / 监控抽象 | done |
| [p1-rocm-runtime.md](p1-rocm-runtime.md) | P1 | ROCm 运行时、rocprof-compute 技能实测化 | open |
| [p2-first-task.md](p2-first-task.md) | P2 | 首个 AMD 任务端到端（moe FP8 / gdn_prefill） | open |
| [p3-full-portfolio.md](p3-full-portfolio.md) | P3 | 全任务移植 + engine 技能 ROCm 化 | open |
| [p4-rsi-loop.md](p4-rsi-loop.md) | P4 | RSI 循环常态化（workflows 对接） | open |
| [p5-aiht2027-track.md](p5-aiht2027-track.md) | P5 | 课题1.1 的目标硬件（Strix Halo / R9700）与交付口径 | open |

## 硬件依赖声明

无 AMD 硬件时，只能完成到 L2（编译验证）。L3/L4 标注为「hardware-gated」，
不得宣称完成；任务状态只能是 `open (hardware-gated)`。
