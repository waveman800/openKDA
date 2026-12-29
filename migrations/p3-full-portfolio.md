# P3 — 全任务组合与 engine 技能 ROCm 化

状态：open（hardware-gated）

## 目标

8 个内置任务的 AMD 版本全部进入 `tasks/openkda/`，engine 技能
（engine-profiling / engine-checklist）覆盖 SGLang-ROCm。

## 内容清单

- 每任务一张移植卡：算子、基线（ROCm 生态对应物）、精度阈值、workload
  兼容性（`mixed_mla_decode_h64_d512_k8128_k4512` 这类 hidden 形状任务的
  holdout 复用策略）。
- 五条后端语言在 AMD 上的取舍定稿：
  - `hip`（对应 cuda）：hipcc 路径；
  - `triton-rocm`（对应 triton）：ROCm 后端；
  - CuTe-DSL（对应 cute）：CUTLASS AMD 后端可用性评估后决定收/弃；
  - TileLang：评估其 ROCm 支持成熟度后决定收/弃；
  - `tirx`：NVIDIA-only 保留（Blackwell 专用 ISA 层），AMD 无对应后端，
    文档明示。
- `engine/skills/engine-profiling`：nsys → rocprof-sys；`engine-checklist`
  的 `sglang.md` 增补 MI300X 用例。
- 每任务过 L2（校验）→ L3/L4（hardware-gated）。
