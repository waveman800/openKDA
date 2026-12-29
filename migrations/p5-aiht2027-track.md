# P5 — 对齐 AIHT2027 课题1.1 的目标硬件与交付口径

状态：open（L0/L1 已完成；L3/L4 hardware-gated）

课题来源：<https://modelscope.cn/active/AIHT2027> 课题 1.1「面向 AMD 的开源多后端
Kernel Design Agent（OpenKDA）」，出题方 SGLang 社区。

## 课题的硬约束（决定本仓库的口径）

- 指定硬件：**Strix Halo 为主，R9700 为进阶**。不是 Instinct，这是 P0 阶段
  按 MI300 系列登记 targets 与技能时没有覆盖的部分。
- 固定算子 + 「生成候选 → 正确性测试 → 目标卡测速 → 迭代」的 agent 流程；
  阶段验收是一个算子跑通全流程。
- 交付：独立仓库（agent 流程、算子定义、测试、生成的算子）；验收含算子级
  加速比、Strix Halo 上 SGLang 端到端收益、token 用量不超额度。
- 合入路径：SGLang `python/sglang/kernels/kda_kernels/`（按
  `python/sglang/kernels/README.md` 的注册规范），合并不是硬条件。
- 全部公开，Apache-2.0。

## 验收标准

- [x] `skills/README.md` 按课题重写：GPU 表补 `strix-halo`/`r9700`，正文说明
      课题口径（双指标、token 预算、kda_kernels 注册、Apache-2.0）。
- [x] `src/kda/skills.py`：`strix-halo`（gfx1151, rdna35-hardware）与 `r9700`
      （gfx1201, rdna4-hardware）两个 target；`SKILLS` 增加两项；
      `amdgpu-profiling` 的描述去掉「仅 Instinct」的限定。
- [x] `skills/rdna35-hardware/`、`skills/rdna4-hardware/`：SKILL.md +
      `reference/measured.md`（datasheet 级起点 + 重标定清单）。
- [x] `skills/amdgpu-profiling/`：从「Instinct（CDNA）」扩到 RDNA，写清
      rocprof-compute 改名、gfx1201 需 `--experimental`、gfx1151 的 WMMA
      支持有限，并给出按架构的差异表。
- [x] `launcher/stage_cells.py`：AGENTS.md 的 GPU 行对 AMD 渲染为
      "gfx target gfx1151" 而不是 "compute capability gfx1151"；
      `strix-halo`/`r9700` 用人读的板卡名。
- [x] `src/kda/resources/agent_workspace/AGENTS.md`：profiler 提示改为
      ROCm Compute Profiler，并覆盖 Radeon。
- [x] `runtimes/Dockerfile.rocm`：`ROCM_ARCH` 默认值改为 gfx1151，注释覆盖
      gfx1151/gfx1201 与 CDNA；profiler 探测兼容新旧二进制名。
- [x] 测试：`test_skills.py` 技能集合、`test_skills_amd.py` 两个 RDNA 目标、
      `test_launcher.py` 的参数化覆盖 `strix-halo`/`r9700`/`h20`。
- [x] judge 计时与环境证明按 vendor 分派：`src/kda/harness/timer_protocol.py`
      集中协议常量；`bench_common.time_fn` 在 ROCm 走 HIP event 对（每次调用前
      冲刷 L2），`capture_environment` 记 `gfx target`、`hipcc`、`timer` 字段；
      `candidate_worker` 的 trusted timer 增加同一分支；`pipeline` 把
      `cuda_graph` 在 ROCm 上回落为 `eager` 并如实记录。
- [x] `launcher/stage_cells.py::host_gpus` 改用 `kda.gpu_probe.list_gpu_indices`，
      AMD host 上不再依赖 `nvidia-smi` 就能枚举卡。
- [x] 修掉 P0/P1 引入的 worker 回归：`slurm_worker` 与 `kcoral_worker` 是作为
      裸源码注入容器的（`python -I -c` / `upload(kind="module")`），
      `from .. import gpu_probe` 在容器里必抛 `attempted relative import`。
      两条探测路径改为 worker 内联，并各加一个 AST 守卫测试。
- [ ] L4（hardware-gated）：Strix Halo 上算子级加速比与 SGLang 端到端收益。

## 已知边界

- 两个 RDNA 技能的数字是 datasheet 级（外加公开微基准），`reference/measured.md`
  写明必须在真机上重标定后才能当门槛用。
- `runtimes/Dockerfile.rocm` 对 gfx1151/gfx1201 仍需真正的 Radeon 基础镜像与
  wheel index；骨架按 SGLang `docker/rocm-gfx1151.Dockerfile` 的口径走。
- `tasks/openkda/` 的 AMD 任务包仍是 P2/P3 的内容，本任务只做「目标卡 +
  技能 + 交付口径」这一层。
- ROCm 上计时是 HIP event 对而非 CUPTI：事件测的是 device 时间，不含 dispatch
  间隙，但也没有 CUPTI 那样对每个 kernel 的硬件计数器归因。两侧用同一个计时器，
  跨 vendor 的绝对数值不可比。
