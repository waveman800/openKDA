# P0 — 硬件抽象层与语言/监控双后端化

状态：done（L0/L1 可验证部分完成；L3/L4 不适用）

## 目标

在不动 NVIDIA 路径的前提下，为 AMD Instinct 增加平行的硬件、语言、技能与
监控抽象，使 launcher 可以 `--gpu mi300x` 等启动一个 ROCm cell。

## 验收标准

- [x] `src/kda/skills.py`：`GpuTarget` 带 `vendor` 字段；GPU_TARGETS 增加
      `mi300x`/`mi325x`（gfx942, cdna3-hardware）与 `mi350x`/`mi355x`
      （gfx950, cdna4-hardware）；`default_skills("mi300x")` 返回
      `("cdna3-hardware", "amdgpu-profiling")`；`vendor()` helper。
- [x] `skills/cdna3-hardware/`、`skills/cdna4-hardware/`、
      `skills/amdgpu-profiling/` 三个技能目录（SKILL.md + reference 占位 +
      LICENSE）。
- [x] `src/kda/tasks/languages.py`：新增 `hip` 与 `triton-rocm` profile；
      `VALID_LANGUAGES` 扩展；`tirx` 明确保持 NVIDIA-only。
- [x] `src/kda/gpu_clocks.py`：`_vendor()` 按 `amd-smi`/`nvidia-smi` 分发
      lock / applied / reset 三条路径。
- [x] `src/kda/gpu_locks.py`：`foreign_pids` 先 NVML 后 amd-smi，都缺时
      fail-open（行为与原 NVML-only 一致）。
- [x] `src/kda/harness/bench_common.py`：`_device_environment` 按
      `torch.version.hip` 分发 NVML / amd-smi 捕获，审计 schema 跨厂商一致。
- [x] `launcher/stage_cells.py`：AGENTS.md 的 GPU 描述按 vendor 渲染。
- [ ] 单测覆盖（test_skills_amd.py、test_gpu_clocks vendor mock）→ L1。
- [ ] `pytest tests/kda` 全绿回归 → L1。

## 已知边界

- AGENTS.md 模板（`src/kda/resources/agent_workspace/AGENTS.md`）仍是 NVIDIA
  视角 + 一行 Omniperf 提示；模板按 vendor 分叉放到 P1。
- `bench_common.choose_device` 的 `nvidia-smi` 查询与 `local.py` /
  `kcoral_worker.py` / `slurm_worker.py` 的硬件探针尚未 AMD 化（记入 P1）。
- cdna3/cdna4 技能的数字是 datasheet 级占位，必须在真机上重标定
  （`reference/measured.md` 写了重标定计划）。
