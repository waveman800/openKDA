# P1 — ROCm 运行时与探针 AMD 化

状态：探针 vendor 化 done（L1 通过）；镜像 L2 与 L3/L4 hardware-gated

## 目标

`runtimes/Dockerfile.rocm` 成为可构建、可跑 HIP/Triton-ROCm kernel 的
toolchain 镜像；NVIDIA 专属探针全部 vendor 化。

## 验收标准（逐级）

- [ ] L2（无卡可验）：`docker build -f runtimes/Dockerfile.rocm` 在无 AMD
      硬件的构建机上成功；`hipcc --version` / `amd-smi version` /
      `omniperf --version` 通过；镜像内 `uv pip check` 干净。
      待定项：ROCm base image digest 固定、PyTorch-Rocm wheel index 确认
      （现文件里是占位 URL，必须换掉）。
- [ ] L3（hardware-gated）：AMD host 上 `gpu-run -- rocm-smi` 类探测通过；
      judge 在 ROCm 容器里对 AMD 任务跑通 accuracy 分桶。
- [ ] L4（hardware-gated）：`mi300x` cell 的一个 Triton-ROCm kernel 相对
      ROCm 基线拿到非退化 geomean。

## 内容清单

1. `bench_common.choose_device`：`nvidia-smi` 查询 → vendor 化（amd-smi
   `--json` 或 `rocm-smi --showmeminfo`）。**done**
2. `backends/local.py`（设备型号探针）、`backends/kcoral_worker.py`、
   `backends/slurm_worker.py`（nvidia-smi 硬件 provenance）→ vendor 化。
   **done**（统一走 `src/kda/gpu_probe.py`）
3. `src/kda/resources/agent_workspace/scripts/bench_record.py` 的 NVML 采集 →
   vendor 化或抽象。**done**（AMD 侧 NVIDIA 专属字段记为 `not_supported`，
   审计 schema 不变）
4. AGENTS.md 模板 vendor 分叉（nvidia / amd 两版，或占位符渲染）。
   **部分**：时钟措辞已 vendor 中立、加了 omniperf 一行，未做整版分叉。
5. `cdna3-hardware/scripts/` 微基准探针移植（mma_cost / stream / LDS
   conflict 的 HIP MFMA 版）。**hardware-gated**
6. `amdgpu-profiling` 的 `reference/omniperf.md`、`reference/rocprof-sys.md`
   从占位变成实测走查（hardware-gated）。
7. `pyproject.toml`：把厂商依赖（`nvidia-ml-py`、可选 `pyamdsmi`）拆成
   extras，GPU 环境按 vendor 装配。**done**（`nvidia` / `amd` extras，
   `uv.lock` 同步）

## 验证记录

- L1：`tests/kda` 全量在 H20 容器内以非 root 调用者运行 →
  **822 passed / 167 skipped / 0 failed**。新增的
  `test_skills_amd.py`、`test_gpu_vendor.py` 覆盖 AMD target、skills 选择、
  cli_vendor 分派、amd-smi 解析与 NVIDIA 回退路径。
- 门控文档化：fence 要求 Landlock ABI ≥ 2（内核 ≥ 5.19）写入
  `docs/running-experiments.md`；测试在 ABI < 2 时 skip。
- L2/L3/L4：需 AMD host 与已构建的 `kda:rocm` 镜像，保持 hardware-gated。

