---
name: amdgpu-profiling
description: >-
  Profiling recipes for AMD GPUs on ROCm — Instinct (CDNA) and Radeon/Ryzen (RDNA3.5,
  RDNA4): ROCm Compute Profiler (rocprof-compute, formerly Omniperf) roofline and
  kernel-level analysis, rocprof-sys tracing, amd-smi clocks and power, workload
  isolation on a separate probe. Use when measuring or analyzing an AMD kernel. Not for
  NVIDIA GPUs (kernel-profiling), engine profiling (engine-profiling).
---

# AMD GPU profiling (ROCm Compute Profiler / rocprof-sys)

The AMD counterpart of [`kernel-profiling`](../kernel-profiling/SKILL.md).
Profile a separate probe: the benchmark harness runs its own device telemetry,
and `amd-smi` counters overlap with a concurrent rocprof session.

## Status (OpenKDA migration placeholder)

Recipes below are the planned structure; populate measured walk-throughs on a
real AMD host (see `migrations/p1-rocm-runtime.md`). Instinct and Radeon differ
in what the tool supports, not in the workflow.

| File | When to read |
|---|---|
| `reference/omniperf.md` | profile/analyze runs, report sections, per-architecture caveats |
| `reference/rocprof-sys.md` | host/device tracing, kernel timelines (to be populated) |

## 1. Kernel-level analysis with ROCm Compute Profiler
- The binary is `rocprof-compute` (formerly `omniperf`, renamed in ROCm 6.3); the
  package is `rocprofiler-compute`. Use whichever name the host's ROCm ships.
- `rocprof-compute profile -n run_name -- <prog>` then
  `rocprof-compute analyze -p workloads/<run_name>`; read the compute-pipe
  utilization, LDS bank conflicts and memory-workload-manager sections first.
  On Instinct the pipe is MFMA; on Radeon (gfx1151, gfx1200/gfx1201) it is WMMA,
  and the panels are named for WGP / GL0 / GL1 / GL2 instead of CU / L1 / L2.
- `rocprof-compute` replays the program once per counter set and serializes
  dispatches on the profiled GPU, so a profile is not a throughput measurement.
- Export JSON (`--json`) for the same report-analysis helpers the judge uses.

## 2. Timelines with rocprof-sys
- `rocprof-sys profile -c rocprof -- python -m my_probe` for host-side
  launch gaps and HIP API timelines; `rocprof-sys analyze` for the summary.
- rocprof-sys is Linux-only; on Windows the equivalent is not available, so a
  Windows Radeon host gets `rocprof-compute` analysis only, when at all.

## 3. Clocks and power
- `amd-smi metric` for live clocks/power; `amd-smi set --perf-determinism`
  locks clocks on the host (never inside a job).
- A discrete card is locked at the host level; an APU (Strix Halo) has its power
  states owned by platform firmware, so record the observed clock instead of
  claiming a lock. State the effective clock with every throughput floor.

## 4. What differs per architecture

| | Instinct (gfx942/gfx950) | Ryzen AI Max (gfx1151) | Radeon (gfx1201) |
|---|---|---|---|
| Matrix pipe | MFMA, wave64 | WMMA, wave32 | WMMA, wave32 |
| Support status | full | full; roofline since 3.8.0; WMMA limited | experimental: `--experimental` on every command |
| Panels | CU / SE / MFMA | WGP / SPI / GL2 / GCEA | WGP / GL0 / GL2 |
| Roofline | full | full | VRAM, GL0 and LDS roofs only |
