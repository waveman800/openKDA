---
name: amdgpu-profiling
description: >-
  Profiling recipes for AMD Instinct (CDNA) GPUs on ROCm: Omniperf (rocprof v3)
  roofline and kernel-level analysis, rocprof-sys tracing, amd-smi clocks and
  power, workload isolation on a separate probe. Use when measuring or analyzing
  an Instinct kernel. Not for NVIDIA GPUs (kernel-profiling), engine profiling
  (engine-profiling).
---

# AMD Instinct profiling (Omniperf / rocprof-sys)

The AMD counterpart of [`kernel-profiling`](../kernel-profiling/SKILL.md).
Profile a separate probe: the benchmark harness runs its own device telemetry,
and `amd-smi` counters overlap with a concurrent rocprof session.

## Status (OpenKDA migration placeholder)

Recipes below are the planned structure; populate measured walk-throughs on a
real MI300-class host (see `migrations/p1-rocm-runtime.md`).

| File | When to read |
|---|---|
| `reference/omniperf.md` | Omniperf runs, report sections, common readings (to be populated) |
| `reference/rocprof-sys.md` | Host/device tracing, kernel timelines (to be populated) |

## 1. Kernel-level analysis with Omniperf
- `omniperf profile -n run_name -- rocprof ... python -m my_probe` then
  `omniperf analyze -p <workload>`; read MFMA pipe utilization, LDS bank
  conflicts and memory-workload-manager sections first.
- Export JSON (`--json`) for the same report-analysis helpers the judge uses.

## 2. Timelines with rocprof-sys
- `rocprof-sys profile -c rocprof -- python -m my_probe` for host-side
  launch gaps and HIP API timelines; `rocprof-sys analyze` for the summary.

## 3. Clocks and power
- `amd-smi metric` for live clocks/power; `amd-smi set --perf-determinism`
  locks clocks on the host (never inside a job).
- State the effective clock with every throughput floor, as on NVIDIA.
