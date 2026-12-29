---
name: cdna3-hardware
description: >-
  Measured limits and kernel pitfalls of AMD Instinct MI300-series GPUs (gfx942, CDNA3: MI300X /
  MI300A / MI325X) where datasheets or intuition mislead: real HBM3 and Infinity Fabric ceilings,
  MFMA wave64 scheduling, LDS capacity and bank conflicts, buffer/flat memory behavior, XCD
  locality and multi-die effects, board power limits. Use when writing, tuning or reviewing an
  Instinct CDNA3 kernel or judging whether it is at the hardware limit. Not for: engine design
  (engine-design), engine profiling (engine-profiling), NVIDIA GPUs (sm90-hardware,
  sm100-hardware).
---

# CDNA3 (AMD Instinct MI300X / MI325X, gfx942): measured limits and pitfalls

Numbers below are datasheet-class starting points; treat them as orders of
magnitude and recalibrate a machine with `reference/microbench.md` (to be
populated from real measurements). MI300X has eight XCDs (shader engines) on
four core dies with 40 WGP/cus each (512 lanes per WGP pair, wave64), 256
kernels' worth of LDS per CU (64 KiB), Infinity Fabric L2 (16 MiB per die pair,
256 MiB MALL/Infinity Cache), and HBM3 at 5.3 TB/s peak. MI325X raises HBM3E to
6.0 TB/s and doubles the cache.

| File | When to read |
|---|---|
| `reference/measured.md` | measured ceilings, machine conditions, calibration plan |
| `cases.md` | per-rule case notes (to be populated) |

## 1. Compilation and target setup
- **Target `gfx942` explicitly**: use `hipcc --offload-arch=gfx942` (or
  `gcnArchName`) and set `HSA_OVERRIDE_GFX_VERSION` only when a prebuilt wheel
  mis-targets. Do not rely on host CPU arch.
- **Wave64 vs wave32**: `mfma` instructions are wave64 on CDNA3 (`mfma_*_64x*`),
  and full occupancy math assumes 64-thread waves. `__amdgcn_wave32` paths exist
  but most MFMA shapes do not apply.
- **Assembly/ISA checks**: dump code with `--save-temps` and inspect
  `*.s`/`.co` disassembly (`llvm-mc` / `rocm-obj`), the analogue of the NVIDIA
  SASS check.

## 2. Memory system
- **LDS**: 64 KiB per CU, dual-32-bit-bank issues; 128-bit LDS vector loads need
  proper alignment. Map Triton/TileLang `shared` assumptions from CUDA carefully.
- **Global memory**: use `buffer_*` instructions with explicit bounds instead of
  generic flat loads on hot paths; the flat path costs an extra bounds check.
- **L2 / Infinity Cache**: 256 MiB MALL cache absorbs scattered reads; treat L2
  hit streams differently from NVIDIA (no read-only carveout equivalent).

## 3. Compute and scheduling
- **MFMA throughput is XCD-local**: occupancy and cache locality improve when a
  wavegroup stays on one XCD; use ` cooperative ` scheduling and avoid splitting
  one tile's waves across XCDs.
- **Power**: MI300X runs compute-bound GEMM at its board cap (750 W); check
  `amd-smi metric` throttling and use ≥ 10 s aggregates like the sm90 rule.
- **Clocks**: lock with `amd-smi set --level 2 --perf-determinism <MHz>` (host
  side; locked inside a job is refused); report the effective clock with every
  floor.

## 4. FP8 and precision
- **FP8 MFMA shapes** (`mfma_f32_16x16x32_f8`, block-scale variants) differ from
  sm90's wgmma e4m3 path; check both operands' scaling rules before porting a
  DeepSeek-style block-scale kernel.

## 5. Profiling
- Profile with **ROCm Compute Profiler** (`rocprof-compute`, formerly omniperf)
  on a separate probe; the benchmark harness does not use CUPTI on AMD. See the
  `amdgpu-profiling` skill.
