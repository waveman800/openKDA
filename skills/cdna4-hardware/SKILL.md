---
name: cdna4-hardware
description: >-
  Measured limits and kernel pitfalls of AMD Instinct MI350/MI355 GPUs (gfx950, CDNA4) where
  datasheets or intuition mislead: HBM3E ceilings, MFMA and block-scale layouts, LDS capacity
  changes vs CDNA3, XCD synchronization, board power limits. Use when writing, tuning or
  reviewing an Instinct CDNA4 kernel. Not for: CDNA3 (cdna3-hardware), NVIDIA GPUs
  (sm90-hardware, sm100-hardware), engine design or profiling.
---

# CDNA4 (AMD Instinct MI350 / MI355, gfx950): measured limits and pitfalls

Placeholder: rules below are datasheet-class starting points pending real
measurements on a gfx950 host. MI350-series raises HBM3E bandwidth, changes
MFMA shape support (wider block-scale FP4/FP6/FP8 variants) and revises LDS
organization relative to CDNA3.

| File | When to read |
|---|---|
| `reference/measured.md` | measured ceilings, machine conditions, calibration plan |

## 1. Compilation and target setup
- Target `gfx950` explicitly: `hipcc --offload-arch=gfx950`; verify the ROCm
  release ships gfx950 codegen (ROCm 6.3+ / 7.x recommended).

## 2. CDNA3 → CDNA4 porting notes (to verify)
- MFMA shape set differs; block-scale FP8/FP4 MFMA replaces software-scaled
  sequences used on gfx942.
- LDS size and bank organization changed; re-measure conflict patterns.
- Wave64 remains the MFMA default; re-check scheduling assumptions.

## 3. Profiling
- Profile with **ROCm Compute Profiler** (`rocprof-compute`, formerly omniperf)
  on a separate probe. See the `amdgpu-profiling` skill for recipes.
