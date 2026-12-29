---
name: rdna35-hardware
description: >-
  Limits and kernel pitfalls of AMD Ryzen AI Max APUs (gfx1151, RDNA3.5: Strix Halo,
  Radeon 8060S) where datasheets or CUDA intuition mislead: 40 CU at wave32, 64 KiB LDS
  per CU, unified LPDDR5X bandwidth shared with the CPU, WMMA instead of MFMA, 32 MiB
  MALL, APU power and clock behavior. Use when writing, tuning or reviewing a kernel for
  Strix Halo or a sibling gfx1150/gfx1152/gfx1153 part, or judging whether it is at the
  hardware limit. Not for: Instinct CDNA parts (cdna3-hardware, cdna4-hardware), discrete
  RDNA4 Radeon cards (rdna4-hardware), NVIDIA GPUs (sm90-hardware, sm100-hardware).
---

# RDNA3.5 (Ryzen AI Max "Strix Halo", gfx1151): limits and pitfalls

The primary target of AIHT2027 track 1.1. Numbers below are datasheet-class starting
points plus the few public microbenchmark results noted as measured; treat them as orders
of magnitude and recalibrate the machine with `reference/measured.md`.

The part is an APU, not a discrete card: the GPU shares the package's LPDDR5X with the
CPU and has no VRAM of its own. Radeon 8060S is 40 CUs in 20 WGPs across 2 shader
engines, up to 2.9 GHz, 32 MiB MALL (Infinity Cache) and 2 MiB L2, with a 256-bit
LPDDR5X-8000 bus rated at 256 GB/s. Board power is 55–120 W depending on the OEM, and
the whole 128 GB of unified memory is addressable, with up to 96 GB assignable as
graphics memory.

| File | When to read |
|---|---|
| `reference/measured.md` | measured ceilings, machine conditions, calibration plan |

## 1. Compilation and target setup

- Target `gfx1151` explicitly: `hipcc --offload-arch=gfx1151`. Siblings report
  `gfx1150` / `gfx1152` / `gfx1153`; a binary built for the wrong one loads but traps.
  `rocminfo | grep gfx` is the authority, not the marketing name or the SKU.
- Use the gfx1151 wheel index for PyTorch (`repo.amd.com/rocm/whl/gfx1151/`); a generic
  ROCm wheel can be missing the target and then silently runs nothing.
  `HSA_OVERRIDE_GFX_VERSION` is a workaround for a mis-targeted prebuilt wheel, never a
  build setting: it makes the runtime claim a different arch than the code was built for.
- Triton's ROCm backend lowers to the wave32 model directly; check the generated
  `amdgcn` target before trusting a number from another RDNA part.

## 2. Wavefronts, registers and occupancy

- **Wave32.** 40 CUs is 20 WGPs of 2 CUs, each CU 2 SIMD32s. A workgroup of 128 threads
  is 4 waves and fills one WGP's four SIMD32s; smaller workgroups leave SIMD slots idle
  and 40 CUs need roughly 80–160 workgroups resident to saturate. This is the closest AMD
  analogue of a CUDA warp, so lane-level shuffle and ballot code ports directly.
- **VGPRs are the occupancy knob**, 256 per lane is the ceiling and spilling goes to
  scratch in memory, which the 256 GB/s bus cannot absorb. At 128 VGPRs per lane a SIMD
  holds 8 waves; at 256 it holds 4. Check spills with
  `-Rpass-analysis=kernel-resource-usage` and keep `ScratchSize` at 0.
- **LDS is 64 KiB per CU** (128 KiB per WGP) with 32 banks of 4 bytes. Staying at or
  below 21 KiB per workgroup keeps 3 workgroups per CU; above 32 KiB it drops to 2 and
  halves the latency hiding.

## 3. Memory system

- **The bus is the wall.** 256 GB/s peak on a 256-bit LPDDR5X-8000 interface, shared with
  the CPU cores and the NPU: a CPU-side copy, a dataloader or a competing process moves
  the number. Sustained streaming reads measure around 226 GB/s (~88% of peak), so any
  kernel above roughly 250 FLOP/byte is compute-bound and everything below it is not.
- **Ridge point ~249 FLOP/byte** for FP16 WMMA: with about 56 TFLOPS of measured matrix
  throughput and 226 GB/s of achievable bandwidth, a fused attention or GEMM tile below
  that intensity is bandwidth-bound no matter how good the math is.
- **Keep working sets inside 32 MiB of MALL.** It absorbs re-reads that would otherwise
  cost full bus traffic; above it, traffic is DRAM traffic. Do not expect an L2 read-only
  carveout or NVIDIA-style `__ldg`; use `buffer_load` with explicit bounds instead of flat
  loads on hot paths.
- **Unified memory changes the cost model.** Host and device share one allocation space,
  so a "device-to-host copy" can be a plain read by the CPU at the same bandwidth. Zero-copy
  wins are real, but there is no separate staging buffer to hide latency behind.

## 4. Compute

- **WMMA, not MFMA.** The matrix path is `v_wmma_*` in wave32: FP16
  `v_wmma_f32_16x16x16_f16_w32`, INT8 `v_wmma_i32_16x16x16_iu8_w32`. Everything written
  for CDNA `mfma_*_64x*` has to be re-tiled, and every `__builtin_amdgcn_mfma*` is
  unavailable here.
- **INT8 is not faster than FP16.** On this part both run at roughly 32 cycles per SIMD32
  at ~2.76 GHz, and measured peaks are within 1% of each other (~56 TFLOPS FP16 against
  ~56 TOPS INT8). Quantizing to INT8 buys memory bandwidth, not matrix throughput; the
  textbook 2× INT8 assumption is wrong here.
- **FP8 and block-scaling are absent**, so an FP8 kernel path must stay gated off rather
  than fall back to a numerically wrong emulation.

## 5. Power and clocks

- **The power budget is a package budget** (55 W default, up to 120 W in some chassis) and
  the CPU, NPU and GPU share it. A GPU-bound kernel can be throttled by what the CPU cores
  did before it, so report the measured clock with every throughput floor and take
  aggregates over at least 10 s.
- There is no `amd-smi --perf-determinism` free lunch on an APU laptop: the platform
  firmware owns the power states. Record the `amd-smi metric` clock and power samples next
  to the result instead of claiming a locked clock.
- Thermal soak is minutes, not seconds: run the probe twice and use the second result if
  the chassis throttles.

## 6. Profiling

- Profile with **ROCm Compute Profiler** (the `rocprof-compute` binary, formerly
  `omniperf`) on a separate probe. Counters and Speed-of-Light work for gfx1151 and the
  roofline gap was closed in ROCm Compute Profiler 3.8.0; WMMA support is still described
  as limited, so treat matrix-pipe utilization as indicative. Read the WGP/SPI, GL2 and
  GCEA panels, not the CDNA CU/MFMA ones. See the `amdgpu-profiling` skill.
- SGLang's end-to-end path for this part is `docker/rocm-gfx1151.Dockerfile` upstream;
  an engine-level number is only meaningful with `--attention-backend triton` on that
  image, since the CDNA image contains components that do not support gfx1151.
