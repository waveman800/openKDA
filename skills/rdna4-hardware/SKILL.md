---
name: rdna4-hardware
description: >-
  Limits and kernel pitfalls of AMD Radeon AI PRO R9700 (gfx1201, RDNA4: Navi 48) where
  datasheets or CUDA intuition mislead: 64 CU at wave32, 128 KiB LDS per WGP, 32 GB GDDR6
  at 640 GB/s with 64 MiB Infinity Cache, WMMA and FP8 matrix shapes, 300 W TBP behavior.
  Use when writing, tuning or reviewing a kernel for the R9700 or a sibling gfx1200/gfx1201
  Radeon card, or judging whether it is at the hardware limit. Not for: Ryzen AI Max APUs
  (rdna35-hardware), Instinct CDNA parts (cdna3-hardware, cdna4-hardware), NVIDIA GPUs
  (sm90-hardware, sm100-hardware).
---

# RDNA4 (Radeon AI PRO R9700, gfx1201): limits and pitfalls

The advanced hardware for AIHT2027 track 1.1: same agent flow as Strix Halo, a discrete
card with 32 GB of its own memory. Numbers below are datasheet-class starting points;
recalibrate with `reference/measured.md`.

Navi 48 in the R9700: 64 CUs in 32 WGPs, 4096 stream processors, 2350 MHz game / up to
2920 MHz boost, 128 second-generation AI accelerators, 32 GB GDDR6 on a 256-bit bus at
640 GB/s, 64 MiB Infinity Cache, 8 MiB L2, 32 KiB L0 per CU, PCIe 5.0 x16, 300 W TBP,
53.9 billion transistors. Rated FP32 vector 47.8 TFLOPS, FP16 matrix 191 TFLOPS, FP8
matrix 383 TFLOPS, INT8 matrix 383 TOPS, each doubling again with structured sparsity.

| File | When to read |
|---|---|
| `reference/measured.md` | measured ceilings, machine conditions, calibration plan |

## 1. Compilation and target setup

- Target `gfx1201` explicitly: `hipcc --offload-arch=gfx1201`. `gfx1200` is Navi 44
  (RX 9060 class) and is a different target; a binary built for one loads on neither.
- Use a PyTorch wheel that carries gfx1201 (the ROCm Radeon wheel index, or
  `torch[device-gfx1201]` from the multi-arch index). R9700 support is in ROCm 7.x; older
  releases and the generic `rocm/pytorch` images without the gfx12 targets run nothing.
- ECC on the 32 GB of GDDR6 is Linux-only and costs capacity and bandwidth when enabled;
  state whether it was on with every measured number.

## 2. Wavefronts, registers and occupancy

- **Wave32 throughout.** A workgroup of 256 threads is 8 waves over two CUs; with 64 CUs,
  roughly 128–256 resident workgroups are needed to saturate the machine, so a grid sized
  for a 40 CU APU leaves most of the card idle.
- **VGPRs**: up to 256 per lane, and the register file is large enough (192 KiB per SIMD)
  that 128-VGPR kernels still reach useful occupancy. Spills go to scratch over a 640 GB/s
  bus, which is far more forgiving than an APU, but still check `ScratchSize`.
- **LDS is 128 KiB per WGP** (64 banks), but a single workgroup may not allocate more than
  64 KiB. In CU mode a wave's allocation cannot cross into the other CU's half.

## 3. Memory system

- **640 GB/s of GDDR6** is roughly 2.5× Strix Halo's bus, so kernels that are bandwidth
  bound on the APU can become compute bound here; re-derive the roofline point per part
  instead of reusing an APU tile size.
- **64 MiB Infinity Cache** absorbs re-reads of working sets that no longer fit in the
  APU's 32 MiB MALL; a KV cache or expert weight block that spilled to DRAM on Strix Halo
  may be cache-resident here.
- **32 GB is a real ceiling** with no unified-memory trick: a model or state tensor that
  fits in Strix Halo's 96 GB graphics allocation will not fit here, so a kernel that
  assumes one large buffer needs a split path.
- Host-device transfers cross PCIe 5.0 x16 instead of shared memory: anything that got a
  free ride from unified memory on the APU needs an explicit prefetch here.

## 4. Compute

- **WMMA in wave32**, plus FP8 (`v_wmma_f32_16x16x16_fp8_fp8_w32`) and BF16 shapes that
  RDNA3.5 lacks. FP8 and structured sparsity are supported on the matrix units; a kernel
  written for the APU's FP16-only path leaves 2× on the table.
- Rated 191 TFLOPS FP16 matrix against 383 TFLOPS FP8 matrix: unlike RDNA3.5, INT8/FP8
  really is twice FP16 here. Confirm on the machine before switching a kernel's dtype.
- `mfma_*` (CDNA) does not exist; re-tile any CDNA kernel before it can run.

## 5. Power and clocks

- **300 W TBP** with a 12V-2x6 connector and a 750 W PSU recommendation; the card is a
  workstation part, not a validated datacenter part, so long runs in a dense chassis can
  clock down. Read `amd-smi metric` power and throttle reasons, aggregate over at least
  10 s, and report the effective clock with every floor.
- Clock locking is a host-side action (`amd-smi set --perf-determinism`), never inside a
  job; a locked clock changes how the numbers compare, so record the state.

## 6. Profiling

- **ROCm Compute Profiler** (`rocprof-compute`) supports gfx1201 as *experimental*: pass
  `--experimental` to every `profile` and `analyze` command, and expect the roofline to
  draw only the VRAM, GL0 and LDS roofs. WMMA replaces MFMA in the panels. See the
  `amdgpu-profiling` skill.
- Multi-GPU is supported and scales memory and compute, but there is no NVLink-class
  interconnect: a multi-card kernel is a PCIe problem before it is a math problem.
