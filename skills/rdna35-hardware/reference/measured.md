# RDNA3.5 (gfx1151, Strix Halo) measured ceilings — placeholder

Intentionally a placeholder until a Strix Halo host runs the calibration
microbenchmarks with `scripts/`. The rules in `SKILL.md` carry datasheet-class
numbers plus the published microbenchmark results noted below; replace each with
a measured value and its conditions.

Starting points already in the tree:

- Unified LPDDR5X-8000 bandwidth: 256 GB/s peak, ~226 GB/s sustained streaming
  reads on a Radeon 8060S (an independent public measurement, not ours).
- FP16 WMMA: ~56 TFLOPS; INT8 WMMA within ~1% of it, so INT8 buys bandwidth,
  not matrix throughput.
- LDS: 64 KiB per CU, 32 banks; occupancy steps at 21 KiB (3 workgroups) and
  32 KiB (2 workgroups) per CU.

To measure:

- Bus bandwidth with the CPU idle and with a CPU-side copy running, to size the
  contention term the skill warns about.
- WMMA FP16/INT8/BF16 rate per SIMD32 at the sustained clock, and the real clock
  under a 10 s matrix load (chassis dependent).
- LDS bank-conflict patterns for 128-bit vector loads.
- MALL resident bandwidth below and above the 32 MiB working set.
- Effective-clock ratio and power behaviour per kernel class; measure twice to
  separate thermal soak from the first-run clock.

Recalibration plan: port `sm100-hardware/scripts` probes (`mma_cost`, stream,
LDS conflict) to HIP wave32 WMMA and record host, driver, ROCm version,
`gfx` target from `rocminfo`, chassis and power profile with every number.
