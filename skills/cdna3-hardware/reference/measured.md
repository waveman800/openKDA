# CDNA3 (MI300X / MI325X) measured ceilings — placeholder

This file is intentionally a placeholder until an MI300-class host runs the
calibration microbenchmarks. The rules in `SKILL.md` carry datasheet-class
numbers; replace each with a measured value and its conditions:

- HBM3 read/write triad bandwidth (MI300X rated 5.3 TB/s, MI325X 6.0 TB/s).
- MFMA BF16 / FP16 / FP8 peak and real-operand rates per clock per XCD.
- LDS bandwidth and 128-bit vector load bank-conflict behavior.
- Buffer vs flat global load throughput on gather/scatter patterns.
- L2 / Infinity Cache resident bandwidth under streaming and random access.
- Board power cap behavior: `amd-smi metric` power, throttle reasons, clock
  sensitivity per kernel class (large-batch GEMM, attention, MoE).
- Effective-clock ratio under heavy kernels (the sm90-analogue of NVML × 0.88).

Recalibration plan: port `sm100-hardware/scripts` probes one by one
(`mma_cost`, stream, LDS conflict) to HIP MFMA and record in this file with the
host, driver, ROCm version and clock-locking state.
