# RDNA4 (gfx1201, R9700) measured ceilings — placeholder

Intentionally a placeholder until an R9700 host runs the calibration
microbenchmarks. The rules in `SKILL.md` carry datasheet-class numbers; replace
each with a measured value and its conditions.

To measure:

- GDDR6 bandwidth: 640 GB/s rated, with ECC on and off (ECC is Linux-only and
  costs both capacity and bandwidth).
- WMMA FP16 / BF16 / FP8 / INT8 rate per SIMD32 at the sustained clock, and
  whether FP8 really is 2× FP16 on this part.
- 128 KiB LDS per WGP: bank-conflict patterns and the 64 KiB workgroup cap.
- Infinity Cache (64 MiB) resident bandwidth below and above the working set.
- 300 W TBP behavior: clocks under a 10 s matrix load, throttle reasons from
  `amd-smi metric`, and sensitivity to clock locking.
- PCIe 5.0 x16 host-device bandwidth, since the card has no unified memory.

Record host, driver, ROCm version, `gfx` target from `rocminfo`, ECC state and
clock-locking state with every number.
