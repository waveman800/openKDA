# CDNA4 (MI350 / MI355) measured ceilings — placeholder

Placeholder until a gfx950 host runs the calibration microbenchmarks. Replace
the datasheet-class numbers in `SKILL.md` with measured values and conditions:

- HBM3E bandwidth (MI355 rated ~8 TB/s).
- MFMA BF16 / FP8 / FP4 peak and real-operand rates.
- LDS bandwidth, capacity and conflict behavior.
- XCD count, cache hierarchy and Infinity Fabric changes vs CDNA3.
- Board power cap behavior and clock-lock sensitivity per kernel class.

Record host, driver, ROCm version and clock-locking state with every number.
