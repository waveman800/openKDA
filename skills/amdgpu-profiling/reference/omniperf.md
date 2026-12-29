# ROCm Compute Profiler recipes

Formerly Omniperf, renamed in ROCm 6.3.0: the package is `rocprofiler-compute`
and the binary is `rocprof-compute`. Placeholders below are the planned
sections; populate them on a real host and record the ROCm version.

## Profile

```
rocprof-compute profile -n kda_prefill -- ./my_probe
rocprof-compute profile -n kda_prefill --roof-only -- ./my_probe   # roofline pass alone
```

Each `profile` run replays the program once per counter set, and dispatches on
the profiled GPU are serialized while counters are attached: a profile tells you
what a kernel does, not how fast the pipeline runs. Take throughput from the
benchmark harness, not from a profile.

## Analyze

```
rocprof-compute analyze -p workloads/kda_prefill
rocprof-compute analyze -p workloads/kda_prefill --output-format json
```

Read in this order: compute-pipe utilization (MFMA on Instinct, WMMA on Radeon),
LDS bank conflicts, memory-workload-manager / GL2 traffic, then the roofline.
A kernel at low pipe utilization with high LDS conflicts is a layout problem,
not a math problem.

## Per-architecture caveats

- **gfx942 / gfx950 (Instinct)**: full support, full roofline. CU / SE / MFMA
  panels.
- **gfx1151 (Strix Halo)**: counters and Speed-of-Light supported; the roofline
  microbenchmark gap was closed in ROCm Compute Profiler 3.8.0; WMMA support is
  documented as limited, so treat matrix-pipe numbers as indicative. WGP / SPI /
  GL2 / GCEA panels; system memory is the shared LPDDR5X bus.
- **gfx1200 / gfx1201 (Radeon)**: experimental — add `--experimental` to every
  `profile` and `analyze` invocation. The roofline draws the VRAM, GL0 and LDS
  roofs only.
- The tool's own docs name `rocprof-compute`; a host still shipping the old
  `omniperf` binary is on ROCm < 6.3, where the gfx12 targets are not supported
  at all.

## Known failure modes

- No counters at all: the `amdgpu` driver lacks the profiling permission, or the
  process is already under another profiler. `amd-smi version` and a plain
  `rocprofv3 --version` distinguish the two.
- Empty roofline: the arch has no roofline microbenchmarks in that release (see
  the per-architecture notes) — the counters still analyze.
- An APU reports unified memory, so "VRAM bandwidth" in the report is the shared
  LPDDR5X number, contended with the CPU.
