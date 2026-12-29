# Kernel skills

KDA ships hardware and profiling skills for NVIDIA workers and for AMD workers
on both Instinct (CDNA) and Radeon / Ryzen AI Max (RDNA). The
[launcher](../launcher/README.md) reads the target worker model from `--gpu`,
even when the controller has no GPU. Each cell gets one hardware skill and one
profiling skill: [`kernel-profiling`](kernel-profiling/SKILL.md) on NVIDIA,
[`amdgpu-profiling`](amdgpu-profiling/SKILL.md) on AMD.

| Worker model | Vendor | Build target | Hardware skill |
| --- | --- | --- | --- |
| `h100`, `h200`, `h20` | NVIDIA | `sm_90a` | [`sm90-hardware`](sm90-hardware/SKILL.md) |
| `b200`, `gb200` | NVIDIA | `sm_100a` | [`sm100-hardware`](sm100-hardware/SKILL.md) |
| `b300`, `gb300` | NVIDIA | `sm_103a` | [`sm100-hardware`](sm100-hardware/SKILL.md) |
| `strix-halo` | AMD | `gfx1151` | [`rdna35-hardware`](rdna35-hardware/SKILL.md) |
| `r9700` | AMD | `gfx1201` | [`rdna4-hardware`](rdna4-hardware/SKILL.md) |
| `mi300x`, `mi325x` | AMD | `gfx942` | [`cdna3-hardware`](cdna3-hardware/SKILL.md) |
| `mi350x`, `mi355x` | AMD | `gfx950` | [`cdna4-hardware`](cdna4-hardware/SKILL.md) |

The [registry](../src/kda/skills.py) sets both the architecture in
`repo/AGENTS.md` and the default skills. Choose a task and runtime built
for that GPU. The built-in NVIDIA tasks target Blackwell. The AMD targets follow
the [AIHT2027 track 1.1](https://modelscope.cn/active/AIHT2027) hardware pair:
`strix-halo` (Ryzen AI Max, Radeon 8060S, 40 CU RDNA3.5, unified LPDDR5X) is the
primary card and `r9700` (Radeon AI PRO R9700, 64 CU RDNA4, 32 GB GDDR6) is the
advanced one; the Instinct targets stay registered for CDNA work.

## The AMD target: what track 1.1 asks for

The track fixes the operator, the hardware and the score, so the skills are
written to that contract rather than to a generic "AMD support" claim.

- **Fixed operator, fixed pair.** One designated operator per stage, on Strix
  Halo first and R9700 as the advanced check. A cell's hardware skill is what
  the agent reads to pick a tile size, an LDS budget and a wave layout for that
  card; `rdna35-hardware` and `rdna4-hardware` differ on matrix shapes (both
  wave32 WMMA, but RDNA4 adds FP8 and structured sparsity), LDS (64 KiB per CU
  against 128 KiB per WGP) and on the memory wall (256 GB/s of shared LPDDR5X
  against 640 GB/s of GDDR6).
- **Generated candidate → correctness → measured on the target card → iterate.**
  That is the existing `judge` ladder unchanged: Stage 1 smoke, Stage 2 public
  workloads, Stage 3 private workloads, Stage 4 timing. A candidate is only
  accepted when its numerics match the reference and its time is measured on the
  named card, which is why the hardware skill must describe the target the cell
  actually runs on.
- **Two numbers, not one.** The operator-level speedup against the reference
  implementation is the Stage 4 geomean; the SGLang end-to-end gain is a
  separate engine-level measurement, so an engine workflow number is never
  substituted for the kernel one. Engine runs on Strix Halo use
  `docker/rocm-gfx1151.Dockerfile` upstream (the CDNA image contains components
  that do not support gfx1151) with `--attention-backend triton`.
- **Token budget.** Each team gets the same token allowance, so a cell's
  `--tokens` / `--dollars` budget is part of the experiment, not an operational
  detail; report cost alongside speed.

## Where generated kernels land

A generated AMD kernel has to be shippable in SGLang's own shape, not just fast
in `solution/`. The registration rules are upstream
[`python/sglang/kernels/README.md`](https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/README.md)
with the per-directory notes in
[`kda_kernels/README.md`](https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/kda_kernels/README.md):

- The implementation lives in `python/sglang/kernels/kda_kernels/` (with JIT
  sources under `kda_kernels/csrc/` for the shared JIT tree), and is registered
  with `KernelSpec(op="<group>.<name>", backend=KernelBackend.KDA,
  target="sglang.kernels.kda_kernels.<mod>:<fn>")`. `KernelBackend.KDA` records
  provenance, not language: CUDA, Triton and CuTe DSL all qualify, so an
  `hip`/`triton-rocm` kernel takes the same route.
- Runtime code imports the stable `sglang.kernels.ops.<group>` facade and never
  the backend package, so the facade keeps ownership of registration and
  fallback.
- The existing gfx950 KDA kernels (`kda_prefill_gfx950.py`,
  `kda_decode_gfx950.py`) are the template for a Radeon counterpart: a thin
  Python wrapper over a HIP source loaded through the shared JIT cache. A
  `*_gfx1151` / `*_gfx1201` variant is a new file plus its spec, and the
  `test_kernels_namespace.py` pairing rule still has to hold.
- Merging into SGLang is not a hard requirement of the track, so a cell treats
  an upstreamable shape as a design constraint and a PR as the follow-up, not
  as a judge stage.

## Using the skills

Start with the [hardware limits](sm100-hardware/reference/measured.md) for
Blackwell, the [Hopper measurements](sm90-hardware/reference/measured.md), or —
on the track-1.1 cards — the
[Strix Halo](rdna35-hardware/reference/measured.md) and
[R9700](rdna4-hardware/reference/measured.md) measurement files.
For compute-bound work, plan the pipeline and its cycle budget, then measure
the longest dependency chain. The [profiling recipes](kernel-profiling/reference/recipes.md)
and [Nsight Compute guide](kernel-profiling/reference/ncu.md) cover measurement
and report analysis on NVIDIA; on AMD use
[ROCm Compute Profiler](amdgpu-profiling/reference/omniperf.md) and
[rocprof-sys](amdgpu-profiling/reference/rocprof-sys.md). Follow the cell's
`AGENTS.md` for GPU access and clocks. Build and run probes in the same GPU job
and write results outside the read-only skill directory.

## Maintaining the skills

Keep each `SKILL.md` short. Put measurements, test conditions and runnable
probes beside it. Cover synchronization, memory reuse and progress guarantees
in the hardware skill. On NVIDIA, use CUDA C++ first and inline PTX for
operations CUDA cannot express; on AMD, use HIP C++ with AMDGCN intrinsics and
keep the Triton-ROCm path as the portable fallback. Every RDNA rule that starts
from a datasheet number is marked as such and is meant to be replaced by a
`reference/measured.md` entry from the real card.

## License

The skills, including [kernel profiling](kernel-profiling/LICENSE), are
licensed under the [Apache License 2.0](LICENSE), which matches the track's
requirement that all output be public under Apache-2.0.
