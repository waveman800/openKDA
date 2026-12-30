<h1 align="center">Kernel Design Agents (KDA)</h1>

<p align="center">
  <a href="https://nvlabs.github.io/kda/"><img height="24" alt="Website" src="https://img.shields.io/badge/Website-26734D?style=flat&amp;logo=nvidia&amp;logoColor=white"></a>
  <a href="https://arxiv.org/abs/2612.38337"><img height="24" alt="KDA technical report on arXiv" src="https://img.shields.io/badge/Tech_Report-B31B1B?style=flat&amp;logo=arxiv&amp;logoColor=white"></a>
  <a href="docs/README.md"><img height="24" alt="Docs" src="https://img.shields.io/badge/Docs-1966B5?style=flat&amp;logo=readthedocs&amp;logoColor=white"></a>
  <a href="examples/custom_task_example/README.md"><img height="24" alt="Demo" src="https://img.shields.io/badge/Demo-6544B5?style=flat&amp;logo=asciinema&amp;logoColor=white"></a>
  <a href="https://nvlabs.github.io/kda/blog/"><img height="24" alt="Blog" src="https://img.shields.io/badge/Blog-B55012?style=flat&amp;logo=rss&amp;logoColor=white"></a>
  <a href="https://github.com/NVlabs/kda/tree/wishlist#submit"><img height="24" alt="Request a Kernel" src="https://img.shields.io/badge/Request_a_Kernel-24292F?style=flat&amp;logo=github&amp;logoColor=white"></a>
</p>

**KDA uses coding agents to optimize CUDA kernels for real workloads.**
Each task defines the operator, workloads, baseline and accuracy targets.
Agents optimize kernels in parallel on shared GPUs. An isolated judge
checks each submission and measures its speedup over the baseline.

![KDA profiles a serving engine, optimizes kernels in parallel with agent and judge feedback, then verifies the kernels in the engine.](docs/figures/method-overview.svg)

We recommend keeping [custom tasks](docs/creating-tasks.md) in a separate
folder or repository. Pass the task path or use `--tasks-dir` to select
tasks by name.

For LLM serving, [engine to kernel](engine/workflows/engine_to_kernel/README.md)
turns a deployment's bottlenecks into kernel tasks, and
[kernel to engine](engine/workflows/kernel_to_engine/README.md) tests the
optimized kernels on real requests.

**[Get started](docs/getting-started.md)** · Preview a Triton task on your CPU,
then launch the agent and benchmark its kernels on a GPU.

## News

- 📄 **December 2026** · [KDA: Kernel Design Agents](https://arxiv.org/abs/2612.38337) is available on arXiv. [BibTeX](https://arxiv.org/bibtex/2612.38337)
- 🏆 **December 2026** · [Our entry](https://github.com/DongyunZou/muse-spark-h200-serving#contest-results)
  won the **serving track** of the [Muse Spark Open Kernel Challenge](https://openkernelchallenge.dev/#leaderboard)
  with KDA kernels, reaching **4.42× the throughput of stock SGLang** on eight H200 GPUs.
- ⚡ **September 2026** · Our TIRx kernel for the
  [Kimi Delta Attention forward pass](https://nvlabs.github.io/kda/blog/2026-09-27-kda-for-kda/)
  reached a **2.96× geometric mean speedup over FlashKDA** on B300.
- 🏅 **May 2026** · [HAN Lab Kernel Mafia](https://github.com/mit-han-lab/mlsys2026-flashinfer-contest#competition-results)
  used KDA to place **first in MoE, second in DSA and third in GDN** across
  the Full-Agent tracks of the [MLSys FlashInfer Kernel Contest](https://mlsys26.flashinfer.ai/).

## Running KDA

- **Agents** · Choose an [optimization workflow](workflows/README.md) and [hardware and profiling skills](skills/README.md).
- **Serving engines** · [Engine workflows](engine/workflows/README.md) and [engine skills](engine/README.md) cover engine design, profiling, task contracts and pre-release checks.
- **Languages** · All [eight built-in tasks](tasks/) support CUDA C++, CuTe DSL, Triton, TileLang and [TIRx](docs/blackwell-tirx.md), and on AMD HIP C++ and Triton (ROCm).
- **Docker** · [`kda`](runtimes/Dockerfile) includes CUDA C++, CuTe DSL and Triton.
  [TileLang](runtimes/Dockerfile.tilelang) and [TIRx](runtimes/Dockerfile.tirx) have optional images.
  For SGLang kernels, use [`kda:sglang`](runtimes/Dockerfile.sglang). On AMD,
  [`kda:rocm`](runtimes/Dockerfile.rocm) covers HIP C++ and Triton (ROCm); its
  `ROCM_ARCH` defaults to `gfx1151`.
- **GPUs** · The built-in tasks target NVIDIA B200, GB200, B300 and GB300.
  [Hopper skills](skills/README.md) cover H100, H200 and H20; `gdn_prefill` and
  `kda_forward` also score on Hopper, against a Hopper-capable baseline.
  For [AIHT2027 track 1.1](https://modelscope.cn/active/AIHT2027) the AMD targets
  are `--gpu strix-halo` (gfx1151, primary) and `--gpu r9700` (gfx1201, advanced),
  with Instinct `mi300x` / `mi350x` still registered. The
  [contest brief](docs/aiht2027-track-1.1.md) maps every track requirement to a
  file in this repository.
- **[Execution backends](docs/backends.md)** · Docker, dedicated single-GPU containers,
  KCoral, Slurm and [native execution](docs/docker-free.md).

## AIHT2027 track 1.1

This repository is the entry for **track 1.1, Open Multi-Backend Kernel Design Agent
for AMD (OpenKDA)** in direction one (Infra and heterogeneous compute) of the
[ModelScope AI Open Contest 2027](https://modelscope.cn/active/AIHT2027), set by the
SGLang community and mentored by Kevin Mi and Yichi Zhang (RadixArk, SGLang
maintainers). The full brief, in Chinese, is
[docs/aiht2027-track-1.1.md](docs/aiht2027-track-1.1.md); the task cards and
verification rows live in [migrations/](migrations/README.md).

The task: KDA generates, tunes and verifies GPU kernels, but the public project
targets CUDA only. Moving that loop to AMD means rewiring the agent to a different
compiler and profiler, keeping operator definitions, real workloads and correctness
tests reusable across platforms, and landing on SGLang inference for Radeon cards
and Ryzen AI PCs.

| Stage | Date (Beijing) | What happens |
| --- | --- | --- |
| Registration | by 2027-01-10 18:00 | Pick the track and submit the team |
| Build | until early March 2027 | Work with the mentors; submit code, demo, reproduction notes and results |
| Track review | mid March 2027 | One Best Team per track advances |
| Final | late March 2027 | The Best Teams present for the grand prize |

Review is two-stage: Best Team within a track, then the grand prize across tracks.
Teams are 1–3 people. Every entry must be open source on both ModelScope and GitHub
with installation notes, tests and reproduction scripts; an irreproducible core
experiment, leaked data or a rigged evaluation disqualifies the entry.

Track 1.1 fixes the operator and the hardware: **Strix Halo first, R9700 as the
advanced check**. A team builds the loop "generate a candidate → check correctness →
time it on the target card → iterate", runs one designated operator end to end as the
first milestone, and gets an equal token budget so that cost is part of the
experiment rather than an operational detail. Acceptance has four items: the
generated kernel matches the reference numerically, reports an operator-level
speedup, shows an SGLang end-to-end gain on Strix Halo, and stays within the token
budget. Merging into SGLang is welcome but not required; everything is Apache-2.0.

| Requirement | Where this repository answers it |
| --- | --- |
| Strix Halo primary, R9700 advanced | `--gpu strix-halo` (gfx1151) and `--gpu r9700` (gfx1201), registered in [skills.py](src/kda/skills.py) with [rdna35-hardware](skills/rdna35-hardware/SKILL.md) and [rdna4-hardware](skills/rdna4-hardware/SKILL.md) |
| AMD compilers and profilers | [amdgpu-profiling](skills/amdgpu-profiling/SKILL.md): `rocprof-compute` (formerly `omniperf`), `--experimental` on gfx12 |
| Candidate → correctness → timing on the target card → iterate | The five-stage [judge](docs/designing-judges.md), unchanged |
| Timing a Radeon honestly | [timer_protocol.py](src/kda/harness/timer_protocol.py): CUPTI on NVIDIA, a HIP event pair on ROCm (`timer=hip-event`) with an L2 flush per call; a graph request falls back to eager and records it |
| The Strix Halo image | [Dockerfile.rocm](runtimes/Dockerfile.rocm), `ROCM_ARCH=gfx1151` by default; end-to-end runs use upstream `docker/rocm-gfx1151.Dockerfile` with `--attention-backend triton` |
| Ship the kernel in SGLang's shape | [skills/README.md](skills/README.md#where-generated-kernels-land): `KernelBackend.KDA` specs, the `sglang.kernels.ops.<group>` facade, `*_gfx1151` / `*_gfx1201` variants of the gfx950 kernels |

Targets, skills, the vendor-dispatched timer and the ROCm image skeleton are in
place. The operator-level speedup and the Strix Halo end-to-end gain need the real
cards and stay hardware-gated. Two pieces are still open: there is no
`tasks/openkda/` AMD task pack yet, so the built-in tasks run on the AMD targets as
they are, and `Dockerfile.rocm` still needs the real Radeon base image and wheel
index instead of its skeleton.

## License

KDA is licensed under the [Apache License 2.0](LICENSE).
