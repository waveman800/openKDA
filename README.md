<h1 align="center">OpenKDA</h1>

<p align="center">
  面向 AMD 的开源多后端 Kernel Design Agent
</p>

**OpenKDA 用编码 agent 生成、验证并调优 AMD GPU 算子。** 每个任务定义算子、
真实负载、基线实现与精度容忍度；agent 在共享 GPU 上并行优化，独立 judge 先校验
正确性、再在同一张卡上测速，给出相对基线的加速比。

本项目由 NVIDIA 的 [KDA（Kernel Design Agents）](https://github.com/NVlabs/kda)
改造而来：把同一套"生成候选 → 正确性校验 → 目标卡测速 → 迭代"的闭环从 CUDA
搬到 AMD，覆盖 Instinct（CDNA）与 Radeon / Ryzen AI Max（RDNA）两类硬件。
CUDA 路径保持可用，两个后端并存。

![KDA 先剖析服务引擎，再由 agent 与 judge 反馈并行优化算子，最后回到引擎中验证。](docs/figures/method-overview.svg)

## 支持的硬件与语言

| 工作卡 | 厂商 | 编译目标 | 硬件技能 |
| --- | --- | --- | --- |
| `h100` / `h200` / `h20` | NVIDIA | `sm_90a` | [sm90-hardware](skills/sm90-hardware/SKILL.md) |
| `b200` / `gb200` | NVIDIA | `sm_100a` | [sm100-hardware](skills/sm100-hardware/SKILL.md) |
| `b300` / `gb300` | NVIDIA | `sm_103a` | [sm100-hardware](skills/sm100-hardware/SKILL.md) |
| `strix-halo` | AMD | `gfx1151` | [rdna35-hardware](skills/rdna35-hardware/SKILL.md) |
| `r9700` | AMD | `gfx1201` | [rdna4-hardware](skills/rdna4-hardware/SKILL.md) |
| `mi300x` / `mi325x` | AMD | `gfx942` | [cdna3-hardware](skills/cdna3-hardware/SKILL.md) |
| `mi350x` / `mi355x` | AMD | `gfx950` | [cdna4-hardware](skills/cdna4-hardware/SKILL.md) |

`--gpu` 决定 `repo/AGENTS.md` 里写的编译目标与该次实验默认装载的两个技能：硬件
技能加剖析技能，NVIDIA 用 [kernel-profiling](skills/kernel-profiling/SKILL.md)，
AMD 用 [amdgpu-profiling](skills/amdgpu-profiling/SKILL.md)（ROCm Compute
Profiler，即 `rocprof-compute`）。注册表见 [src/kda/skills.py](src/kda/skills.py)。

八个内置任务支持 CUDA C++、CuTe DSL、Triton、TileLang、[TIRx](docs/blackwell-tirx.md)，
在 AMD 上支持 HIP C++ 与 Triton (ROCm)。

## 比赛：AIHT2027 课题 1.1

本仓库参加[魔搭 AI 公开赛 2027](https://modelscope.cn/active/AIHT2027) 方向一
「Infra 系统与异构算力」的**课题 1.1：面向 AMD 的开源多后端 Kernel Design Agent
（OpenKDA）**，由 SGLang 社区出题，导师为 Kevin Mi 与 Yichi Zhang（RadixArk MTS，
SGLang Maintainer）。完整中文说明与逐条验收对照见
[docs/aiht2027-track-1.1.md](docs/aiht2027-track-1.1.md)，改造任务卡与验证记录见
[migrations/](migrations/README.md)。

**课题目标**：KDA 用 agent 生成、调优、验证 GPU 算子，但公开项目只面向 CUDA。
本课题把这套流程搬到 AMD，让新硬件的算子适配不再靠人手逐个编写。要重接一套与
CUDA 不同的编译和性能分析工具，让算子定义、真实负载与正确性测试跨平台复用，
落地场景是 SGLang 在 Radeon 显卡和 Ryzen AI PC 上的推理。

**比赛任务**：固定算子；指定硬件 **Strix Halo 为主，R9700 为进阶**；搭出
"生成候选 → 正确性测试 → 目标卡测速 → 迭代"的 agent 流程；每队 token 额度相同
以保证公平；阶段任务是在一个指定算子上跑通全流程，生成的算子通过正确性测试。

**时间节点**（与赛事赛程对齐）：

| 里程碑 | 时间 | 要求 |
| --- | --- | --- |
| 开题 | 报名后 | 定下 agent 流程设计和工具链方案 |
| 第一次检查 | 赛程内 | 一个算子跑通全流程 |
| 第二次检查 | 2027 年 3 月上旬前 | 全部指定算子在 Strix Halo 上有结果 |
| 统一交付 | 2027 年 3 月上旬 | 仓库、生成的算子、报告，提交至魔搭社区与 GitHub |
| 总决赛 | 2027 年 3 月下旬 | 各课题 Best Team 同场答辩，角逐全场大奖 |

**验收标准四项**：生成的算子与参考实现数值一致；算子级加速比；Strix Halo 上
SGLang 端到端收益；token 用量不超额度。**交付物**是独立仓库（agent 流程、算子
定义、测试、生成的算子），同步开源至魔搭社区与 GitHub 并互附链接。**合入**方面，
生成的算子可按 [`kda_kernels` 的规范](https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/README.md)
向 SGLang 提 PR，合并不是硬条件。**许可证**为全部公开、Apache-2.0。**进入生态
的路径**：算子进 SGLang 的 `kda_kernels/`，流程成为 KDA 的 AMD 后端。

| 课题要求 | 本仓库的落点 |
| --- | --- |
| Strix Halo 为主，R9700 为进阶 | `--gpu strix-halo`（gfx1151）与 `--gpu r9700`（gfx1201），注册于 [skills.py](src/kda/skills.py)，技能为 [rdna35-hardware](skills/rdna35-hardware/SKILL.md) 与 [rdna4-hardware](skills/rdna4-hardware/SKILL.md) |
| AMD 的编译与性能分析工具 | [amdgpu-profiling](skills/amdgpu-profiling/SKILL.md)：`rocprof-compute`（原 `omniperf`），gfx12 需 `--experimental` |
| 候选 → 正确性 → 目标卡测速 → 迭代 | 五阶段 [judge](docs/designing-judges.md)，流程不变 |
| 在 Radeon 上可信地测速 | [timer_protocol.py](src/kda/harness/timer_protocol.py)：NVIDIA 用 CUPTI，ROCm 用 HIP event 对（`timer=hip-event`）并每次查询前冲刷 L2；ROCm 上抓图请求回落 `eager` 并如实记录 |
| token 额度相同 | launcher 的 `--tokens` / `--dollars` 计入实验预算，与速度一并报告 |
| Strix Halo 镜像 | [Dockerfile.rocm](runtimes/Dockerfile.rocm)，`ROCM_ARCH` 默认 `gfx1151`；端到端跑 SGLang 用上游 `docker/rocm-gfx1151.Dockerfile` 加 `--attention-backend triton` |
| 算子按 SGLang 规范可交付 | [skills/README.md](skills/README.md#where-generated-kernels-land)：`KernelBackend.KDA` 的 spec、`sglang.kernels.ops.<group>` façade、gfx950 算子的 `*_gfx1151` / `*_gfx1201` 变体 |
| 全部公开、Apache-2.0 | [LICENSE](LICENSE) |

目标卡、技能、按厂商分派的计时与环境证明、ROCm 镜像骨架已完成。算子级加速比与
Strix Halo 端到端收益需要真机，仍标为 hardware-gated。另有两处未完成：
`tasks/openkda/` 的 AMD 专用任务包尚未创建，内置任务直接在 AMD 目标上复用；
`Dockerfile.rocm` 仍是骨架，需接入真正的 Radeon 基础镜像与 wheel index。

## 快速开始

以 CPU 暂存一个内置任务，确认 agent 拿到的任务文档与技能，然后在 GPU 上跑。

```sh
uv sync --locked
run=$(mktemp -d "$PWD/experiments/gdn.XXXXXX")
uv run python launcher/stage_cells.py "$run" s1 gdn_prefill \
  --language triton --gpu b300 --gpus 0 --hours 1
cell=$(realpath "$run"/*/*/*/s1)
```

构建运行镜像，再用 `cellctl.sh` 启动 broker、judge 与 agent：

```sh
docker build -f runtimes/Dockerfile -t kda .
bash launcher/cellctl.sh start "$cell"
bash launcher/cellctl.sh status "$cell"
```

agent 在 `$cell/repo` 里工作，用 `gpu-run` 测速、用 `scripts/commit_and_submit.sh`
提交，judge 的结论写在 `$run/.judge/ledger.csv` 的 `score` 列（`1.2` 即大负载上
1.2× 的几何平均加速比）。完整的四步流程、目录索引与排错见
[docs/getting-started.md](docs/getting-started.md)，AMD 目标把 `--gpu` 换成
`strix-halo` 或 `r9700`、镜像换成 `-f runtimes/Dockerfile.rocm`。

## 仓库结构

| 路径 | 内容 |
| --- | --- |
| [src/kda/](src/kda) | judge、harness、执行后端、任务加载、技能注册 |
| [launcher/](launcher/README.md) | 按任务与种子暂存 cell，启停 broker 与 judge |
| [workflows/](workflows/README.md) | Ralph Loop、Flame Chase 等 agent 编排 |
| [skills/](skills/README.md) | 各卡硬件技能与剖析技能 |
| [tasks/](tasks) | 八个内置任务（mlsys26 / mlsys27） |
| [runtimes/](runtimes) | `kda`、`kda:sglang`、`kda:tilelang`、`kda:tirx`、`kda:rocm` 镜像 |
| [migrations/](migrations/README.md) | RSI 改造任务卡、验收阶梯与 ledger |
| [docs/](docs/README.md) | 全部文档索引 |

## 文档

| 我想… | 读 |
| --- | --- |
| 参赛或对照课题要求 | [比赛说明](docs/aiht2027-track-1.1.md) |
| 从零跑起来 | [快速开始](docs/getting-started.md) |
| 自定义算子与任务 | [外部任务](docs/creating-tasks.md) · [trace 任务](docs/trace-tasks.md) |
| 设计正确性检查 | [judge 设计](docs/designing-judges.md) · [各算子误差界](docs/kernel-acceptance.md) |
| 换执行后端 | [执行后端](docs/backends.md) · [无 Docker 直跑](docs/docker-free.md) |
| 服务引擎视角 | [engine 工作流](engine/workflows/README.md) · [engine 技能](engine/README.md) |

跑 CPU 测试用 `uv run pytest`。

## 许可与致谢

本仓库的成果**全部公开、Apache-2.0**，与课题要求的可公开范围一致。上游
[KDA](https://github.com/NVlabs/kda)（NVIDIA）提供了 agent 工作流、judge 与整套
任务体系，方法见[技术报告](https://arxiv.org/abs/2612.38337)；AMD 后端的改造
过程本身走本仓库自己的 RSI 闭环，逐轮记录在
[migrations/ledger.csv](migrations/ledger.csv)。

整合 KDA 产出的代码时，请在下游项目的提交信息与 PR 描述里保留一次致谢：

```text
Co-developed by KDA (@kernel-design-agents)
```
