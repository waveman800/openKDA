# 比赛说明：魔搭 AI 公开赛 2027 · 课题 1.1

本仓库参加的是[魔搭 AI 公开赛 2027（AI Hackathon Tour 2027）](https://modelscope.cn/active/AIHT2027)
方向一「Infra 系统与异构算力」下的**课题 1.1：面向 AMD 的开源多后端 Kernel
Design Agent（OpenKDA）**，由 **SGLang 社区**出题。这份文档把赛事规则、课题
要求与本仓库的落点放在一处，作为提交前的对照清单。课题原文见
[课题 1.1 详情页](https://yinchao-ms-aiht2027.ms.show/1.1.html)。

## 赛事基本盘

赛事由魔搭社区（ModelScope）主办，联合 DCAI@PKU、Google LiteRT、国家天文台、
HKUDS、LlamaFactory、OpenBMB、SGLang、Simplex AI、他山科学智能社区、vLLM
等开源社区与实验室出题，共八个方向、三十余道课题。课题 1.1 的导师是
Kevin Mi 与 Yichi Zhang（均为 RadixArk MTS、SGLang Maintainer）。

赛程（北京时间）：

| 阶段 | 时间 | 内容 |
| --- | --- | --- |
| 报名 | 即日起至 2027-01-10 18:00 | 选定意向课题并提交团队信息 |
| 立项与实战 | 截至 2027 年 3 月上旬 | 与 Mentor 推进项目，统一提交代码、模型/数据集、demo、复现说明与实验结果 |
| 课题评审 | 2027 年 3 月中旬 | 每个课题选出 1 支 Best Team，晋级总决赛 |
| 总决赛 | 2027 年 3 月下旬 | 各课题 Best Team 同场答辩，角逐全场大奖 |

赛制是**二阶评审**：第一阶在同一课题内评出唯一的 Best Team，第二阶由各课题
Best Team 跨课题角逐全场大奖。开题时公布该题的评测基线、资源约束与交付要求；
同题团队在相同条件下比较，评委结合代码、测试与复现实验判断哪支队伍最充分地
解决了题目提出的问题。

参赛门槛很具体：1–3 人成队，支持单人出战；作品须**双向开源**到魔搭社区与
GitHub，两处仓库互附链接，并提供安装说明、测试与复现脚本；核心实验无法复现，
或存在数据泄露、评测作弊等违规行为的，取消评奖资格。总决赛中直接指导过某支
队伍或与其有利益关联的评委须回避该队的打分与定奖。赛事为入围课题提供算力与
Token 支持（AMD、平头哥、Qoder、阿里云百炼），并设现金奖金池与真格基金
1v1 交流、实习/面试直通等附加通道。

## 课题 1.1 要求

课题目标：Kernel Design Agents（KDA）用 agent 生成、调优、验证 GPU 算子，但
公开项目只面向 CUDA；本课题把这套流程搬到 AMD，让新硬件的算子适配不再靠人手
逐个编写。

问题与应用场景有三条：AMD 的编译和性能分析工具与 CUDA 不同，agent 流程要重新
接；算子定义、真实负载、正确性测试要能跨平台复用；落地场景是 SGLang 在 Radeon
显卡和 Ryzen AI PC 上的推理。

比赛任务是**固定算子**，**指定硬件：Strix Halo 为主，R9700 为进阶**，搭出
"生成候选 → 正确性测试 → 目标卡测速 → 迭代"的 agent 流程；每队 token 额度相同
以保证公平；阶段任务是在一个指定算子上跑通全流程，生成的算子通过正确性测试。
能力要求是 Triton 或 CUDA/HIP、GPU 性能分析、熟悉 agent 工具，建议 2–3 人。
导师安排为每周一次线上答疑、飞书群异步回复、两次正式进度检查。

出题方给出的已有基础正是本仓库改造的出发点：KDA 官方项目；SGLang 的
[`python/sglang/kernels/kda_kernels/`](https://github.com/sgl-project/sglang/tree/main/python/sglang/kernels/kda_kernels)
（已有 KDA 生成的 gfx950 算子）与
[`python/sglang/kernels/README.md`](https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/README.md)
（算子注册规范）；[`docker/rocm-gfx1151.Dockerfile`](https://github.com/sgl-project/sglang/blob/main/docker/rocm-gfx1151.Dockerfile)
（Strix Halo 镜像）。

时间节点：开题定下 agent 流程设计和工具链方案；第一次检查要求一个算子跑通
全流程；第二次检查要求全部指定算子在 Strix Halo 上有结果；交付仓库、生成的
算子与报告。

验收标准有四条：生成的算子与参考实现数值一致；算子级加速比；Strix Halo 上
SGLang 端到端收益；token 用量不超额度。交付物是独立仓库（agent 流程、算子
定义、测试、生成的算子）。合入方面，生成的算子可按 `kda_kernels` 的规范向
SGLang 提 PR，**合并不是硬条件**。可公开范围与许可证为**全部公开、Apache-2.0**。
进入生态的路径有两条：算子进 SGLang 的 `kda_kernels/`，流程成为 KDA 的 AMD 后端。

## 本仓库的落点

下表把课题的每一条要求对到具体文件，方便赛前自检。改造过程本身走本仓库的
RSI 闭环，任务卡与验证记录在 [`migrations/`](../migrations/README.md)。

| 课题要求 | 本仓库的落点 |
| --- | --- |
| 指定硬件 Strix Halo 为主 | `--gpu strix-halo`（`gfx1151`）→ [`skills/rdna35-hardware`](../skills/rdna35-hardware/SKILL.md) |
| R9700 为进阶 | `--gpu r9700`（`gfx1201`）→ [`skills/rdna4-hardware`](../skills/rdna4-hardware/SKILL.md) |
| 目标注册与 AGENTS.md 渲染 | [`src/kda/skills.py`](../src/kda/skills.py)、[`launcher/stage_cells.py`](../launcher/stage_cells.py) |
| AMD 的编译与性能分析工具 | [`skills/amdgpu-profiling`](../skills/amdgpu-profiling/SKILL.md)（`rocprof-compute`，gfx12 需 `--experimental`） |
| 生成候选 → 正确性 → 目标卡测速 → 迭代 | judge 五阶段：[`docs/designing-judges.md`](designing-judges.md)，阶段 0–2 报错、阶段 3 私有输入、阶段 4 计时 |
| 目标卡测速的可信度 | [`src/kda/harness/timer_protocol.py`](../src/kda/harness/timer_protocol.py)：NVIDIA 用 CUPTI，ROCm 用 HIP event 对（`timer=hip-event`）并每次查询前冲刷 L2；ROCm 上 `cuda_graph` 如实回落 `eager` |
| Strix Halo 镜像 | [`runtimes/Dockerfile.rocm`](../runtimes/Dockerfile.rocm)（`ROCM_ARCH` 默认 `gfx1151`）；端到端跑 SGLang 用上游 `docker/rocm-gfx1151.Dockerfile` + `--attention-backend triton` |
| token 额度 | launcher 的 `--tokens` / `--dollars` 计入实验预算，与速度一并报告 |
| 算子按 `kda_kernels` 规范可 PR | [`skills/README.md`](../skills/README.md#where-generated-kernels-land)：`KernelBackend.KDA` 的 `KernelSpec`、`sglang.kernels.ops.<group>` façade、`*_gfx1151` / `*_gfx1201` 变体 |
| 全部公开、Apache-2.0 | 见 [`LICENSE`](../LICENSE) |

当前状态：目标卡、技能、计时与环境证明、镜像骨架这一层已完成（P5 的 L0/L1）；
算子级加速比与 Strix Halo 端到端收益需要真机，仍标为 hardware-gated。详见
[`migrations/p5-aiht2027-track.md`](../migrations/p5-aiht2027-track.md) 与
[`migrations/ledger.csv`](../migrations/ledger.csv)。

## 尚未完成的部分

`tasks/openkda/` 的 AMD 专用任务包尚未创建（对应 P2/P3），因此目前跑的是内置
任务在 AMD 目标上的复用；`runtimes/Dockerfile.rocm` 仍是骨架，需要接入真正的
Radeon 基础镜像与 wheel index；两个 RDNA 技能里的硬件数字是 datasheet 级起点，
必须在真机上按 `reference/measured.md` 重标定后才能当门槛用。

## 参考

1. [魔搭 AI 公开赛 2027 官网](https://modelscope.cn/active/AIHT2027)
2. [课题 1.1 详情：面向 AMD 的开源多后端 Kernel Design Agent（OpenKDA）](https://yinchao-ms-aiht2027.ms.show/1.1.html)
3. [参赛指南：如何将开源产出接入魔搭全栈生态](https://modelscope.cn/posts/440104)
4. [SGLang kernels 注册规范](https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/README.md)
5. [SGLang kda_kernels](https://github.com/sgl-project/sglang/tree/main/python/sglang/kernels/kda_kernels)
