# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Baseline-as-candidate wrapper for the OpenKDA gdn_prefill kernel.

The AMD baseline is FLA's Triton ``chunk_kda`` (``fla.ops.kda``): the same
kernel the upstream mlsys26 task uses as its correctness reference. It runs
on ROCm through the Triton backend, so it works on Strix Halo and the R9700
without any NVIDIA-only dependency. The package travels with the wrapper
because a candidate cannot read the task's files.

Usage:
    bash scripts/bench_kernel.sh baseline_kernels/gdn_prefill.py
"""

from __future__ import annotations

import os

import torch

# FLA's Triton path, not the FlashKDA or TileLang backends: this task runs on
# AMD, where the fused NVIDIA CUTLASS kernels do not exist.
os.environ["FLA_FLASH_KDA"] = "0"
os.environ["FLA_TILELANG"] = "0"

from fla.ops.kda import chunk_kda


@torch.no_grad()
def run(q, k, v, state, A_log, a, dt_bias, b, cu_seqlens, scale, max_seq_len):
    # The standalone harness evaluates this reference in the same process, so
    # restore this solution's measured backend choice for every invocation.
    os.environ["FLA_FLASH_KDA"] = "0"
    os.environ["FLA_TILELANG"] = "0"
    output, final_state = chunk_kda(
        q=q,
        k=k,
        v=v,
        g=a,
        beta=b,
        scale=float(scale),
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
        state_v_first=True,
        safe_gate=True,
        lower_bound=-5.0,
        A_log=A_log,
        dt_bias=dt_bias,
        initial_state=state,
        output_final_state=True,
        cu_seqlens=cu_seqlens,
    )
    return output
