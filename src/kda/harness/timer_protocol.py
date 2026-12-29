# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The benchmark timer's protocol, shared by the conductor and the candidate worker.

Kept in its own module so the fenced worker can read the protocol without
importing :mod:`kda.harness.bench_common`, which is the conductor's.
"""

from __future__ import annotations

import torch

TIMER_PROTOCOL = {
    # CUDA: FlashInfer's CUPTI timer, which must be able to import CUPTI.
    "required_cupti_major": 13,
    "cold_l2_cache": True,
    # ROCm has no CUPTI. There the timer is a pair of HIP events around each
    # call, with a buffer larger than any target part's MALL / Infinity Cache
    # written before every iteration to keep every iteration cold, which is what
    # ``cold_l2_cache`` does for the CUPTI timer on CUDA.
    "rocm_timer": "hip-event",
    "rocm_flush_bytes": 256 << 20,
}


def is_rocm() -> bool:
    """Whether this interpreter is a ROCm build of PyTorch."""
    return bool(getattr(getattr(torch, "version", None), "hip", None))


def resolve_timing_mode(timing_mode: str) -> str:
    """The timing mode this host can actually run.

    ``cuda_graph`` replay is NVIDIA-only: the capture path is CUDA's, and the
    ROCm timer measures eager calls. Asking for it on ROCm is not an error, so a
    task's default keeps working, but the run is scored eagerly and says so.
    """
    if timing_mode == "cuda_graph" and is_rocm():
        return "eager"
    return timing_mode
