# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The AMD timing path: HIP events instead of CUPTI, and what a run then records.

AIHT2027 track 1.1 scores on Radeon / Ryzen APUs, where CUPTI does not exist.
These tests pin the dispatch (which timer, which timing mode, what the
environment attestation requires) with torch faked, so they run on any host.
"""

from __future__ import annotations

import importlib
import sys
import types
from types import SimpleNamespace

import pytest


def _fake_torch(hip: str | None) -> types.ModuleType:
    torch = types.ModuleType("torch")
    torch.__version__ = "2.9.1+rocm7.2.0" if hip else "2.12.1"
    torch.version = SimpleNamespace(hip=hip, cuda=None if hip else "13.0")

    class Event:
        def __init__(self, enable_timing: bool = False) -> None:
            self.enable_timing = enable_timing

        def record(self) -> None:
            pass

        def synchronize(self) -> None:
            pass

        def elapsed_time(self, other) -> float:
            return 2.5

    torch.cuda = SimpleNamespace(
        Event=Event,
        synchronize=lambda device=None: None,
        current_device=lambda: 0,
        mem_get_info=lambda device=None: (1 << 30, 2 << 30),
        get_device_properties=lambda device: SimpleNamespace(
            name="AMD Radeon 8060S",
            gcnArchName="gfx1151:sramecc+:xnack-",
            total_memory=1 << 33,
            multi_processor_count=40,
            l2CacheSize=2 << 20,
        ),
    )
    torch.empty = lambda count, dtype=None, device=None: SimpleNamespace(
        zero_=lambda: None
    )
    torch.uint8 = "uint8"
    return torch


def _load(monkeypatch, *, hip: str | None):
    """Import bench_common and the protocol fresh, against a faked torch."""
    torch = _fake_torch(hip)
    monkeypatch.setitem(sys.modules, "torch", torch)
    import kda.harness as harness_pkg

    for name in ("verify", "pipeline", "bench_common", "timer_protocol"):
        fq = f"kda.harness.{name}"
        monkeypatch.setitem(sys.modules, fq, None)
        sys.modules.pop(fq, None)
        monkeypatch.setitem(harness_pkg.__dict__, name, None)
        harness_pkg.__dict__.pop(name, None)
    common = importlib.import_module("kda.harness.bench_common")
    return common, common.timer_protocol if hasattr(common, "timer_protocol") else None


def test_graph_replay_falls_back_to_eager_on_rocm(monkeypatch):
    common, _ = _load(monkeypatch, hip="7.2.0")
    assert common.resolve_timing_mode("cuda_graph") == "eager"
    assert common.resolve_timing_mode("eager") == "eager"


def test_graph_replay_stays_available_on_cuda(monkeypatch):
    common, _ = _load(monkeypatch, hip=None)
    assert common.resolve_timing_mode("cuda_graph") == "cuda_graph"
    assert common.resolve_timing_mode("eager") == "eager"


def test_time_fn_times_with_hip_events_on_rocm(monkeypatch):
    common, _ = _load(monkeypatch, hip="7.2.0")
    calls = []

    def fake_times(fn, args, warmup, iters, aggregate):
        calls.append((warmup, iters))
        return [1.0] * iters

    monkeypatch.setattr(common, "_rocm_times", fake_times)
    measured, timer = common.time_fn(
        lambda: None, (), "cuda:0", 1, 3, use_cuda_graph=True, keep_busy=False
    )
    assert (measured, timer) == (1.0, "hip-event")
    assert calls == [(1, 3)]


def test_time_fn_rejects_a_host_that_is_not_a_rocm_build(monkeypatch):
    common, _ = _load(monkeypatch, hip=None)
    # The CUDA path still demands CUPTI; it must never silently time by wall clock.
    monkeypatch.setattr(common, "_reset_persisting_l2_cache", lambda: None)
    monkeypatch.setattr(common.torch, "version", SimpleNamespace(hip=None, cuda="13.0"))

    def no_cupti():
        raise RuntimeError("CUPTI bindings are unavailable")

    monkeypatch.setattr(common, "_require_cupti", no_cupti)
    with pytest.raises(RuntimeError, match="CUPTI"):
        common.time_fn(lambda: None, (), "cuda:0", 1, 3, keep_busy=False)


def test_rocm_environment_is_attested_without_cupti(monkeypatch):
    common, _ = _load(monkeypatch, hip="7.2.0")
    for name, value in (
        ("_hipcc_version", "hipcc 7.2.0"),
        ("_cute_dsl_version", "unknown"),
        ("_python_packages_sha256", "pinned"),
        ("_module_tree_sha256", "pinned"),
        ("_flashinfer_identity", dict),
        ("_amd_device_environment", lambda device: {"gpu_uuid": "GPU-1"}),
    ):
        monkeypatch.setattr(common, name, (lambda v=value: v) if not callable(value) else value)

    environment = common.capture_environment(SimpleNamespace(index=0))

    # The gfx target is the ROCm analogue of a compute capability.
    assert environment["compute_capability"] == "gfx1151"
    assert environment["timer"] == "hip-event"
    assert environment["cupti_python_version"] == "not_supported"
    assert environment["nvcc_version"] == "hipcc 7.2.0"
    assert environment["torch_cuda_version"] == "7.2.0"
    # A recorded CuTe-DSL gap is allowed; the ROCm timer is what must be pinned.
    assert environment["cute_dsl_version"] == "unknown"


def test_rocm_environment_still_fails_on_a_missing_driver(monkeypatch):
    common, _ = _load(monkeypatch, hip="7.2.0")
    for name, value in (
        ("_hipcc_version", "unavailable:FileNotFoundError"),
        ("_cute_dsl_version", "unknown"),
        ("_python_packages_sha256", "pinned"),
        ("_module_tree_sha256", "pinned"),
        ("_flashinfer_identity", dict),
    ):
        monkeypatch.setattr(common, name, (lambda v=value: v) if not callable(value) else value)
    with pytest.raises(common.EnvironmentMismatch, match="nvcc_version"):
        common.capture_environment(SimpleNamespace(index=0))
