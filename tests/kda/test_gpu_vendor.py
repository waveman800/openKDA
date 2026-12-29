# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Vendor dispatch of the host-side GPU monitors, with the CLIs mocked out."""

import json
import subprocess

import pytest

from kda import gpu_clocks, gpu_locks


@pytest.fixture()
def amd_host(monkeypatch):
    monkeypatch.setattr(gpu_clocks.shutil, "which", lambda cli: "/usr/bin/amd-smi")
    return None


@pytest.fixture()
def nvidia_host(monkeypatch):
    def which(cli):
        return "/usr/bin/nvidia-smi" if cli == "nvidia-smi" else None

    monkeypatch.setattr(gpu_clocks.shutil, "which", which)
    return None


def test_lock_dispatches_to_amd_smi_on_an_amd_host(amd_host, monkeypatch):
    seen = {}

    def fake_run(argv, **kwargs):
        seen["argv"] = argv
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    gpu_clocks.lock_sm_clock(0, 1500)
    assert "amd-smi" in seen["argv"]
    assert "--perf-determinism" in seen["argv"]


def test_lock_dispatches_to_nvidia_smi_on_an_nvidia_host(nvidia_host, monkeypatch):
    seen = {}

    def fake_run(argv, **kwargs):
        seen["argv"] = argv
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    gpu_clocks.lock_sm_clock(0, 1500)
    assert "nvidia-smi" in seen["argv"]
    assert "-lgc" in seen["argv"]
    assert "1500,1500" in seen["argv"]


def test_applied_clock_parses_amd_smi_json(amd_host, monkeypatch):
    def fake_run(argv, **kwargs):
        if "metric" in argv:
            payload = {"gpu_data": [{"clock": {"sclk": "1499", "mclk": "2600"}}]}
            return subprocess.CompletedProcess(
                argv, 0, stdout=json.dumps(payload), stderr=""
            )
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert gpu_clocks.applied_sm_clock(0) == 1499


def test_applied_clock_keeps_the_nvidia_csv_path(nvidia_host, monkeypatch):
    def fake_run(argv, **kwargs):
        if any("query-gpu=clocks.sm" in token for token in argv):
            return subprocess.CompletedProcess(argv, 0, stdout="1515\n", stderr="")
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert gpu_clocks.applied_sm_clock(0) == 1515


def test_foreign_pids_falls_through_nvvm_to_amd_smi(monkeypatch):
    monkeypatch.setattr(gpu_locks, "_nvml_foreign_pids", lambda gpu: None)

    def fake_run(argv, **kwargs):
        payload = {"gpu_data": [{"gpu": 1, "processes": [{"pid": 4242}]}]}
        return subprocess.CompletedProcess(
            argv, 0, stdout=json.dumps(payload), stderr=""
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert gpu_locks.foreign_pids(1) == [4242]


def test_foreign_pids_fails_open_without_any_vendor(monkeypatch):
    monkeypatch.setattr(gpu_locks, "_nvml_foreign_pids", lambda gpu: None)
    monkeypatch.setattr(gpu_locks, "_amd_foreign_pids", lambda gpu: None)
    assert gpu_locks.foreign_pids(0) == []
