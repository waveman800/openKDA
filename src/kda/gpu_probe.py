# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Vendor-dispatching GPU provenance probes for the execution backends.

The backends record which card model and driver a job ran on. NVIDIA answers
through ``nvidia-smi`` query flags; AMD answers through ``amd-smi`` JSON, whose
static tables carry the same identity. Every probe fails soft: a silent or
absent CLI leaves ``"unknown"`` rather than raising, so GPU-less hosts and
containers keep producing provenance records.
"""

from __future__ import annotations

import json
import shutil
import subprocess

_TIMEOUT_S = 30


def cli_vendor() -> str:
    """The management CLI present on this host: ``amd`` or ``nvidia``."""
    if shutil.which("amd-smi") is not None:
        return "amd"
    return "nvidia"


def _nvidia_identity(gpu: str | None) -> tuple[str, str]:
    argv = ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]
    if gpu is not None:
        argv.extend(["-i", gpu])
    try:
        done = subprocess.run(
            argv, capture_output=True, text=True, timeout=_TIMEOUT_S, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown", "unknown"
    line = done.stdout.strip().splitlines()[0] if done.stdout.strip() else ""
    model, _, driver = line.partition(",")
    return model.strip() or "unknown", driver.strip() or "unknown"


def _amd_identity(gpu: str | None) -> tuple[str, str]:
    argv = ["amd-smi", "static", "--json"]
    if gpu is not None:
        argv.extend(["-g", gpu])
    try:
        done = subprocess.run(
            argv, capture_output=True, text=True, timeout=_TIMEOUT_S, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown", "unknown"
    if done.returncode != 0:
        return "unknown", "unknown"
    try:
        report = json.loads(done.stdout)
    except json.JSONDecodeError:
        return "unknown", "unknown"
    entries = report.get("gpu_data") or report.get("gpu") or []
    entry = entries[0] if entries else {}
    gpu_table = entry.get("gpu", {}) if isinstance(entry.get("gpu"), dict) else entry
    model = str(gpu_table.get("name") or gpu_table.get("vbios_version") or "").strip()
    driver = str(gpu_table.get("driver_version") or "").strip()
    return model or "unknown", driver or "unknown"


def gpu_identity(gpu: str | None = None) -> tuple[str, str]:
    """``(model, driver version)`` of one card (or the first visible one).

    Both fields are ``"unknown"`` where the vendor CLI is silent.
    """
    if cli_vendor() == "amd":
        return _amd_identity(gpu)
    return _nvidia_identity(gpu)


def list_gpu_indices() -> str:
    """One GPU index per line across the visible cards, or ``""`` when silent."""
    if cli_vendor() == "amd":
        try:
            done = subprocess.run(
                ["amd-smi", "static", "--json"],
                capture_output=True,
                text=True,
                timeout=_TIMEOUT_S,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return ""
        if done.returncode != 0:
            return ""
        try:
            report = json.loads(done.stdout)
        except json.JSONDecodeError:
            return ""
        entries = report.get("gpu_data") or report.get("gpu") or []
        lines = [str(entry.get("gpu", i)) for i, entry in enumerate(entries)]
        return "\n".join(lines)
    try:
        done = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return done.stdout.strip() if done.returncode == 0 else ""
