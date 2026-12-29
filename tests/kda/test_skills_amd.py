# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""AMD Instinct targets: hardware skills, vendor dispatch and language profiles."""

from pathlib import Path, PurePosixPath

import pytest

from kda import skills
from kda.tasks.languages import get_language

ROOT = Path(__file__).parents[2] / "skills"


def test_amd_targets_share_the_nvidia_registry() -> None:
    assert skills.vendor("mi300x") == "amd"
    assert skills.vendor("mi350x") == "amd"
    assert skills.vendor("h200") == "nvidia"
    assert skills.GPU_TARGETS["mi300x"].arch == "gfx942"
    assert skills.GPU_TARGETS["mi350x"].arch == "gfx950"
    assert skills.GPU_TARGETS["mi300x"].hardware_skill == "cdna3-hardware"
    assert skills.GPU_TARGETS["mi355x"].hardware_skill == "cdna4-hardware"


def test_amd_default_skills_pair_the_amd_profiling_skill() -> None:
    assert skills.default_skills("mi300x") == ("cdna3-hardware", "amdgpu-profiling")
    assert skills.default_skills("mi355x") == ("cdna4-hardware", "amdgpu-profiling")
    # NVIDIA cells keep the Nsight profiling skill.
    assert skills.default_skills("b300") == ("sm100-hardware", "kernel-profiling")


def test_amd_skills_are_bundled_and_mountable(tmp_path) -> None:
    names = {path.parent.name for path in ROOT.glob("*/SKILL.md")}
    assert {"cdna3-hardware", "cdna4-hardware", "amdgpu-profiling"} <= names
    for name in ("cdna3-hardware", "cdna4-hardware", "amdgpu-profiling"):
        assert f"name: {name}\n" in (ROOT / name / "SKILL.md").read_text()
    skills.snapshot_skills(
        ROOT, tmp_path, ("cdna3-hardware", "amdgpu-profiling")
    )
    assert (tmp_path / "cdna3-hardware/reference/measured.md").is_file()
    assert (tmp_path / "amdgpu-profiling/SKILL.md").is_file()


def test_mounts_reject_two_hardware_skills_but_allow_vendor_mix() -> None:
    with pytest.raises(ValueError, match="one hardware skill"):
        skills.parse_skills("cdna3-hardware,cdna4-hardware")
    mounts = skills.skill_mounts(
        ROOT, ("cdna3-hardware", "kernel-profiling"), PurePosixPath("/r")
    )
    # Each mounted skill lands once per agent directory (.claude/.codex/.kimi-code).
    assert len(mounts) == 6


def test_hip_and_triton_rocm_language_profiles() -> None:
    hip = get_language("hip")
    assert hip.title == "HIP C++"
    assert "hipcc" in hip.language_rule
    rocm_triton = get_language("triton-rocm")
    assert "ROCm" in rocm_triton.title
    assert "aiter" in rocm_triton.language_rule
    # The NVIDIA-only profile stays untouched.
    assert get_language("tirx").title == "TIRx-lite"
