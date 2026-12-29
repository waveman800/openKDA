# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""AMD targets (Instinct CDNA and Radeon/Ryzen RDNA): skills, vendor dispatch, languages."""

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


def test_aiht2027_targets_name_strix_halo_and_the_r9700() -> None:
    """Track 1.1 fixes the hardware: Strix Halo primary, R9700 advanced."""
    assert skills.vendor("strix-halo") == "amd"
    assert skills.vendor("r9700") == "amd"
    assert skills.GPU_TARGETS["strix-halo"].arch == "gfx1151"
    assert skills.GPU_TARGETS["r9700"].arch == "gfx1201"
    assert skills.default_skills("strix-halo") == ("rdna35-hardware", "amdgpu-profiling")
    assert skills.default_skills("r9700") == ("rdna4-hardware", "amdgpu-profiling")


def test_rdna_skills_are_bundled_and_mountable(tmp_path) -> None:
    for name in ("rdna35-hardware", "rdna4-hardware"):
        skill = ROOT / name
        assert f"name: {name}\n" in (skill / "SKILL.md").read_text()
        assert (skill / "reference/measured.md").is_file()
    skills.snapshot_skills(ROOT, tmp_path, ("rdna35-hardware", "amdgpu-profiling"))
    assert (tmp_path / "rdna35-hardware/reference/measured.md").is_file()
    # RDNA and CDNA hardware skills are still one-per-cell.
    with pytest.raises(ValueError, match="one hardware skill"):
        skills.parse_skills("rdna35-hardware,rdna4-hardware")
    with pytest.raises(ValueError, match="one hardware skill"):
        skills.parse_skills("rdna35-hardware,cdna3-hardware")

