# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Select local kernel skills and mount each experiment's copies read-only."""

from __future__ import annotations

import argparse
import shutil
import sys
from collections.abc import Iterable
from pathlib import Path, PurePosixPath
from typing import NamedTuple


class GpuTarget(NamedTuple):
    vendor: str
    capability: str
    arch: str
    hardware_skill: str


# --gpu describes the worker, which may be remote from the launcher.
GPU_TARGETS = {
    "h100": GpuTarget("nvidia", "9.0", "sm_90a", "sm90-hardware"),
    "h200": GpuTarget("nvidia", "9.0", "sm_90a", "sm90-hardware"),
    # H20 is Hopper's cut-down board: same sm_90a code paths, 78 SMs, less HBM bandwidth.
    "h20": GpuTarget("nvidia", "9.0", "sm_90a", "sm90-hardware"),
    "b200": GpuTarget("nvidia", "10.0", "sm_100a", "sm100-hardware"),
    "gb200": GpuTarget("nvidia", "10.0", "sm_100a", "sm100-hardware"),
    "b300": GpuTarget("nvidia", "10.3", "sm_103a", "sm100-hardware"),
    "gb300": GpuTarget("nvidia", "10.3", "sm_103a", "sm100-hardware"),
    "mi300x": GpuTarget("amd", "gfx942", "gfx942", "cdna3-hardware"),
    "mi325x": GpuTarget("amd", "gfx942", "gfx942", "cdna3-hardware"),
    "mi350x": GpuTarget("amd", "gfx950", "gfx950", "cdna4-hardware"),
    "mi355x": GpuTarget("amd", "gfx950", "gfx950", "cdna4-hardware"),
    # AIHT2027 track 1.1: the APU is the primary target, the workstation card the advanced one.
    "strix-halo": GpuTarget("amd", "gfx1151", "gfx1151", "rdna35-hardware"),
    "r9700": GpuTarget("amd", "gfx1201", "gfx1201", "rdna4-hardware"),
}

# Keys are directory names under skills/. Values go into the cell's AGENTS.md.
SKILLS = {
    "sm90-hardware": "Check Hopper limits, warpgroup synchronization and instruction behavior.",
    "sm100-hardware": "Check Blackwell limits, memory layouts and synchronization contracts.",
    "cdna3-hardware": (
        "Check Instinct MI300 (gfx942/CDNA3) limits, MFMA wave64 scheduling, LDS/buffer "
        "instruction behavior and XCD locality."
    ),
    "cdna4-hardware": (
        "Check Instinct MI350 (gfx950/CDNA4) limits, MFMA/block-scale layouts, LDS usage "
        "and XCD synchronization contracts."
    ),
    "rdna35-hardware": (
        "Check Ryzen AI Max (gfx1151/RDNA3.5) limits, wave32 WMMA, 64 KiB LDS per CU, "
        "unified LPDDR5X bandwidth and APU power budgets."
    ),
    "rdna4-hardware": (
        "Check Radeon AI PRO R9700 (gfx1201/RDNA4) limits, wave32 WMMA and FP8 shapes, "
        "128 KiB LDS per WGP and GDDR6 bandwidth."
    ),
    "kernel-profiling": (
        "Plan the pipeline, measure the critical path and analyze Nsight Compute reports. "
        "Profile a separate probe because the benchmark already uses CUPTI."
    ),
    "amdgpu-profiling": (
        "Plan the pipeline, measure the critical path and analyze ROCm Compute Profiler "
        "(rocprof) reports on AMD GPUs."
    ),
}

# Codex also discovers .agents/skills. Mounting there would list each skill twice.
SKILL_DESTINATIONS = (".claude/skills", ".codex/skills", ".kimi-code/skills")
_IGNORE = shutil.ignore_patterns(
    ".git", "__pycache__", "*.pyc", ".pytest_cache", ".ruff_cache"
)


def default_skills(gpu: str) -> tuple[str, str]:
    target = GPU_TARGETS[gpu]
    if target.vendor == "amd":
        return target.hardware_skill, "amdgpu-profiling"
    return target.hardware_skill, "kernel-profiling"


def vendor(gpu: str) -> str:
    """The GPU's vendor: ``nvidia`` for the CUDA targets, ``amd`` for Instinct and Radeon."""
    return GPU_TARGETS[gpu].vendor


def _usage(name: str) -> str:
    if name not in SKILLS:
        raise ValueError(f"unknown skill: {name}")
    return SKILLS[name]


def parse_skills(names: str) -> tuple[str, ...]:
    """An explicit list replaces the defaults. An empty list disables skills."""
    wanted = tuple(dict.fromkeys(n.strip() for n in names.split(",") if n.strip()))
    for name in wanted:
        _usage(name)
    hardware = {target.hardware_skill for target in GPU_TARGETS.values()}
    if len(hardware.intersection(wanted)) > 1:
        raise ValueError("choose one hardware skill per cell")
    return wanted


def agents_section(names: Iterable[str]) -> str:
    lines = [f"- `{name}` — {_usage(name)}\n" for name in names]
    return "\n## Skills\n\n" + "".join(lines) if lines else ""


def skill_dir(root: Path, name: str) -> Path:
    _usage(name)
    path = root / name
    if not (path / "SKILL.md").is_file():
        raise FileNotFoundError(f"skill has no SKILL.md: {path}")
    return path


def snapshot_skills(source: Path, root: Path, names: Iterable[str]) -> None:
    """Copy a skill on its first use. Later seeds share the experiment's snapshot."""
    for name in names:
        if (root / name).exists():
            skill_dir(root, name)
        else:
            shutil.copytree(skill_dir(source, name), root / name, ignore=_IGNORE)


def stage_skills(work_dir: Path, skills: Iterable[Path]) -> None:
    """For manual workspaces, copy skill directories instead of using bind mounts."""
    for skill in skills:
        if not (skill / "SKILL.md").is_file():
            raise FileNotFoundError(f"skill has no SKILL.md: {skill}")
        for destination in SKILL_DESTINATIONS:
            shutil.copytree(
                skill,
                work_dir / destination / skill.name,
                ignore=_IGNORE,
                dirs_exist_ok=True,
            )


def skill_mounts(
    root: Path, names: Iterable[str], repo: PurePosixPath
) -> list[tuple[Path, PurePosixPath]]:
    """(host directory, path in the container) for each skill at each agent's destination."""
    mounts = []
    for name in names:
        skill = skill_dir(root, name)
        mounts += [
            (skill, repo / destination / name) for destination in SKILL_DESTINATIONS
        ]
    return mounts


def prepare_mountpoints(repo: Path, names: Iterable[str]) -> None:
    """Create the empty mountpoints in a cell's repo and keep them out of its git status.

    Docker would otherwise create missing mountpoints itself, as root on a rootful daemon.
    """
    lines = [
        f"/{destination}/{name}/"
        for name in names
        for destination in SKILL_DESTINATIONS
    ]
    for line in lines:
        (repo / line.strip("/")).mkdir(parents=True, exist_ok=True)
    exclude = repo / ".git" / "info" / "exclude"
    exclude.parent.mkdir(parents=True, exist_ok=True)
    have = exclude.read_text(encoding="utf-8") if exclude.exists() else ""
    new = [line for line in lines if line not in have.splitlines()]
    if new:
        sep = "" if not have or have.endswith("\n") else "\n"
        exclude.write_text(have + sep + "\n".join(new) + "\n", encoding="utf-8")


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="KDA agent skills")
    sub = parser.add_subparsers(dest="cmd", required=True)
    volumes = sub.add_parser("volumes", help="print the docker -v arguments for skills")
    volumes.add_argument("skills", help="comma-separated skill names")
    volumes.add_argument(
        "--root", type=Path, required=True, help="the experiment skill snapshots"
    )
    volumes.add_argument(
        "--repo", default="/workspace/repo", help="the repo in the container"
    )
    args = parser.parse_args(argv)
    try:
        mounts = skill_mounts(
            args.root, parse_skills(args.skills), PurePosixPath(args.repo)
        )
    except (ValueError, FileNotFoundError) as exc:
        print(f"kda.skills: {exc}", file=sys.stderr)
        return 1
    for host, container in mounts:
        print(f"-v\n{host}:{container}:ro")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
