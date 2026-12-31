from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from shutil import copy2, copytree

import cv2

from sharedkernel.config_provider import ConfigProvider
from transform.painting_plan import read_plan
from transform.transform_config import EditPaintingConfig

ROOT = Path("data/output/edit_probe")
SEEDS = (42, 7)
RENDER_MINUTES = 150
CPU_THREADS = "14"


def probe_root() -> Path:
    provider = ConfigProvider.from_file(Path("config/config.toml"))
    edit = EditPaintingConfig.from_config_provider(provider)
    return ROOT / "cleared_input" if edit.use_cleared_input else ROOT


def run_directory(seed: int) -> Path:
    return probe_root() / "edit" / f"s{seed}"


def environment(seed: int) -> dict[str, str]:
    return {
        "BOMBIFIKATOR_TRANSFORM_EDIT_PAINTING_ENABLED": "true",
        "BOMBIFIKATOR_TRANSFORM_RENDERING_SEED": str(seed),
        "OMP_NUM_THREADS": CPU_THREADS,
        "MKL_NUM_THREADS": CPU_THREADS,
    }


def photo_stems(source: Path) -> frozenset[str]:
    return frozenset(task.photo_stem for task in read_plan(source / "plan.toml"))


def incomplete_outputs(directory: Path, stems: frozenset[str]) -> tuple[Path, ...]:
    paths = (directory / "depicted" / f"{stem}.png" for stem in sorted(stems))
    return tuple(path for path in paths if not path.is_file() or cv2.imread(str(path)) is None)


def prepare(source: Path, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    copy2(source / "plan.toml", directory / "plan.toml")
    copytree(source / "masks", directory / "masks", dirs_exist_ok=True)
    depth = directory / "depth"
    if not depth.exists():
        depth.symlink_to((source / "depth").resolve(strict=True))


def run(source: Path, deadline: float) -> None:
    stems = photo_stems(source)
    for seed in SEEDS:
        directory = run_directory(seed)
        missing = incomplete_outputs(directory, stems)
        if not missing:
            continue
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"out of time with {len(missing)} photos missing in {directory}")
        prepare(source, directory)
        for path in missing:
            path.unlink(missing_ok=True)
        print("Rendering", directory, flush=True)
        subprocess.run([sys.executable, "-m", "cli.main", "transform", "depict", "data/input", str(directory)],
                       env=os.environ | environment(seed), check=True, timeout=remaining)
        if incomplete_outputs(directory, stems):
            raise RuntimeError(f"incomplete render: {directory}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--minutes", type=int, default=RENDER_MINUTES)
    args = parser.parse_args()
    run(args.source, time.monotonic() + args.minutes * 60)


if __name__ == "__main__":
    main()
