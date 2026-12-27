from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from shutil import copytree

import cv2

from sharedkernel.config_provider import ConfigProvider
from sharedkernel.env_file import load_env_file
from transform.character_prompt import CloseUpRule
from transform.painting_plan import PaintingTask, read_plan, write_plan
from transform.transform_config import DepthPaintingConfig, RenderingConfig

ROOT = Path("data/output/combined_probe")
SEEDS = (42, 7)
VARIANTS = ("head_area", "second_clear", "two_pass", "combined")
RENDER_MINUTES = 420
COMBINED_MINUTES = 150


@dataclass(frozen=True)
class Step:
    variant: str
    seed: int
    tasks: tuple[PaintingTask, ...]

    @property
    def directory(self) -> Path:
        return ROOT / self.variant / f"s{self.seed}"

    def environment(self) -> dict[str, str]:
        return {
            "BOMBIFIKATOR_TRANSFORM_RENDERING_SEED": str(self.seed),
            "BOMBIFIKATOR_TRANSFORM_DEPTH_PAINTING_HEAD_AREA_MASK": str(self.variant in ("head_area", "combined")),
            "BOMBIFIKATOR_TRANSFORM_DEPTH_PAINTING_SECOND_CLEAR": str(self.variant in ("second_clear", "combined")),
            "BOMBIFIKATOR_TRANSFORM_DEPTH_PAINTING_TWO_PASS_CLOSE_UP": str(self.variant in ("two_pass", "combined")),
            "BOMBIFIKATOR_TRANSFORM_CLEANUP_DURING_DEPICT": "false",
        }


def steps(source: Path, bar_prefix: str, include_combined: bool) -> tuple[Step, ...]:
    provider = ConfigProvider.from_file(Path("config/config.toml"))
    rendering = RenderingConfig.from_config_provider(provider)
    depth = DepthPaintingConfig.from_config_provider(provider)
    rule = CloseUpRule(rendering.whole_figure_min_aspect, depth.close_up_area_ratio, depth.close_up_head_ratio)
    tasks = read_plan(source / "plan.toml")
    photos = {task.photo_stem for task in tasks}
    bar = {stem for stem in photos if stem.startswith(bar_prefix)}
    if len(photos) != 7 or len(bar) != 1:
        raise ValueError("expected seven photos and a unique bar prefix")
    close = set()
    for task in tasks:
        mask = source / "masks" / f"{task.photo_stem}_person{task.person_index}.png"
        silhouette = cv2.imread(str(mask), cv2.IMREAD_GRAYSCALE)
        if silhouette is None:
            raise ValueError(f"missing mask: {mask}")
        if rule.applies(task.box, task.head, silhouette.shape):
            close.add(task.photo_stem)
    if not close:
        raise ValueError("no close-ups in plan")
    selections = {"head_area": photos, "second_clear": bar, "two_pass": close, "combined": photos}
    return tuple(Step(variant, seed, tuple(task for task in tasks if task.photo_stem in selections[variant]))
                 for variant in VARIANTS if variant != "combined" or include_combined for seed in SEEDS)


def incomplete_outputs(step: Step) -> tuple[Path, ...]:
    paths = (step.directory / folder / f"{stem}.png"
             for stem in {task.photo_stem for task in step.tasks} for folder in ("cleared", "depicted"))
    return tuple(path for path in paths if not path.is_file() or cv2.imread(str(path)) is None)


def prepare(source: Path, step: Step) -> None:
    out = step.directory
    out.mkdir(parents=True, exist_ok=True)
    write_plan(out / "plan.toml", step.tasks)
    copytree(source / "masks", out / "masks", dirs_exist_ok=True)
    for name in ("prompts.pt", "depth"):
        target = out / name
        if not target.exists():
            target.symlink_to((source / name).resolve(strict=True))


def run(source: Path, schedule: tuple[Step, ...], deadline: float) -> None:
    for step in schedule:
        missing = incomplete_outputs(step)
        if not missing:
            continue
        required = 0
        if step.variant == "combined":
            seeds_left = 2 if step.seed == SEEDS[0] else 1
            required = COMBINED_MINUTES * 60 * seeds_left / len(SEEDS)
        if deadline - time.monotonic() <= required:
            print("Insufficient time at", step.directory)
            return
        prepare(source, step)
        for path in missing:
            path.unlink(missing_ok=True)
        print("Rendering", step.directory, flush=True)
        remaining = deadline - time.monotonic()
        if remaining <= required:
            print("Insufficient time at", step.directory)
            return
        subprocess.run([sys.executable, "-m", "cli.main", "transform", "depict", "data/input", str(step.directory)],
                       env=os.environ | step.environment(), check=True, timeout=remaining)
        if incomplete_outputs(step):
            raise RuntimeError(f"incomplete render: {step.directory}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--bar-prefix", required=True)
    parser.add_argument("--minutes", type=int, default=RENDER_MINUTES)
    parser.add_argument("--combined", action="store_true")
    args = parser.parse_args()
    if not hasattr(DepthPaintingConfig, "head_area_mask") or not hasattr(DepthPaintingConfig, "second_clear"):
        parser.error("requires both depth painting switches from PR #6")
    load_env_file(Path("config/.env"))
    deadline = time.monotonic() + args.minutes * 60
    run(args.source, steps(args.source, args.bar_prefix, args.combined), deadline)


if __name__ == "__main__":
    main()
