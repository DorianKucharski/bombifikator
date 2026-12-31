from __future__ import annotations

import argparse
import os
import secrets
import subprocess
import sys
from pathlib import Path
from shutil import copy2, copytree

import tomli_w

from scripts.combined_strips import strip
from scripts.run_combined_probe import SEEDS
from transform.painting_plan import read_plan

_ROOT = Path("data/output/headgear_probe")
_INPUT = Path("data/input")
_SOURCE = Path("data/output/overlap_new_s42")
_VARIANTS = ("default", "headgear")


def _environment(seed: int, variant: str) -> dict[str, str]:
    return os.environ | {
        "BOMBIFIKATOR_TRANSFORM_RENDERING_SEED": str(seed),
        "BOMBIFIKATOR_TRANSFORM_DEPTH_PAINTING_CHARACTER_HEADGEAR_MASK": str(variant == "headgear"),
        "BOMBIFIKATOR_TRANSFORM_DEPTH_PAINTING_PAINT_ORDER": "farthest_first",
        "BOMBIFIKATOR_TRANSFORM_DEPTH_PAINTING_ROUNDED_HEADROOM": "false",
        "BOMBIFIKATOR_TRANSFORM_DEPTH_PAINTING_HEAD_AREA_MASK": "false",
        "BOMBIFIKATOR_TRANSFORM_DEPTH_PAINTING_TWO_PASS_CLOSE_UP": "false",
        "BOMBIFIKATOR_TRANSFORM_DEPTH_PAINTING_SECOND_CLEAR": "false",
        "BOMBIFIKATOR_TRANSFORM_CLEANUP_DURING_DEPICT": "false",
    }


def _run(seed: int, variant: str) -> Path:
    return _ROOT / f"{variant}_s{seed}"


def _render(seed: int, variant: str) -> None:
    out = _run(seed, variant)
    tasks = read_plan(_SOURCE / "plan.toml")
    stems = {task.photo_stem for task in tasks}
    if len(tasks) != 27 or len(stems) != 7 or stems - {path.stem for path in _INPUT.iterdir()}:
        raise ValueError("Expected the seven overlap photos and 27 people")
    out.mkdir(parents=True)
    copy2(_SOURCE / "plan.toml", out)
    copytree(_SOURCE / "masks", out / "masks")
    for name in ("prompts.pt", "depth"):
        (out / name).symlink_to((_SOURCE / name).resolve(strict=True))
    subprocess.run([sys.executable, "-m", "cli.main", "transform", "depict", str(_INPUT), str(out)],
                   env=_environment(seed, variant), check=True)


def _clean(seed: int, variant: str) -> Path:
    source = _run(seed, variant)
    out = _ROOT / "cleaned" / source.name
    subprocess.run([sys.executable, "-m", "cli.main", "transform", "cleanup", str(source), str(out)],
                   env=_environment(seed, variant) | {"CUDA_VISIBLE_DEVICES": ""}, check=True)
    return out / "depicted"


def _blind() -> None:
    originals = {path.stem: path for path in _INPUT.iterdir() if path.is_file()}
    key = {}
    for seed in SEEDS:
        panels = {variant: _clean(seed, variant) for variant in _VARIANTS}
        stems = {task.photo_stem for task in read_plan(_run(seed, "default") / "plan.toml")}
        for stem in sorted(stems):
            name = f"{stem}_s{seed}"
            a, b = secrets.SystemRandom().sample(_VARIANTS, 2)
            strip(originals[stem], panels[a] / f"{stem}.png", panels[b] / f"{stem}.png",
                  _ROOT / "blind" / f"{name}.jpg")
            key[name] = {"A": a, "B": b}
    with (_ROOT / "key.toml").open("xb") as handle:
        tomli_w.dump(key, handle)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("render", "blind"))
    if parser.parse_args().stage == "blind":
        _blind()
        return
    for seed in SEEDS:
        for variant in _VARIANTS:
            _render(seed, variant)


if __name__ == "__main__":
    main()
