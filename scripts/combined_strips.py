from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2

from scripts.run_combined_probe import ROOT, SEEDS, VARIANTS, Step


def strip(original: Path, baseline: Path, variant: Path, destination: Path) -> None:
    panels = []
    for path in (original, baseline, variant):
        panel = cv2.imread(str(path))
        if panel is None or (panels and panel.shape != panels[0].shape):
            raise ValueError(f"missing or incompatible panel: {path}")
        panels.append(panel)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(destination), cv2.hconcat(panels)):
        raise OSError(f"cannot save strip: {destination}")


def compare(step: Step, originals: dict[str, Path], baseline: Path, destination: Path) -> None:
    source = step.directory
    if not (source / "plan.toml").is_file():
        raise ValueError(f"missing plan in {source}")
    with TemporaryDirectory(dir=source) as temporary:
        cleaned = Path(temporary) / "cleaned"
        subprocess.run([sys.executable, "-m", "cli.main", "transform", "cleanup", str(source), str(cleaned)],
                       env=os.environ | step.environment() | {"CUDA_VISIBLE_DEVICES": ""}, check=True)
        for photo in (cleaned / "depicted").glob("*.png"):
            strip(originals[photo.stem], baseline / f"s{step.seed}" / "depicted" / photo.name,
                  photo, destination / step.variant / f"{photo.stem}_s{step.seed}.jpg")


def main() -> None:
    originals = {path.stem: path for path in Path("data/input").iterdir() if path.is_file()}
    found = False
    for variant in VARIANTS:
        for seed in SEEDS:
            step = Step(variant, seed, ())
            if any((step.directory / "depicted").glob("*.png")):
                compare(step, originals, Path("data/output/cleanup_v2"), ROOT / "compare")
                found = True
    if not found:
        raise ValueError(f"no renders in {ROOT}")


if __name__ == "__main__":
    main()
