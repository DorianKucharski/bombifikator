from __future__ import annotations

import argparse
import random
from pathlib import Path

import tomli_w

from scripts import run_edit_probe
from scripts.combined_strips import strip
from scripts.run_edit_probe import SEEDS, incomplete_outputs, photo_stems, run_directory

BASELINE = Path("data/output/cleanup_v2")
EDIT_NAME = "edit"
BASELINE_NAME = "cleanup_v2"


def _missing_photos(source: Path, baseline: Path, originals: dict[str, Path]) -> tuple[str, ...]:
    stems = photo_stems(source)
    unplanned = tuple(f"original {stem}" for stem in sorted(stems - originals.keys()))
    edited = tuple(str(path) for seed in SEEDS for path in incomplete_outputs(run_directory(seed), stems))
    reference = tuple(str(path) for seed in SEEDS
                      for path in incomplete_outputs(baseline / f"s{seed}", stems))
    return unplanned + edited + reference


def blind_pairs(source: Path, originals: dict[str, Path], baseline: Path, shuffle_seed: int,
                destination: Path) -> dict[str, dict[str, str]]:
    missing = _missing_photos(source, baseline, originals)
    if missing:
        raise ValueError(f"incomplete probe, missing: {', '.join(missing)}")
    shuffler = random.Random(shuffle_seed)
    key: dict[str, dict[str, str]] = {}
    for seed in SEEDS:
        for stem in sorted(photo_stems(source)):
            versions = [(EDIT_NAME, run_directory(seed) / "depicted" / f"{stem}.png"),
                        (BASELINE_NAME, baseline / f"s{seed}" / "depicted" / f"{stem}.png")]
            shuffler.shuffle(versions)
            name = f"{len(key) + 1:02d}.jpg"
            strip(originals[stem], versions[0][1], versions[1][1], destination / "blind" / name)
            key[name] = {"photo": stem, "seed": str(seed), "A": versions[0][0], "B": versions[1][0]}
    return key


def _originals(input_dir: Path) -> dict[str, Path]:
    return {path.stem: path for path in input_dir.iterdir() if path.is_file()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--shuffle-seed", type=int, required=True)
    args = parser.parse_args()
    originals = _originals(Path("data/input"))
    root = run_edit_probe.probe_root()
    key = blind_pairs(args.source, originals, args.baseline, args.shuffle_seed, root)
    (root / "key").mkdir(parents=True, exist_ok=True)
    with (root / "key" / "key.toml").open("wb") as handle:
        tomli_w.dump(key, handle)


if __name__ == "__main__":
    main()
