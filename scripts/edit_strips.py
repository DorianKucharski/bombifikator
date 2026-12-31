from __future__ import annotations

import argparse
import random
from pathlib import Path

import tomli_w

from scripts.combined_strips import strip
from scripts.run_edit_probe import ROOT, SEEDS, run_directory

BASELINE = Path("data/output/cleanup_v2")
EDIT_NAME = "edit"
BASELINE_NAME = "cleanup_v2"


def blind_pairs(originals: dict[str, Path], baseline: Path, shuffle_seed: int,
                destination: Path) -> dict[str, dict[str, str]]:
    shuffler = random.Random(shuffle_seed)
    key: dict[str, dict[str, str]] = {}
    for seed in SEEDS:
        for edited in sorted((run_directory(seed) / "depicted").glob("*.png")):
            versions = [(EDIT_NAME, edited), (BASELINE_NAME, baseline / f"s{seed}" / "depicted" / edited.name)]
            shuffler.shuffle(versions)
            name = f"{len(key) + 1:02d}.jpg"
            strip(originals[edited.stem], versions[0][1], versions[1][1], destination / "blind" / name)
            key[name] = {"photo": edited.stem, "seed": str(seed), "A": versions[0][0], "B": versions[1][0]}
    if not key:
        raise ValueError(f"no edited photos in {ROOT}")
    return key


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--shuffle-seed", type=int, required=True)
    args = parser.parse_args()
    originals = {path.stem: path for path in Path("data/input").iterdir() if path.is_file()}
    key = blind_pairs(originals, args.baseline, args.shuffle_seed, ROOT)
    (ROOT / "key").mkdir(parents=True, exist_ok=True)
    with (ROOT / "key" / "key.toml").open("wb") as handle:
        tomli_w.dump(key, handle)


if __name__ == "__main__":
    main()
