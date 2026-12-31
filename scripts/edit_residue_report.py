from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy

from scripts.edit_residue import Counts, Thresholds, residue, zones
from scripts.run_edit_probe import SEEDS
from sharedkernel.config_provider import ConfigProvider
from transform.depth_painting import found_head, owned_by_nearer, paint_mask
from transform.painting_plan import PaintingTask, read_plan
from transform.scene_inpainting import grown_around, inpaint_window
from transform.transform_config import DepthPaintingConfig, EditPaintingConfig


@dataclass(frozen=True)
class Probe:
    depth: DepthPaintingConfig
    edit: EditPaintingConfig
    limits: Thresholds

    @classmethod
    def from_config_provider(cls, provider: ConfigProvider, thresholds: ConfigProvider) -> Probe:
        return cls(DepthPaintingConfig.from_config_provider(provider), EditPaintingConfig.from_config_provider(provider),
                   Thresholds.from_config_provider(thresholds))


@dataclass(frozen=True)
class Measurement:
    method: str
    seed: int
    task: PaintingTask
    fill: float
    size: float
    counts: dict[str, Counts]

    def groups(self, limits: Thresholds) -> tuple[str, ...]:
        return ("total", f"s{self.seed}", self.task.photo_stem, self.task.slug,
                "high_fill" if self.fill >= limits.fill_split else "low_fill",
                "large" if self.size >= limits.size_split else "small")

    def record(self) -> dict[str, object]:
        return {"method": self.method, "seed": self.seed, "photo": self.task.photo_stem,
                "person": self.task.person_index, "character": self.task.slug,
                "window_fill": self.fill, "photo_share": self.size,
                "zones": {name: count.rates() for name, count in self.counts.items()}}


def _read(path: Path, mode: int = cv2.IMREAD_COLOR) -> numpy.ndarray:
    image = cv2.imread(str(path), mode)
    if image is None:
        raise ValueError(f"Cannot read {path}")
    return image


def _people(source: Path, tasks: tuple[PaintingTask, ...], shape: tuple[int, ...]
            ) -> Iterator[tuple[PaintingTask, numpy.ndarray]]:
    stem = tasks[0].photo_stem
    depth = numpy.load(source / "depth" / f"{stem}.npy").astype(numpy.float32)
    masks = []
    for task in tasks:
        path = source / "masks" / f"{stem}_person{task.person_index}.png"
        mask = _read(path, cv2.IMREAD_GRAYSCALE) > 0
        if mask.shape != shape or depth.shape != shape or not mask.any():
            raise ValueError(f"Invalid mask or disparity for {path}")
        masks.append((task, mask))
    ordered = sorted(masks, key=lambda pair: float(numpy.median(depth[pair[1]])))
    owned = owned_by_nearer(tuple(mask for _, mask in ordered))
    return zip((task for task, _ in ordered), owned, strict=True)


def _photo(data: Path, tasks: tuple[PaintingTask, ...], probe: Probe) -> Iterator[Measurement]:
    output = data / "output"
    stem = tasks[0].photo_stem
    original = _read(data / "input" / f"{stem}.jpg")
    runs = {"edit": output / "edit_probe" / "edit", "cleanup_v2": output / "cleanup_v2"}
    maps = {(method, seed): residue(original, _read(root / f"s{seed}" / "depicted" / f"{stem}.png"), probe.limits)
            for method, root in runs.items() for seed in SEEDS}
    for task, person in _people(output / "overlap_new_s42", tasks, original.shape[:2]):
        head = found_head(task.box, task.head, probe.depth)
        mask = paint_mask(person, task.box, head, probe.depth, task.slug) > 0
        area = grown_around(mask, task.box, probe.edit.area_growth_ratio) > 0
        window = inpaint_window(task.box, original.shape, probe.edit.context_ratio, probe.edit.render_pixels)
        region = window.region
        fill = float(person[region.top:region.bottom, region.left:region.right].mean())
        regions = zones(mask, area, head, window, probe.depth.feather_pixels // 2)
        regions["person"] = person
        regions["padding"] = mask & ~person
        for (method, seed), pixels in maps.items():
            counts = {name: pixels.within(zone) for name, zone in regions.items()}
            yield Measurement(method, seed, task, fill, float(person.mean()), counts)


def _summary(rows: list[Measurement]) -> dict[str, object]:
    result = {}
    for zone in rows[0].counts:
        counts = [row.counts[zone] for row in rows]
        total = Counts(sum(c.pixels for c in counts), sum(c.survived for c in counts), sum(c.flat for c in counts))
        result[zone] = total.rates()
    return {"observations": len(rows), "zones": result}


def report(data: Path, probe: Probe) -> dict[str, object]:
    tasks = read_plan(data / "output" / "overlap_new_s42" / "plan.toml")
    if not tasks:
        raise ValueError("Empty painting plan")
    rows = [row for stem in sorted({task.photo_stem for task in tasks})
            for row in _photo(data, tuple(task for task in tasks if task.photo_stem == stem), probe)]
    groups: dict[str, list[Measurement]] = {}
    for row in rows:
        for group in row.groups(probe.limits):
            groups.setdefault(f"{row.method}/{group}", []).append(row)
    return {"thresholds": asdict(probe.limits), "area_growth_ratio": probe.edit.area_growth_ratio,
            "edge_width": probe.depth.feather_pixels // 2, "people": [row.record() for row in rows],
            "groups": {name: _summary(group) for name, group in groups.items()}}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    probe = Probe.from_config_provider(ConfigProvider.from_file(Path("config/config.toml")),
                                       ConfigProvider.from_file(Path("config/edit_residue.toml")))
    payload = json.dumps(report(args.data, probe), indent=2, allow_nan=False)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "edit_residue.json").write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
