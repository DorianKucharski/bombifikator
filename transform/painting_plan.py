from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import tomli_w

from sharedkernel.utils.geometry import BoundingBox
from sharedkernel.utils.paths import ensure_directory


@dataclass(frozen=True)
class PaintingTask:
    photo_stem: str
    person_index: int
    slug: str
    box: BoundingBox
    prompt: str
    scene_prompt: str
    depth_prompt: str
    head: BoundingBox | None = None


def _corners(box: BoundingBox) -> list[int]:
    return [box.left, box.top, box.right, box.bottom]


def _box(corners: list[int]) -> BoundingBox:
    left, top, right, bottom = corners
    return BoundingBox(left=left, top=top, right=right, bottom=bottom)


def _to_document(task: PaintingTask) -> dict[str, Any]:
    head = {"head": _corners(task.head)} if task.head is not None else {}
    return {
        "photo_stem": task.photo_stem,
        "person_index": task.person_index,
        "slug": task.slug,
        "box": _corners(task.box),
        "prompt": task.prompt,
        "scene_prompt": task.scene_prompt,
        "depth_prompt": task.depth_prompt,
        **head,
    }


def _to_task(document: dict[str, Any]) -> PaintingTask:
    return PaintingTask(
            photo_stem=document["photo_stem"],
            person_index=document["person_index"],
            slug=document["slug"],
            box=_box(document["box"]),
            prompt=document["prompt"],
            scene_prompt=document["scene_prompt"],
            depth_prompt=document["depth_prompt"],
            head=_box(document["head"]) if "head" in document else None,
    )


def write_plan(plan_path: Path, tasks: tuple[PaintingTask, ...]) -> Path:
    ensure_directory(plan_path.parent)
    with plan_path.open("wb") as handle:
        tomli_w.dump({"task_count": len(tasks), "tasks": [_to_document(task) for task in tasks]}, handle)
    return plan_path


def read_plan(plan_path: Path) -> tuple[PaintingTask, ...]:
    if not plan_path.is_file():
        raise ValueError(f"missing painting plan {plan_path}: run 'transform encode' first")
    with plan_path.open("rb") as handle:
        return tuple(_to_task(document) for document in tomllib.load(handle)["tasks"])
