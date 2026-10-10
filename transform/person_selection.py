from __future__ import annotations

from dataclasses import dataclass

import numpy

from sharedkernel.utils.geometry import BoundingBox


@dataclass(frozen=True)
class DetectedPerson:
    box: BoundingBox
    mask: numpy.ndarray
    confidence: float

    @property
    def pixel_area(self) -> int:
        return int(self.mask.sum())


def _box_of(mask: numpy.ndarray) -> BoundingBox:
    rows, columns = numpy.nonzero(mask)
    return BoundingBox(left=int(columns.min()), top=int(rows.min()), right=int(columns.max()) + 1,
                       bottom=int(rows.max()) + 1)


def _containing_candidate(person: DetectedPerson, candidates: tuple[DetectedPerson, ...], containment: float,
                          max_growth: float) -> DetectedPerson | None:
    containing = tuple(
            candidate for candidate in candidates
            if person.pixel_area < candidate.pixel_area <= person.pixel_area * max_growth
            and (candidate.mask & person.mask).sum() >= containment * person.pixel_area
    )
    return max(containing, key=lambda candidate: candidate.pixel_area, default=None)


def completed(people: tuple[DetectedPerson, ...], candidates: tuple[DetectedPerson, ...], containment: float,
              max_growth: float) -> tuple[DetectedPerson, ...]:
    completed_people = []
    for index, person in enumerate(people):
        candidate = _containing_candidate(person, candidates, containment, max_growth)
        if candidate is None:
            completed_people.append(person)
            continue
        others = numpy.zeros_like(person.mask)
        for other_index, other in enumerate(people):
            if other_index != index:
                others |= other.mask
        mask = person.mask | (candidate.mask & ~others)
        completed_people.append(DetectedPerson(box=_box_of(mask), mask=mask, confidence=person.confidence))
    return tuple(completed_people)


def nearness(people: tuple[DetectedPerson, ...], disparity: numpy.ndarray) -> tuple[float, ...]:
    medians = tuple(float(numpy.median(disparity[person.mask])) for person in people)
    nearest = max(medians, default=0.0)
    return tuple(median / nearest if nearest > 0 else 1.0 for median in medians)


def in_foreground(people: tuple[DetectedPerson, ...], closeness: tuple[float, ...], height_ratio: float,
                  area_ratio: float, depth_ratio: float) -> tuple[DetectedPerson, ...]:
    if not people:
        return people
    tallest = max(person.box.height for person in people)
    largest = max(person.pixel_area for person in people)
    return tuple(
            person for person, near in zip(people, closeness)
            if near >= depth_ratio or person.box.height >= height_ratio * tallest
            or person.pixel_area >= area_ratio * largest
    )
