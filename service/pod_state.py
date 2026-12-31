from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any


class PodPhase(StrEnum):
    ASLEEP = "asleep"
    WAITING_FOR_GPU = "waiting_for_gpu"
    LOADING = "loading"
    READY = "ready"
    WORKING = "working"


@dataclass(frozen=True)
class PodReport:
    phase: PodPhase
    changed_at: float
    step: int = 0
    steps: int = 0

    @classmethod
    def from_dict(cls, fields: dict[str, Any]) -> "PodReport":
        return cls(**{**fields, "phase": PodPhase(fields["phase"])})

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PodStatus:
    phase: PodPhase
    since: float | None = None
    step: int = 0
    steps: int = 0
    sleeps_at: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _is_leftover_of_previous_pod(report: PodReport | None) -> bool:
    return report is None or report.phase is PodPhase.ASLEEP


def observed_status(report: PodReport | None, running_containers: int, waiting_photos: int,
                    idle_seconds_before_sleep: int) -> PodStatus:
    if running_containers == 0:
        return PodStatus(PodPhase.WAITING_FOR_GPU if waiting_photos > 0 else PodPhase.ASLEEP)
    if _is_leftover_of_previous_pod(report):
        return PodStatus(PodPhase.WAITING_FOR_GPU)
    is_idle = report.phase is PodPhase.READY and waiting_photos == 0
    return PodStatus(
            phase=report.phase,
            since=report.changed_at,
            step=report.step,
            steps=report.steps,
            sleeps_at=report.changed_at + idle_seconds_before_sleep if is_idle else None,
    )
