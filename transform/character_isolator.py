from __future__ import annotations

import numpy

from sharedkernel.logger import get_logger
from transform.person_compositor import largest_component_only
from transform.person_eraser import dilated
from transform.person_models import PersonInstance

LOGGER = get_logger("transform.character_isolator")

_ALPHA_CHANNEL = 3


def _restricted_to(character: numpy.ndarray, reachable: numpy.ndarray) -> numpy.ndarray:
    kept = character.copy()
    kept[:, :, _ALPHA_CHANNEL] = numpy.where(reachable, character[:, :, _ALPHA_CHANNEL], 0)
    return kept


def isolated_figure(character: numpy.ndarray, figures: tuple[PersonInstance, ...],
                    figure_reach_ratio: float) -> numpy.ndarray:
    if not figures:
        LOGGER.warning("no figure segmented on the render, keeping the largest alpha component")
        return largest_component_only(character)
    within_reach = dilated(figures[0].mask, figure_reach_ratio).astype(bool)
    restricted = largest_component_only(_restricted_to(character, within_reach))
    if not (restricted[:, :, _ALPHA_CHANNEL] > 0).any():
        LOGGER.warning("the segmented figure missed the cut-out, keeping the largest alpha component")
        return largest_component_only(character)
    return restricted
