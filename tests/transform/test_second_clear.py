from __future__ import annotations

import dataclasses
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy

from sharedkernel.config_provider import ConfigProvider
from sharedkernel.utils.geometry import BoundingBox
from transform.painting_plan import PaintingTask
from transform.second_clear import cleared_again, flat_grey_residue, worth_clearing_again
from transform.transform_config import DepthPaintingConfig, RenderingConfig

with patch.dict(sys.modules, {name: MagicMock() for name in (
        "rembg", "diffusers", "diffusers.pipelines.qwenimage.pipeline_qwenimage_controlnet",
        "transform.head_locator", "transform.person_detector")}):
    import transform.staged_transform as staged

_PROVIDER = ConfigProvider({}, Path("config.toml"))
_DEPTH = dataclasses.replace(DepthPaintingConfig.from_config_provider(_PROVIDER), residue_context_sigma_ratio=0.3)
_RENDERING = RenderingConfig.from_config_provider(_PROVIDER)
_SHAPE = (200, 200)
_WALL = 150
_SMEAR = 90
_FILL_AREA = numpy.s_[40:160, 40:160]
_SMEAR_AREA = numpy.s_[60:110, 60:110]
_TASK = PaintingTask("photo", 0, "slug", BoundingBox(20, 20, 180, 180), "", "", "person", None)


def _flat_wall() -> numpy.ndarray:
    generator = numpy.random.default_rng(7)
    noise = generator.integers(-2, 3, size=_SHAPE, dtype=numpy.int16)
    return numpy.repeat((_WALL + noise).astype(numpy.uint8)[:, :, None], 3, axis=2)


def _textured_photo() -> numpy.ndarray:
    generator = numpy.random.default_rng(7)
    return generator.integers(0, 256, size=(*_SHAPE, 3), dtype=numpy.uint8)


def _with_smear(photo: numpy.ndarray, where: tuple[slice, slice] = _SMEAR_AREA) -> numpy.ndarray:
    smeared = photo.copy()
    smeared[where] = _SMEAR
    return smeared


def _fill_area() -> numpy.ndarray:
    area = numpy.zeros(_SHAPE, dtype=numpy.uint8)
    area[_FILL_AREA] = 1
    return area


class _RecordingInpainter:
    def __init__(self, *fills: numpy.ndarray) -> None:
        self._fills = fills
        self.holes: list[numpy.ndarray] = []

    def inpainted(self, photo: numpy.ndarray, hole: numpy.ndarray) -> numpy.ndarray:
        fill = self._fills[min(len(self.holes), len(self._fills) - 1)]
        self.holes.append(hole.copy())
        return numpy.where(hole[:, :, None] > 0, fill, photo)


class TestFlatGreyResidue(unittest.TestCase):

    def test_a_smooth_fill_matching_the_wall_is_not_residue(self) -> None:
        residue = flat_grey_residue(_flat_wall(), _fill_area(), _DEPTH)
        self.assertFalse(residue.any())

    def test_a_darker_smear_inside_a_smooth_fill_is_found(self) -> None:
        residue = flat_grey_residue(_with_smear(_flat_wall()), _fill_area(), _DEPTH)
        self.assertTrue(residue[85, 85])

    def test_the_smooth_fill_around_the_smear_is_left_alone(self) -> None:
        residue = flat_grey_residue(_with_smear(_flat_wall()), _fill_area(), _DEPTH)
        self.assertFalse(residue[145, 145])
        self.assertLess(residue.sum(), 0.4 * _fill_area().sum())

    def test_the_residue_stays_inside_the_cleared_area(self) -> None:
        area = _fill_area()
        residue = flat_grey_residue(_with_smear(_flat_wall(), numpy.s_[42:92, 42:92]), area, _DEPTH)
        self.assertTrue(residue.any())
        self.assertFalse(residue[area == 0].any())

    def test_a_smear_outside_the_cleared_area_is_ignored(self) -> None:
        residue = flat_grey_residue(_with_smear(_flat_wall(), numpy.s_[0:35, 0:35]), _fill_area(), _DEPTH)
        self.assertFalse(residue.any())

    def test_a_dark_textured_patch_is_ignored(self) -> None:
        photo = _flat_wall()
        photo[_SMEAR_AREA] = _textured_photo()[_SMEAR_AREA] // 2
        residue = flat_grey_residue(photo, _fill_area(), _DEPTH)
        self.assertFalse(residue.any())

    def test_a_dark_coloured_patch_is_ignored(self) -> None:
        photo = _flat_wall()
        photo[_SMEAR_AREA] = (20, 110, 40)
        residue = flat_grey_residue(photo, _fill_area(), _DEPTH)
        self.assertFalse(residue.any())

    def test_a_smear_smaller_than_the_minimum_area_is_ignored(self) -> None:
        residue = flat_grey_residue(_with_smear(_flat_wall(), numpy.s_[80:100, 80:100]), _fill_area(), _DEPTH)
        self.assertFalse(residue.any())


class TestWorthClearingAgain(unittest.TestCase):

    def test_an_empty_residue_is_not_worth_a_second_clear(self) -> None:
        self.assertFalse(worth_clearing_again(numpy.zeros(_SHAPE, dtype=bool), _fill_area(), _DEPTH))

    def test_a_small_residue_is_worth_a_second_clear(self) -> None:
        residue = numpy.zeros(_SHAPE, dtype=bool)
        residue[_SMEAR_AREA] = True
        self.assertTrue(worth_clearing_again(residue, _fill_area(), _DEPTH))

    def test_a_residue_covering_most_of_the_area_is_not_a_residue_pass(self) -> None:
        self.assertFalse(worth_clearing_again(_fill_area() > 0, _fill_area(), _DEPTH))


class TestClearedAgain(unittest.TestCase):

    def test_without_residue_the_cleared_photo_is_returned_untouched(self) -> None:
        cleared = _flat_wall()
        inpainter = _RecordingInpainter(_flat_wall())
        result = cleared_again(inpainter, cleared, numpy.zeros(_SHAPE, dtype=bool), _RENDERING)
        self.assertIs(cleared, result)
        self.assertEqual([], inpainter.holes)

    def test_lama_gets_only_the_residue_as_its_hole(self) -> None:
        cleared = _with_smear(_flat_wall())
        residue = flat_grey_residue(cleared, _fill_area(), _DEPTH)
        inpainter = _RecordingInpainter(_flat_wall())
        cleared_again(inpainter, cleared, residue, _RENDERING)
        numpy.testing.assert_array_equal(residue, inpainter.holes[0] > 0)

    def test_the_smear_is_replaced_with_the_second_fill(self) -> None:
        cleared = _with_smear(_flat_wall())
        residue = flat_grey_residue(cleared, _fill_area(), _DEPTH)
        result = cleared_again(_RecordingInpainter(_flat_wall()), cleared, residue, _RENDERING)
        self.assertGreater(int(result[85, 85].mean()), _WALL - 10)

    def test_far_from_the_residue_the_photo_is_unchanged(self) -> None:
        cleared = _with_smear(_flat_wall())
        residue = flat_grey_residue(cleared, _fill_area(), _DEPTH)
        result = cleared_again(_RecordingInpainter(_flat_wall()), cleared, residue, _RENDERING)
        numpy.testing.assert_array_equal(cleared[170:, 170:], result[170:, 170:])


class TestClearedPhoto(unittest.TestCase):

    def setUp(self) -> None:
        self.silhouette = numpy.zeros(_SHAPE, dtype=bool)
        self.silhouette[_TASK.box.top:_TASK.box.bottom, _TASK.box.left:_TASK.box.right] = True

    def _cleared(self, inpainter: _RecordingInpainter, depth: DepthPaintingConfig) -> numpy.ndarray:
        with patch.object(staged, "_silhouette", return_value=self.silhouette):
            return staged._cleared_photo(inpainter, _textured_photo(), (_TASK,), Path("."), _RENDERING, depth)

    def test_switched_off_lama_runs_once_and_the_smear_stays(self) -> None:
        once = _RecordingInpainter(_with_smear(_flat_wall()))
        twice = _RecordingInpainter(_with_smear(_flat_wall()), _flat_wall())
        cleared = self._cleared(once, _DEPTH)
        self.assertEqual(1, len(once.holes))
        self.assertLess(int(cleared[85, 85].mean()), _WALL - 30)
        self.assertEqual(cleared.tobytes(), self._cleared(twice, _DEPTH).tobytes())

    def test_switched_on_only_the_smear_is_cleared_a_second_time(self) -> None:
        inpainter = _RecordingInpainter(_with_smear(_flat_wall()), _flat_wall())
        cleared = self._cleared(inpainter, dataclasses.replace(_DEPTH, second_clear=True))
        self.assertEqual(2, len(inpainter.holes))
        self.assertTrue(inpainter.holes[1][85, 85])
        self.assertLess(int(inpainter.holes[1].sum()), 0.3 * int(inpainter.holes[0].sum()))
        self.assertGreater(int(cleared[85, 85].mean()), _WALL - 30)

    def test_switched_on_a_residue_over_the_whole_area_is_not_cleared_again(self) -> None:
        inpainter = _RecordingInpainter(numpy.full((*_SHAPE, 3), _SMEAR, dtype=numpy.uint8))
        self._cleared(inpainter, dataclasses.replace(_DEPTH, second_clear=True))
        self.assertEqual(1, len(inpainter.holes))


class TestSecondClearConfig(unittest.TestCase):

    def test_the_second_clear_switch_is_off_by_default(self) -> None:
        self.assertFalse(DepthPaintingConfig.from_config_provider(_PROVIDER).second_clear)

    def test_the_committed_config_keeps_both_switches_off(self) -> None:
        committed = DepthPaintingConfig.from_config_provider(ConfigProvider.from_file(Path("config/config.toml")))
        self.assertFalse(committed.second_clear)
        self.assertFalse(committed.head_area_mask)

    def test_an_even_residue_window_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            dataclasses.replace(_DEPTH, residue_window_pixels=8)

    def test_a_residue_fraction_above_one_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            dataclasses.replace(_DEPTH, residue_max_fraction=1.5)


if __name__ == "__main__":
    unittest.main()
