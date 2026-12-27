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
from transform.second_clear import cleared_again, flat_grey_residue
from transform.transform_config import DepthPaintingConfig, RenderingConfig

with patch.dict(sys.modules, {name: MagicMock() for name in (
        "rembg", "diffusers", "diffusers.pipelines.qwenimage.pipeline_qwenimage_controlnet",
        "transform.head_locator", "transform.person_detector")}):
    import transform.staged_transform as staged

_PROVIDER = ConfigProvider({}, Path("config.toml"))
_DEPTH = DepthPaintingConfig.from_config_provider(_PROVIDER)
_RENDERING = RenderingConfig.from_config_provider(_PROVIDER)
_SHAPE = (160, 160)


_TASK = PaintingTask("photo", 0, "slug", BoundingBox(30, 30, 130, 130), "", "", "person", None)


class _RecordingInpainter:
    def __init__(self, *fills: int) -> None:
        self._fills = fills
        self.holes: list[numpy.ndarray] = []

    def inpainted(self, photo: numpy.ndarray, hole: numpy.ndarray) -> numpy.ndarray:
        fill = self._fills[min(len(self.holes), len(self._fills) - 1)]
        self.holes.append(hole.copy())
        filled = photo.copy()
        filled[hole > 0] = fill
        return filled


def _textured_photo() -> numpy.ndarray:
    generator = numpy.random.default_rng(7)
    return generator.integers(0, 256, size=(*_SHAPE, 3), dtype=numpy.uint8)


def _with_grey_blob(photo: numpy.ndarray, top: int, left: int, size: int) -> numpy.ndarray:
    smeared = photo.copy()
    smeared[top:top + size, left:left + size] = 80
    return smeared


def _area(top: int, left: int, bottom: int, right: int) -> numpy.ndarray:
    area = numpy.zeros(_SHAPE, dtype=numpy.uint8)
    area[top:bottom, left:right] = 1
    return area


class TestFlatGreyResidue(unittest.TestCase):

    def test_a_flat_grey_blob_inside_the_cleared_area_is_found(self) -> None:
        cleared = _with_grey_blob(_textured_photo(), 40, 40, 60)
        residue = flat_grey_residue(cleared, _area(20, 20, 140, 140), _DEPTH)
        self.assertTrue(residue[70, 70])

    def test_the_residue_stays_inside_the_cleared_area(self) -> None:
        cleared = _with_grey_blob(_textured_photo(), 40, 40, 60)
        area = _area(20, 20, 140, 140)
        residue = flat_grey_residue(cleared, area, _DEPTH)
        self.assertFalse(residue[area == 0].any())

    def test_a_flat_grey_blob_outside_the_cleared_area_is_ignored(self) -> None:
        cleared = _with_grey_blob(_textured_photo(), 0, 0, 60)
        residue = flat_grey_residue(cleared, _area(90, 90, 160, 160), _DEPTH)
        self.assertFalse(residue.any())

    def test_a_textured_area_is_ignored(self) -> None:
        residue = flat_grey_residue(_textured_photo(), _area(0, 0, 160, 160), _DEPTH)
        self.assertFalse(residue.any())

    def test_a_flat_coloured_blob_is_ignored(self) -> None:
        cleared = _textured_photo()
        cleared[40:100, 40:100] = (30, 140, 60)
        residue = flat_grey_residue(cleared, _area(20, 20, 140, 140), _DEPTH)
        self.assertFalse(residue.any())

    def test_a_blob_smaller_than_the_minimum_area_is_ignored(self) -> None:
        cleared = _with_grey_blob(_textured_photo(), 40, 40, 20)
        residue = flat_grey_residue(cleared, _area(20, 20, 140, 140), _DEPTH)
        self.assertFalse(residue.any())


class TestClearedAgain(unittest.TestCase):

    def test_without_residue_the_cleared_photo_is_returned_untouched(self) -> None:
        cleared = _textured_photo()
        inpainter = _RecordingInpainter(200)
        result = cleared_again(inpainter, cleared, numpy.zeros(_SHAPE, dtype=bool), _RENDERING)
        self.assertIs(cleared, result)
        self.assertEqual([], inpainter.holes)

    def test_lama_gets_only_the_residue_as_its_hole(self) -> None:
        cleared = _with_grey_blob(_textured_photo(), 40, 40, 60)
        residue = flat_grey_residue(cleared, _area(20, 20, 140, 140), _DEPTH)
        inpainter = _RecordingInpainter(200)
        cleared_again(inpainter, cleared, residue, _RENDERING)
        numpy.testing.assert_array_equal(residue, inpainter.holes[0] > 0)

    def test_the_residue_is_replaced_with_the_second_fill(self) -> None:
        cleared = _with_grey_blob(_textured_photo(), 40, 40, 60)
        residue = flat_grey_residue(cleared, _area(20, 20, 140, 140), _DEPTH)
        result = cleared_again(_RecordingInpainter(200), cleared, residue, _RENDERING)
        self.assertNotEqual(80, int(result[70, 70].mean()))

    def test_far_from_the_residue_the_photo_is_unchanged(self) -> None:
        cleared = _with_grey_blob(_textured_photo(), 40, 40, 60)
        residue = flat_grey_residue(cleared, _area(20, 20, 140, 140), _DEPTH)
        result = cleared_again(_RecordingInpainter(200), cleared, residue, _RENDERING)
        numpy.testing.assert_array_equal(cleared[140:, 140:], result[140:, 140:])


class TestClearedPhoto(unittest.TestCase):

    def setUp(self) -> None:
        self.photo = _textured_photo()
        self.silhouette = numpy.zeros(_SHAPE, dtype=bool)
        self.silhouette[_TASK.box.top:_TASK.box.bottom, _TASK.box.left:_TASK.box.right] = True

    def _cleared(self, inpainter: _RecordingInpainter, depth: DepthPaintingConfig) -> numpy.ndarray:
        with patch.object(staged, "_silhouette", return_value=self.silhouette):
            return staged._cleared_photo(inpainter, self.photo, (_TASK,), Path("."), _RENDERING, depth)

    def test_switched_off_lama_runs_once_and_the_grey_fill_stays(self) -> None:
        once, twice = _RecordingInpainter(80), _RecordingInpainter(80, 200)
        cleared = self._cleared(once, _DEPTH)
        self.assertEqual(1, len(once.holes))
        self.assertEqual(80, int(cleared[80, 80].mean()))
        self.assertEqual(cleared.tobytes(), self._cleared(twice, _DEPTH).tobytes())

    def test_switched_on_the_grey_fill_is_cleared_a_second_time(self) -> None:
        inpainter = _RecordingInpainter(80, 200)
        cleared = self._cleared(inpainter, dataclasses.replace(_DEPTH, second_clear=True))
        self.assertEqual(2, len(inpainter.holes))
        self.assertFalse((inpainter.holes[1] > inpainter.holes[0]).any())
        self.assertEqual(200, int(cleared[80, 80].mean()))


class TestSecondClearConfig(unittest.TestCase):

    def test_the_second_clear_switch_is_off_by_default(self) -> None:
        self.assertFalse(_DEPTH.second_clear)

    def test_the_committed_config_keeps_both_switches_off(self) -> None:
        committed = DepthPaintingConfig.from_config_provider(ConfigProvider.from_file(Path("config/config.toml")))
        self.assertFalse(committed.second_clear)
        self.assertFalse(committed.head_area_mask)

    def test_an_even_residue_window_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            dataclasses.replace(_DEPTH, residue_window_pixels=8)


if __name__ == "__main__":
    unittest.main()
