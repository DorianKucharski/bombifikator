from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy

from sharedkernel.config_provider import ConfigProvider
from transform.background_fill import hole_to_fill, with_residue_relaid
from transform.transform_config import RenderingConfig

_RESIDUE_CONFIG = """
[transform.rendering]
plate_feather_pixels = 1
"""


class _FlatInpainter:
    def __init__(self, fill: int) -> None:
        self._fill = fill

    def inpainted(self, photo: numpy.ndarray, hole: numpy.ndarray) -> numpy.ndarray:
        filled = photo.copy()
        filled[hole.astype(bool)] = self._fill
        return filled


class TestHoleToFill(unittest.TestCase):

    def test_hole_grows_around_the_residual(self) -> None:
        residual = numpy.zeros((50, 50), dtype=bool)
        residual[20:30, 20:30] = True
        hole = hole_to_fill(residual, numpy.zeros_like(residual), grow_pixels=3)
        self.assertTrue(hole[18, 25])
        self.assertGreater(hole.sum(), residual.sum())

    def test_hole_never_covers_a_character(self) -> None:
        residual = numpy.zeros((50, 50), dtype=bool)
        residual[20:30, 20:30] = True
        covered = numpy.zeros_like(residual)
        covered[30:40, 20:30] = True
        self.assertFalse((hole_to_fill(residual, covered, grow_pixels=3) & covered).any())


class TestResidueRelaid(unittest.TestCase):

    def setUp(self) -> None:
        self._directory = tempfile.TemporaryDirectory()
        config_path = Path(self._directory.name) / "config.toml"
        config_path.write_text(_RESIDUE_CONFIG, encoding="utf-8")
        self._rendering = RenderingConfig.from_config_provider(ConfigProvider.from_file(config_path))

    def tearDown(self) -> None:
        self._directory.cleanup()

    def test_only_the_residue_is_inpainted_again(self) -> None:
        plate = numpy.full((60, 60, 3), 10, dtype=numpy.uint8)
        hole = numpy.zeros((60, 60), dtype=bool)
        hole[20:40, 20:40] = True
        relaid = with_residue_relaid(_FlatInpainter(200), plate, hole, self._rendering)
        self.assertEqual((10, 200), (int(relaid[5, 5, 0]), int(relaid[30, 30, 0])))

    def test_plate_without_residue_is_untouched(self) -> None:
        plate = numpy.full((60, 60, 3), 10, dtype=numpy.uint8)
        relaid = with_residue_relaid(_FlatInpainter(200), plate, numpy.zeros((60, 60), dtype=bool), self._rendering)
        self.assertIs(plate, relaid)


if __name__ == "__main__":
    unittest.main()
