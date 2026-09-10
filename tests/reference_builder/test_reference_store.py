from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy

from reference_builder.reference_models import ReferenceCard
from reference_builder.reference_store import ReferenceStore


def _card(slug: str) -> ReferenceCard:
    return ReferenceCard(slug=slug, crop_ids=("crop-1",), cluster_ids=(1,))


def _images(count: int) -> tuple[numpy.ndarray, ...]:
    return tuple(numpy.full((8, 8, 4), value, dtype=numpy.uint8) for value in range(count))


class TestReferenceStore(unittest.TestCase):

    def setUp(self) -> None:
        self._directory = tempfile.TemporaryDirectory()
        self._store = ReferenceStore(Path(self._directory.name))

    def tearDown(self) -> None:
        self._directory.cleanup()

    def test_a_shorter_rebuild_leaves_no_reference_behind(self) -> None:
        self._store.save_references(_card("torpeda"), _images(5))
        self._store.save_references(_card("torpeda"), _images(2))
        self.assertEqual(2, len(list(self._store.character_dir("torpeda").glob("*.png"))))

    def test_every_saved_image_gets_a_file(self) -> None:
        file_names = self._store.save_references(_card("torpeda"), _images(3))
        self.assertEqual(("00.png", "01.png", "02.png"), file_names)


if __name__ == "__main__":
    unittest.main()
