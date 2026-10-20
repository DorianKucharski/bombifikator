from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from sharedkernel.utils.geometry import BoundingBox
from transform.painting_plan import PaintingTask, read_plan, write_plan

_TASKS = (
    PaintingTask(photo_stem="party", person_index=0, slug="tytus-bomba", box=BoundingBox(10, 20, 110, 220), prompt="klombu, stoi",
                 scene_prompt="klombu, stoi w scenie",
                 depth_prompt="klombu, stoi na zdjęciu", head=BoundingBox(40, 20, 80, 70)),
    PaintingTask(photo_stem="party", person_index=1, slug="chorazy-torpeda", box=BoundingBox(0, 0, 40, 90), prompt="klombu, siedzi",
                 scene_prompt="klombu, siedzi w scenie",
                 depth_prompt="klombu, siedzi na zdjęciu"),
)


class TestPaintingPlan(unittest.TestCase):

    def setUp(self) -> None:
        self._directory = tempfile.TemporaryDirectory()

    def tearDown(self) -> None:
        self._directory.cleanup()

    def _plan_path(self) -> Path:
        return Path(self._directory.name) / "plan.toml"

    def test_a_written_plan_reads_back_unchanged(self) -> None:
        write_plan(self._plan_path(), _TASKS)
        self.assertEqual(_TASKS, read_plan(self._plan_path()))

    def test_an_empty_plan_reads_back_empty(self) -> None:
        write_plan(self._plan_path(), ())
        self.assertEqual((), read_plan(self._plan_path()))

    def test_a_missing_plan_names_the_stage_that_writes_it(self) -> None:
        with self.assertRaises(ValueError) as raised:
            read_plan(self._plan_path())
        self.assertIn("transform encode", str(raised.exception))


if __name__ == "__main__":
    unittest.main()
