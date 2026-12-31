from __future__ import annotations

import os
import tomllib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy

from scripts import edit_strips
from scripts import run_edit_probe as probe
from sharedkernel.config_provider import ConfigProvider
from sharedkernel.utils.geometry import BoundingBox
from transform.painting_plan import PaintingTask, write_plan
from transform.transform_config import DepthPaintingConfig, EditPaintingConfig, RenderingConfig


class EditProbeTest(unittest.TestCase):
    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "source"
        (self.source / "masks").mkdir(parents=True)
        (self.source / "depth").mkdir()
        tasks = tuple(PaintingTask(stem, index, "slug", BoundingBox(0, 0, 10, 10), "", "", "")
                      for index, stem in enumerate(("bar", "car", "bar")))
        write_plan(self.source / "plan.toml", tasks)
        self.enterContext(patch.object(probe, "ROOT", self.root / "probe"))

    def test_environment_turns_on_only_the_edit_path_with_the_seed(self) -> None:
        with patch.dict(os.environ, probe.environment(7)):
            provider = ConfigProvider.from_file(Path("config/config.toml"))
            self.assertTrue(EditPaintingConfig.from_config_provider(provider).enabled)
            self.assertEqual(7, RenderingConfig.from_config_provider(provider).seed)
            depth = DepthPaintingConfig.from_config_provider(provider)
        self.assertEqual("farthest_first", depth.paint_order)
        self.assertFalse(depth.rounded_headroom or depth.head_area_mask or depth.two_pass_close_up)

    def test_finished_seeds_are_skipped_and_missing_ones_render_into_their_own_folder(self) -> None:
        finished = probe.run_directory(42) / "depicted"
        finished.mkdir(parents=True)
        for stem in ("bar", "car"):
            cv2.imwrite(str(finished / f"{stem}.png"), numpy.zeros((4, 4, 3), numpy.uint8))
        with patch.object(probe.subprocess, "run") as run, patch.object(probe, "incomplete_outputs",
                                                                         side_effect=[(), (Path("x"),), ()]):
            probe.run(self.source, deadline=float("inf"))
        command = run.call_args.args[0]
        self.assertEqual(str(probe.run_directory(7)), command[-1])
        self.assertEqual("true", run.call_args.kwargs["env"]["BOMBIFIKATOR_TRANSFORM_EDIT_PAINTING_ENABLED"])
        self.assertTrue((probe.run_directory(7) / "plan.toml").is_file())
        self.assertTrue((probe.run_directory(7) / "depth").is_symlink())

    def test_incomplete_outputs_lists_each_photo_of_the_plan_once(self) -> None:
        missing = probe.incomplete_outputs(self.root / "nowhere", probe.photo_stems(self.source))
        self.assertEqual(["bar.png", "car.png"], [path.name for path in missing])

    def test_blind_pairs_hide_the_side_and_the_key_reveals_it(self) -> None:
        originals, baseline = {}, self.root / "baseline"
        for seed in probe.SEEDS:
            edited = probe.run_directory(seed) / "depicted"
            edited.mkdir(parents=True)
            (baseline / f"s{seed}" / "depicted").mkdir(parents=True)
            for stem in ("bar", "car"):
                cv2.imwrite(str(edited / f"{stem}.png"), numpy.full((4, 4, 3), 200, numpy.uint8))
                cv2.imwrite(str(baseline / f"s{seed}" / "depicted" / f"{stem}.png"),
                            numpy.full((4, 4, 3), 20, numpy.uint8))
                originals[stem] = self.root / f"{stem}.png"
                cv2.imwrite(str(originals[stem]), numpy.full((4, 4, 3), 100, numpy.uint8))
        key = edit_strips.blind_pairs(originals, baseline, 3, self.root / "out")
        self.assertEqual(4, len(key))
        self.assertEqual(key, edit_strips.blind_pairs(originals, baseline, 3, self.root / "again"))
        for name, entry in key.items():
            strip = cv2.imread(str(self.root / "out" / "blind" / name))
            edited_on_left = strip[0, 5, 0] > 150
            self.assertEqual("edit" if edited_on_left else "cleanup_v2", entry["A"])
            self.assertEqual({"edit", "cleanup_v2"}, {entry["A"], entry["B"]})
        self.assertEqual({"42", "7"}, {entry["seed"] for entry in key.values()})

    def test_strips_without_renders_fail(self) -> None:
        with self.assertRaises(ValueError):
            edit_strips.blind_pairs({}, self.root, 1, self.root / "out")

    def test_key_written_by_main_is_valid_toml(self) -> None:
        key = {"01.jpg": {"photo": "bar", "seed": "42", "A": "edit", "B": "cleanup_v2"}}
        with patch.object(edit_strips, "blind_pairs", return_value=key), patch.object(edit_strips, "ROOT",
                                                                                      self.root / "probe"), \
                patch("sys.argv", ["edit_strips", "--shuffle-seed", "5"]), \
                patch.object(edit_strips.Path, "iterdir", return_value=iter(())):
            edit_strips.main()
        with (self.root / "probe" / "key" / "key.toml").open("rb") as handle:
            self.assertEqual(key, tomllib.load(handle))


if __name__ == "__main__":
    unittest.main()
