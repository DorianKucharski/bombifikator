from __future__ import annotations

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy

from scripts import run_combined_probe as probe
from scripts.combined_strips import strip
from sharedkernel.config_provider import ConfigProvider
from sharedkernel.utils.geometry import BoundingBox
from transform.painting_plan import PaintingTask, read_plan, write_plan
from transform.transform_config import CleanupConfig, DepthPaintingConfig, RenderingConfig


class CombinedProbeTest(unittest.TestCase):
    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.source = Path(temporary.name)
        self.enterContext(patch.object(probe, "ROOT", self.source / "probe"))
        (self.source / "masks").mkdir()
        (self.source / "depth").mkdir()
        (self.source / "prompts.pt").touch()
        self.image = numpy.full((100, 100, 3), 50, numpy.uint8)
        names = ("bar", "car", "casino", "lift", "group", "kitchen", "parking", "car")
        tasks = tuple(PaintingTask(name, i, "slug", BoundingBox(0, 0, 50, 80), "", "", "",
                                   BoundingBox(0, 0, 20, 30 if i < 4 else 10)) for i, name in enumerate(names))
        for task in tasks:
            path = self.source / "masks" / f"{task.photo_stem}_person{task.person_index}.png"
            cv2.imwrite(str(path), self.image)
        write_plan(self.source / "plan.toml", tasks)
        self.schedule = probe.steps(self.source, "bar", True)

    def test_priority_and_whole_photo_selection_follow_the_close_up_rule(self) -> None:
        expected = [("head_area", 8), ("second_clear", 1), ("two_pass", 5), ("combined", 8)]
        self.assertEqual([(name, seed, count) for name, count in expected for seed in (42, 7)],
                         [(step.variant, step.seed, len(step.tasks)) for step in self.schedule])
        self.assertEqual(["bar"], [task.photo_stem for task in self.schedule[2].tasks])
        self.assertEqual(["bar", "car", "casino", "lift", "car"],
                         [task.photo_stem for task in self.schedule[4].tasks])
        self.assertEqual(self.schedule[:6], probe.steps(self.source, "bar", False))

    def test_provider_sees_only_the_selected_switches_and_cleanup_is_deferred(self) -> None:
        keys = ("head_area_mask", "second_clear", "two_pass_close_up")
        provider = ConfigProvider.from_file(Path("config/config.toml"))
        self.assertTrue(CleanupConfig.from_config_provider(provider).during_depict)
        for step in self.schedule:
            with patch.dict(os.environ, step.environment()):
                self.assertEqual(step.seed, RenderingConfig.from_config_provider(provider).seed)
                self.assertFalse(CleanupConfig.from_config_provider(provider).during_depict)
                depth = DepthPaintingConfig.from_config_provider(provider)
                enabled = [key for key in keys if getattr(depth, key)]
                expected = {"head_area": [keys[0]], "second_clear": [keys[1]], "two_pass": [keys[2]],
                            "combined": list(keys)}
                self.assertEqual(expected[step.variant], enabled)

    def test_resume_skips_complete_seed_and_stages_only_missing_seed_without_cached_clear(self) -> None:
        first, second = self.schedule[2:4]
        for folder in ("cleared", "depicted"):
            for root in (self.source, first.directory):
                (root / folder).mkdir(parents=True)
                cv2.imwrite(str(root / folder / "bar.png"), self.image)
        with patch.object(probe.subprocess, "run") as render, patch.object(probe.time, "monotonic", return_value=2):
            with self.assertRaisesRegex(RuntimeError, "incomplete render"):
                probe.run(self.source, (first, second), 10)
        render.assert_called_once()
        self.assertEqual(8, render.call_args.kwargs["timeout"])
        self.assertEqual(str(second.directory), render.call_args.args[0][-1])
        self.assertEqual(second.tasks, read_plan(second.directory / "plan.toml"))
        self.assertFalse((second.directory / "cleared").exists())

    def test_expiry_during_preparation_and_insufficient_combined_time_prevent_launch(self) -> None:
        with patch.object(probe.subprocess, "run") as render:
            with patch.object(probe.time, "monotonic", side_effect=[1, 10]):
                probe.run(self.source, self.schedule, 10)
            with patch.object(probe.time, "monotonic", return_value=10):
                probe.run(self.source, self.schedule[-2:], 10 + 149 * 60)
            render.assert_not_called()

    def test_strip_keeps_original_baseline_and_variant_in_order(self) -> None:
        paths = [self.source / f"{i}.png" for i in range(3)]
        for i, path in enumerate(paths):
            cv2.imwrite(str(path), self.image * i)
        result = self.source / "compare" / "strip.png"
        strip(*paths, result)
        numpy.testing.assert_array_equal(cv2.imread(str(result)), numpy.hstack([self.image * i for i in range(3)]))
