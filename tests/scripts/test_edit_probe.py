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
from transform.transform_config import DepthPaintingConfig, RenderingConfig, edit_painting_enabled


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
            self.assertTrue(edit_painting_enabled(provider))
            self.assertEqual(7, RenderingConfig.from_config_provider(provider).seed)
            depth = DepthPaintingConfig.from_config_provider(provider)
        self.assertEqual("farthest_first", depth.paint_order)
        self.assertFalse(depth.rounded_headroom or depth.head_area_mask or depth.two_pass_close_up)

    def _write(self, directory: Path, stems: tuple[str, ...], value: int) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        for stem in stems:
            cv2.imwrite(str(directory / f"{stem}.png"), numpy.full((4, 4, 3), value, numpy.uint8))

    def test_finished_seeds_are_skipped_and_missing_ones_render_into_their_own_folder(self) -> None:
        self._write(probe.run_directory(42) / "depicted", ("bar", "car"), 0)
        rendered = lambda *args, **kwargs: self._write(probe.run_directory(7) / "depicted", ("bar", "car"), 0)
        with patch.object(probe.subprocess, "run", side_effect=rendered) as run:
            probe.run(self.source, deadline=float("inf"))
        run.assert_called_once()
        self.assertEqual(str(probe.run_directory(7)), run.call_args.args[0][-1])
        self.assertEqual("true", run.call_args.kwargs["env"]["BOMBIFIKATOR_TRANSFORM_EDIT_PAINTING_ENABLED"])
        self.assertTrue((probe.run_directory(7) / "plan.toml").is_file())
        self.assertTrue((probe.run_directory(7) / "depth").is_symlink())

    def test_expired_deadline_with_missing_photos_fails(self) -> None:
        with patch.object(probe.subprocess, "run") as run:
            with self.assertRaises(TimeoutError):
                probe.run(self.source, deadline=0.0)
        run.assert_not_called()

    def test_render_that_leaves_photos_missing_fails(self) -> None:
        with patch.object(probe.subprocess, "run"):
            with self.assertRaisesRegex(RuntimeError, "incomplete render"):
                probe.run(self.source, deadline=float("inf"))

    def test_incomplete_outputs_lists_each_photo_of_the_plan_once(self) -> None:
        missing = probe.incomplete_outputs(self.root / "nowhere", probe.photo_stems(self.source))
        self.assertEqual(["bar.png", "car.png"], [path.name for path in missing])

    def _complete_probe(self) -> tuple[dict[str, Path], Path]:
        originals, baseline = {}, self.root / "baseline"
        for seed in probe.SEEDS:
            self._write(probe.run_directory(seed) / "depicted", ("bar", "car"), 200)
            self._write(baseline / f"s{seed}" / "depicted", ("bar", "car"), 20)
        self._write(self.root / "originals", ("bar", "car"), 100)
        originals = {stem: self.root / "originals" / f"{stem}.png" for stem in ("bar", "car")}
        return originals, baseline

    def test_blind_pairs_hide_the_side_and_the_key_reveals_it(self) -> None:
        originals, baseline = self._complete_probe()
        key = edit_strips.blind_pairs(self.source, originals, baseline, 3, self.root / "out")
        self.assertEqual(4, len(key))
        self.assertEqual(key, edit_strips.blind_pairs(self.source, originals, baseline, 3, self.root / "again"))
        for name, entry in key.items():
            strip = cv2.imread(str(self.root / "out" / "blind" / name))
            edited_on_left = strip[0, 5, 0] > 150
            self.assertEqual("edit" if edited_on_left else "cleanup_v2", entry["A"])
            self.assertEqual({"edit", "cleanup_v2"}, {entry["A"], entry["B"]})
        self.assertEqual({"42", "7"}, {entry["seed"] for entry in key.values()})

    def test_a_missing_seed_photo_stops_the_strips_before_any_is_written(self) -> None:
        originals, baseline = self._complete_probe()
        (probe.run_directory(7) / "depicted" / "car.png").unlink()
        with self.assertRaisesRegex(ValueError, "s7"):
            edit_strips.blind_pairs(self.source, originals, baseline, 3, self.root / "out")
        self.assertFalse((self.root / "out").exists())

    def test_a_missing_baseline_photo_stops_the_strips(self) -> None:
        originals, baseline = self._complete_probe()
        (baseline / "s42" / "depicted" / "bar.png").unlink()
        with self.assertRaisesRegex(ValueError, "baseline"):
            edit_strips.blind_pairs(self.source, originals, baseline, 3, self.root / "out")

    def test_cleared_probe_uses_separate_renders_strips_and_key(self) -> None:
        self.assertEqual(probe.ROOT / "edit" / "s42", probe.run_directory(42))
        with patch.dict(os.environ, {"BOMBIFIKATOR_TRANSFORM_EDIT_PAINTING_USE_CLEARED_INPUT": "true"}):
            self._build_strips()
        variant = probe.ROOT / "cleared_input"
        for seed in probe.SEEDS:
            self.assertTrue((variant / "edit" / f"s{seed}" / "depicted" / "bar.png").is_file())
            self.assertFalse(probe.run_directory(seed).exists())
        self.assertTrue((variant / "blind" / "01.jpg").is_file())
        self.assertTrue((variant / "key" / "key.toml").is_file())

    def _build_strips(self) -> None:
        originals, baseline = self._complete_probe()
        arguments = ["edit_strips", str(self.source), "--baseline", str(baseline), "--shuffle-seed", "5"]
        with patch("sys.argv", arguments), patch.object(edit_strips, "_originals", return_value=originals):
            edit_strips.main()

    def test_key_written_by_main_is_valid_toml(self) -> None:
        self._build_strips()
        with (probe.ROOT / "key" / "key.toml").open("rb") as handle:
            key = tomllib.load(handle)
        self.assertEqual(4, len(key))
        self.assertTrue((probe.ROOT / "blind" / "01.jpg").is_file())

if __name__ == "__main__":
    unittest.main()
