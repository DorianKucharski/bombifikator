from __future__ import annotations

import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from service.transform_settings import TransformSettings
from sharedkernel.config_provider import ConfigProvider


class TestTransformSettings(unittest.TestCase):
    def setUp(self) -> None:
        with patch.dict("os.environ", {"BOMBIFIKATOR_ANTHROPIC_API_KEY": "unused"}):
            settings = TransformSettings.from_config_provider(ConfigProvider.from_file(Path("config/config.toml")))
        self.settings = replace(settings, depth=replace(settings.depth, head_area_mask=False),
                                cleanup=replace(settings.cleanup, during_depict=True))

    def test_single_person_gets_room_for_the_whole_headgear_and_no_cleanup(self) -> None:
        settings = self.settings.for_people(1)
        self.assertEqual((True, False), (settings.depth.head_area_mask, settings.cleanup.during_depict))

    def test_several_people_keep_the_configured_mask_and_cleanup(self) -> None:
        self.assertEqual(self.settings, self.settings.for_people(2))

    def test_each_version_has_its_own_seed(self) -> None:
        self.assertEqual(self.settings, self.settings.for_version(1))
        self.assertEqual(3, len({self.settings.for_version(version).rendering.seed for version in (1, 2, 3)}))


if __name__ == "__main__":
    unittest.main()
