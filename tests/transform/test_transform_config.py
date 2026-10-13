from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from sharedkernel.config_provider import ConfigProvider
from transform.transform_config import (CharacterLoraConfig, DescriptionConfig, RenderingConfig,
                                        SegmentationConfig, TrainedCharacter, TransformPaths)

_EMPTY_CONFIG = """
[logging]
level = "INFO"
"""

_OVERRIDDEN_CONFIG = """
[transform.rendering]
inference_steps = 12
seed = 7
"""

_CHARACTERS_CONFIG = """
[transform.characters.tytus-bomba]
token = "klombu"
lora_path = "data/loras/klombu.safetensors"

[transform.characters.chorazy-torpeda]
token = "tuvvel"
lora_path = "data/loras/tuvvel.safetensors"

[transform.characters.faraon-onanhutep]
token = "brummok"
lora_path = "data/loras/brummok.safetensors"
appearance = "gold and blue striped nemes headdress"
"""

_CHARACTER_WITHOUT_LORA_CONFIG = """
[transform.characters.tytus-bomba]
token = "klombu"
"""


class TestTransformConfig(unittest.TestCase):

    def setUp(self) -> None:
        self._directory = tempfile.TemporaryDirectory()

    def tearDown(self) -> None:
        self._directory.cleanup()

    def _provider(self, content: str) -> ConfigProvider:
        config_path = Path(self._directory.name) / "config.toml"
        config_path.write_text(content, encoding="utf-8")
        return ConfigProvider.from_file(config_path)

    def test_paths_fall_back_to_the_reference_cards(self) -> None:
        paths = TransformPaths.from_config_provider(self._provider(_EMPTY_CONFIG))
        self.assertEqual(Path("data/references/cards"), paths.references_dir)
        self.assertEqual(Path("data/output"), paths.output_dir)

    def test_segmentation_falls_back_to_defaults(self) -> None:
        segmentation = SegmentationConfig.from_config_provider(self._provider(_EMPTY_CONFIG))
        self.assertEqual("yolo11x-seg.pt", segmentation.model_id)
        self.assertEqual(0.3, segmentation.confidence_threshold)

    def test_rendering_reads_overrides(self) -> None:
        rendering = RenderingConfig.from_config_provider(self._provider(_OVERRIDDEN_CONFIG))
        self.assertEqual(12, rendering.inference_steps)
        self.assertEqual(7, rendering.seed)

    def test_rendering_falls_back_to_defaults(self) -> None:
        rendering = RenderingConfig.from_config_provider(self._provider(_EMPTY_CONFIG))
        self.assertEqual(1024, rendering.render_pixels)
        self.assertEqual(40, rendering.inference_steps)

    def test_head_fit_falls_back_to_defaults(self) -> None:
        rendering = RenderingConfig.from_config_provider(self._provider(_EMPTY_CONFIG))
        self.assertEqual("a head.", rendering.head_prompt)
        self.assertEqual(1.1, rendering.head_allowance)
        self.assertEqual(0.7, rendering.min_head_scale_ratio)

    def test_depth_occlusion_falls_back_to_defaults(self) -> None:
        rendering = RenderingConfig.from_config_provider(self._provider(_EMPTY_CONFIG))
        self.assertEqual(90.0, rendering.occlusion_percentile)
        self.assertEqual(0.1, rendering.occlusion_depth_margin)
        self.assertEqual(0.01, rendering.occlusion_opening_ratio)

    def test_residue_inpainting_falls_back_to_the_cpu(self) -> None:
        rendering = RenderingConfig.from_config_provider(self._provider(_EMPTY_CONFIG))
        self.assertEqual("cpu", rendering.residue_device)

    def test_cut_fade_falls_back_to_default(self) -> None:
        rendering = RenderingConfig.from_config_provider(self._provider(_EMPTY_CONFIG))
        self.assertEqual(0.06, rendering.cut_fade_ratio)

    def test_blending_falls_back_to_defaults(self) -> None:
        rendering = RenderingConfig.from_config_provider(self._provider(_EMPTY_CONFIG))
        self.assertEqual(2048, rendering.plate_pixels)
        self.assertEqual(25, rendering.plate_feather_pixels)
        self.assertEqual(0.35, rendering.scene_tone_strength)
        self.assertEqual(0.35, rendering.shadow_darkness)

    def test_description_without_api_key_raises_naming_the_variable(self) -> None:
        with self.assertRaises(ValueError) as raised:
            DescriptionConfig.from_config_provider(self._provider(_EMPTY_CONFIG))
        self.assertIn("BOMBIFIKATOR_ANTHROPIC_API_KEY", str(raised.exception))


    def test_trained_characters_are_read_by_slug(self) -> None:
        loras = CharacterLoraConfig.from_config_provider(self._provider(_CHARACTERS_CONFIG))
        self.assertEqual(
                TrainedCharacter(slug="chorazy-torpeda", token="tuvvel",
                                 lora_path=Path("data/loras/tuvvel.safetensors")),
                loras.by_slug()["chorazy-torpeda"],
        )
        self.assertEqual("klombu", loras.by_slug()["tytus-bomba"].token)

    def test_subject_is_the_bare_token_without_an_appearance(self) -> None:
        loras = CharacterLoraConfig.from_config_provider(self._provider(_CHARACTERS_CONFIG))
        self.assertEqual("klombu", loras.by_slug()["tytus-bomba"].subject)

    def test_subject_follows_the_token_with_the_appearance(self) -> None:
        loras = CharacterLoraConfig.from_config_provider(self._provider(_CHARACTERS_CONFIG))
        self.assertEqual("brummok, gold and blue striped nemes headdress",
                         loras.by_slug()["faraon-onanhutep"].subject)

    def test_trained_characters_can_be_narrowed_to_the_planned_ones(self) -> None:
        loras = CharacterLoraConfig.from_config_provider(self._provider(_CHARACTERS_CONFIG))
        narrowed = loras.restricted_to(frozenset({"tytus-bomba"}))
        self.assertEqual(("tytus-bomba",), tuple(character.slug for character in narrowed.characters))

    def test_missing_characters_raise_naming_the_key(self) -> None:
        with self.assertRaises(ValueError) as raised:
            CharacterLoraConfig.from_config_provider(self._provider(_EMPTY_CONFIG))
        self.assertIn("transform.characters", str(raised.exception))

    def test_character_without_a_lora_raises_naming_the_character(self) -> None:
        with self.assertRaises(ValueError) as raised:
            CharacterLoraConfig.from_config_provider(self._provider(_CHARACTER_WITHOUT_LORA_CONFIG))
        self.assertIn("tytus-bomba", str(raised.exception))


if __name__ == "__main__":
    unittest.main()
