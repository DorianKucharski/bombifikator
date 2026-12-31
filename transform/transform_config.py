from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sharedkernel.config_provider import ConfigProvider

_SEGMENTATION_MODEL = "yolo11x-seg.pt"
_BASE_MODEL = "Qwen/Qwen-Image"


@dataclass(frozen=True)
class TransformPaths:
    references_dir: Path
    characters_dir: Path
    tokens_path: Path
    output_dir: Path
    weights_dir: Path

    @classmethod
    def from_config_provider(cls, config_provider: ConfigProvider) -> "TransformPaths":
        return cls(
                references_dir=config_provider.get_path("reference_builder.references_dir", "data/references/cards"),
                characters_dir=config_provider.get_path("codex.characters_dir", "data/codex/characters"),
                tokens_path=config_provider.get_path("training.tokens_path", "data/training/tokens.toml"),
                output_dir=config_provider.get_path("transform.output_dir", "data/output"),
                weights_dir=config_provider.get_path("transform.weights_dir", "data/weights"),
        )


@dataclass(frozen=True)
class SegmentationConfig:
    model_id: str
    confidence_threshold: float
    min_person_area_ratio: float
    candidate_confidence: float
    mask_containment: float
    max_mask_growth: float
    foreground_height_ratio: float
    foreground_area_ratio: float
    foreground_depth_ratio: float
    depth_model_id: str
    device: str

    @classmethod
    def from_config_provider(cls, config_provider: ConfigProvider) -> "SegmentationConfig":
        return cls(
                model_id=config_provider.get_str("transform.segmentation.model_id", _SEGMENTATION_MODEL),
                confidence_threshold=config_provider.get_float("transform.segmentation.confidence_threshold", 0.3),
                min_person_area_ratio=config_provider.get_float("transform.segmentation.min_person_area_ratio", 0.002),
                candidate_confidence=config_provider.get_float("transform.segmentation.candidate_confidence", 0.1),
                mask_containment=config_provider.get_float("transform.segmentation.mask_containment", 0.9),
                max_mask_growth=config_provider.get_float("transform.segmentation.max_mask_growth", 1.6),
                foreground_height_ratio=config_provider.get_float(
                        "transform.segmentation.foreground_height_ratio", 0.5),
                foreground_area_ratio=config_provider.get_float(
                        "transform.segmentation.foreground_area_ratio", 0.12),
                foreground_depth_ratio=config_provider.get_float(
                        "transform.segmentation.foreground_depth_ratio", 0.2),
                depth_model_id=config_provider.get_str(
                        "transform.segmentation.depth_model_id", "depth-anything/Depth-Anything-V2-Large-hf"),
                device=config_provider.get_str("transform.segmentation.device", "auto"),
        )


@dataclass(frozen=True)
class DescriptionConfig:
    model: str
    max_tokens: int
    effort: str
    api_key: str

    @classmethod
    def from_config_provider(cls, config_provider: ConfigProvider) -> "DescriptionConfig":
        return cls(
                model=config_provider.get_str("transform.description.model", "claude-opus-5"),
                max_tokens=config_provider.get_int("transform.description.max_tokens", 2000),
                effort=config_provider.get_str("transform.description.effort", "medium"),
                api_key=config_provider.get_secret("anthropic_api_key"),
        )


@dataclass(frozen=True)
class MatchingConfig:
    allow_thin_coverage: bool

    @classmethod
    def from_config_provider(cls, config_provider: ConfigProvider) -> "MatchingConfig":
        return cls(
                allow_thin_coverage=config_provider.get_bool("transform.matching.allow_thin_coverage", True),
        )


@dataclass(frozen=True)
class RenderingConfig:
    base_model_id: str
    device: str
    inference_steps: int
    true_cfg_scale: float
    seed: int
    render_pixels: int
    erase_dilation_ratio: float
    plate_pixels: int
    plate_feather_pixels: int
    scene_tone_strength: float
    shadow_darkness: float
    scene_strength: float
    scene_context_ratio: float
    scene_mask_dilation_ratio: float
    silhouette_margin_ratio: float
    whole_figure_min_aspect: float
    free_top_ratio: float
    min_visible_fraction: float
    render_headroom_ratio: float
    cut_fade_ratio: float
    fill_pixels: int
    fill_context_ratio: float
    fill_grow_pixels: int
    fill_strength: float
    residue_device: str
    max_horizontal_stretch: float
    min_visible_height: float
    head_model_id: str
    head_device: str
    head_prompt: str
    head_threshold: float
    head_max_height_ratio: float
    head_max_area_ratio: float
    head_allowance: float
    min_head_scale_ratio: float
    occlusion_percentile: float
    occlusion_depth_margin: float
    occlusion_opening_ratio: float

    @classmethod
    def from_config_provider(cls, config_provider: ConfigProvider) -> "RenderingConfig":
        return cls(
                base_model_id=config_provider.get_str("transform.rendering.base_model_id", _BASE_MODEL),
                device=config_provider.get_str("transform.rendering.device", "auto"),
                inference_steps=config_provider.get_int("transform.rendering.inference_steps", 40),
                true_cfg_scale=config_provider.get_float("transform.rendering.true_cfg_scale", 4.0),
                seed=config_provider.get_int("transform.rendering.seed", 42),
                render_pixels=config_provider.get_int("transform.rendering.render_pixels", 1024),
                erase_dilation_ratio=config_provider.get_float("transform.rendering.erase_dilation_ratio", 0.02),
                plate_pixels=config_provider.get_int("transform.rendering.plate_pixels", 2048),
                plate_feather_pixels=config_provider.get_int("transform.rendering.plate_feather_pixels", 25),
                scene_tone_strength=config_provider.get_float("transform.rendering.scene_tone_strength", 0.35),
                shadow_darkness=config_provider.get_float("transform.rendering.shadow_darkness", 0.35),
                scene_strength=config_provider.get_float("transform.rendering.scene_strength", 1.0),
                scene_context_ratio=config_provider.get_float("transform.rendering.scene_context_ratio", 0.5),
                scene_mask_dilation_ratio=config_provider.get_float(
                        "transform.rendering.scene_mask_dilation_ratio", 0.06),
                silhouette_margin_ratio=config_provider.get_float(
                        "transform.rendering.silhouette_margin_ratio", 0.08),
                whole_figure_min_aspect=config_provider.get_float(
                        "transform.rendering.whole_figure_min_aspect", 1.8),
                free_top_ratio=config_provider.get_float("transform.rendering.free_top_ratio", 0.45),
                min_visible_fraction=config_provider.get_float("transform.rendering.min_visible_fraction", 0.4),
                render_headroom_ratio=config_provider.get_float("transform.rendering.render_headroom_ratio", 0.1),
                cut_fade_ratio=config_provider.get_float("transform.rendering.cut_fade_ratio", 0.06),
                fill_pixels=config_provider.get_int("transform.rendering.fill_pixels", 1328),
                fill_context_ratio=config_provider.get_float("transform.rendering.fill_context_ratio", 0.15),
                fill_grow_pixels=config_provider.get_int("transform.rendering.fill_grow_pixels", 7),
                fill_strength=config_provider.get_float("transform.rendering.fill_strength", 0.55),
                residue_device=config_provider.get_str("transform.rendering.residue_device", "cpu"),
                max_horizontal_stretch=config_provider.get_float("transform.rendering.max_horizontal_stretch", 1.3),
                min_visible_height=config_provider.get_float("transform.rendering.min_visible_height", 0.5),
                head_model_id=config_provider.get_str(
                        "transform.rendering.head_model_id", "IDEA-Research/grounding-dino-base"),
                head_device=config_provider.get_str("transform.rendering.head_device", "cpu"),
                head_prompt=config_provider.get_str("transform.rendering.head_prompt", "a head."),
                head_threshold=config_provider.get_float("transform.rendering.head_threshold", 0.2),
                head_max_height_ratio=config_provider.get_float("transform.rendering.head_max_height_ratio", 0.7),
                head_max_area_ratio=config_provider.get_float("transform.rendering.head_max_area_ratio", 0.5),
                head_allowance=config_provider.get_float("transform.rendering.head_allowance", 1.1),
                min_head_scale_ratio=config_provider.get_float("transform.rendering.min_head_scale_ratio", 0.7),
                occlusion_percentile=config_provider.get_float("transform.rendering.occlusion_percentile", 90.0),
                occlusion_depth_margin=config_provider.get_float("transform.rendering.occlusion_depth_margin", 0.1),
                occlusion_opening_ratio=config_provider.get_float(
                        "transform.rendering.occlusion_opening_ratio", 0.01),
        )


@dataclass(frozen=True)
class Headgear:
    slug: str
    width_ratio: float
    height_ratio: float

    def __post_init__(self) -> None:
        if not (self.width_ratio >= 1 and self.height_ratio >= 1):
            raise ValueError(f"Invalid headgear ratios for {self.slug}")


@dataclass(frozen=True)
class DepthPaintingConfig:
    controlnet_id: str
    render_pixels: int
    conditioning_scale: float
    guidance_end: float
    context_ratio: float
    mask_growth_ratio: float
    clear_growth_ratio: float
    headroom_ratio: float
    head_side_ratio: float
    head_rise_ratio: float
    missing_head_ratio: float
    feather_pixels: int
    close_up_area_ratio: float
    close_up_head_ratio: float
    close_up_conditioning_scale: float
    matte_model: str
    matte_on_cpu: bool
    min_matte_coverage: float
    two_pass_close_up: bool = False
    target_head_ratio: float = 0.15
    refine_strength: float = 0.35
    head_area_mask: bool = False
    rounded_headroom: bool = False
    second_clear: bool = False
    residue_window_pixels: int = 9
    residue_max_deviation: float = 6.0
    residue_min_area: int = 1500
    residue_max_channel_spread: int = 24
    residue_min_darkening: float = 30.0
    residue_context_pixels: int = 256
    residue_context_sigma_ratio: float = 0.08
    residue_min_support: float = 0.1
    residue_max_fraction: float = 0.4
    residue_grow_pixels: int = 9
    save_debug: bool = True
    paint_order: str = "farthest_first"
    character_headgear_mask: bool = False
    headgear: tuple[Headgear, ...] = ()

    def headgear_for(self, slug: str) -> Headgear | None:
        if not self.character_headgear_mask:
            return None
        return next((item for item in self.headgear if item.slug == slug), None)

    def __post_init__(self) -> None:
        if self.paint_order not in ("farthest_first", "nearest_first"):
            raise ValueError(f"Unknown paint_order: {self.paint_order}")
        if self.residue_window_pixels < 3 or self.residue_window_pixels % 2 == 0:
            raise ValueError(f"residue_window_pixels must be odd and at least 3, got {self.residue_window_pixels}")
        if not 0 < self.residue_max_fraction <= 1:
            raise ValueError(f"residue_max_fraction must be in (0, 1], got {self.residue_max_fraction}")
        if self.residue_context_pixels < 1:
            raise ValueError(f"residue_context_pixels must be positive, got {self.residue_context_pixels}")
        if not 0 < self.target_head_ratio <= 1:
            raise ValueError(f"target_head_ratio must be in (0, 1], got {self.target_head_ratio}")
        if not 0 <= self.refine_strength <= 1:
            raise ValueError(f"refine_strength must be in [0, 1], got {self.refine_strength}")

    @classmethod
    def from_config_provider(cls, config_provider: ConfigProvider) -> "DepthPaintingConfig":
        return cls(
                controlnet_id=config_provider.get_str("transform.depth_painting.controlnet_id",
                                                      "InstantX/Qwen-Image-ControlNet-Union"),
                render_pixels=config_provider.get_int("transform.depth_painting.render_pixels", 1328),
                conditioning_scale=config_provider.get_float("transform.depth_painting.conditioning_scale", 0.6),
                guidance_end=config_provider.get_float("transform.depth_painting.guidance_end", 0.5),
                context_ratio=config_provider.get_float("transform.depth_painting.context_ratio", 0.2),
                mask_growth_ratio=config_provider.get_float("transform.depth_painting.mask_growth_ratio", 0.015),
                clear_growth_ratio=config_provider.get_float("transform.depth_painting.clear_growth_ratio", 0.03),
                headroom_ratio=config_provider.get_float("transform.depth_painting.headroom_ratio", 0.1),
                head_side_ratio=config_provider.get_float("transform.depth_painting.head_side_ratio", 0.4),
                head_rise_ratio=config_provider.get_float("transform.depth_painting.head_rise_ratio", 0.5),
                missing_head_ratio=config_provider.get_float("transform.depth_painting.missing_head_ratio", 0.2),
                feather_pixels=config_provider.get_int("transform.depth_painting.feather_pixels", 15),
                close_up_area_ratio=config_provider.get_float("transform.depth_painting.close_up_area_ratio", 0.2),
                close_up_head_ratio=config_provider.get_float("transform.depth_painting.close_up_head_ratio", 0.25),
                close_up_conditioning_scale=config_provider.get_float(
                        "transform.depth_painting.close_up_conditioning_scale", 0.0),
                two_pass_close_up=config_provider.get_bool("transform.depth_painting.two_pass_close_up",
                                                           cls.two_pass_close_up),
                target_head_ratio=config_provider.get_float("transform.depth_painting.target_head_ratio",
                                                            cls.target_head_ratio),
                refine_strength=config_provider.get_float("transform.depth_painting.refine_strength",
                                                          cls.refine_strength),
                head_area_mask=config_provider.get_bool("transform.depth_painting.head_area_mask", cls.head_area_mask),
                rounded_headroom=config_provider.get_bool("transform.depth_painting.rounded_headroom",
                                                          cls.rounded_headroom),
                character_headgear_mask=config_provider.get_bool(
                        "transform.depth_painting.character_headgear_mask", cls.character_headgear_mask),
                headgear=tuple(Headgear(slug, width, height) for slug, (width, height) in
                               config_provider.get("transform.depth_painting.headgear", {}).items()),
                paint_order=config_provider.get_str("transform.depth_painting.paint_order", cls.paint_order),
                save_debug=config_provider.get_bool("transform.depth_painting.save_debug", cls.save_debug),
                second_clear=config_provider.get_bool("transform.depth_painting.second_clear", cls.second_clear),
                residue_window_pixels=config_provider.get_int(
                        "transform.depth_painting.residue_window_pixels", cls.residue_window_pixels),
                residue_max_deviation=config_provider.get_float(
                        "transform.depth_painting.residue_max_deviation", cls.residue_max_deviation),
                residue_min_area=config_provider.get_int(
                        "transform.depth_painting.residue_min_area", cls.residue_min_area),
                residue_max_channel_spread=config_provider.get_int(
                        "transform.depth_painting.residue_max_channel_spread", cls.residue_max_channel_spread),
                residue_min_darkening=config_provider.get_float(
                        "transform.depth_painting.residue_min_darkening", cls.residue_min_darkening),
                residue_context_pixels=config_provider.get_int(
                        "transform.depth_painting.residue_context_pixels", cls.residue_context_pixels),
                residue_context_sigma_ratio=config_provider.get_float(
                        "transform.depth_painting.residue_context_sigma_ratio", cls.residue_context_sigma_ratio),
                residue_min_support=config_provider.get_float(
                        "transform.depth_painting.residue_min_support", cls.residue_min_support),
                residue_max_fraction=config_provider.get_float(
                        "transform.depth_painting.residue_max_fraction", cls.residue_max_fraction),
                residue_grow_pixels=config_provider.get_int(
                        "transform.depth_painting.residue_grow_pixels", cls.residue_grow_pixels),
                matte_model=config_provider.get_str("transform.depth_painting.matte_model", "birefnet-general"),
                matte_on_cpu=config_provider.get_bool("transform.depth_painting.matte_on_cpu", True),
                min_matte_coverage=config_provider.get_float("transform.depth_painting.min_matte_coverage", 0.4),
        )


@dataclass(frozen=True)
class TrainedCharacter:
    slug: str
    token: str
    lora_path: Path
    appearance: str = ""

    @property
    def subject(self) -> str:
        return f"{self.token}, {self.appearance}" if self.appearance else self.token


def _trained_character(slug: str, entry: Any) -> TrainedCharacter:
    if not isinstance(entry, dict) or "token" not in entry or "lora_path" not in entry:
        raise ValueError(f"character '{slug}' in transform.characters needs both 'token' and 'lora_path'")
    return TrainedCharacter(slug=slug, token=str(entry["token"]), lora_path=Path(str(entry["lora_path"])),
                            appearance=str(entry.get("appearance", "")).strip())


@dataclass(frozen=True)
class CharacterLoraConfig:
    characters: tuple[TrainedCharacter, ...]

    @classmethod
    def from_config_provider(cls, config_provider: ConfigProvider) -> "CharacterLoraConfig":
        table = config_provider.get("transform.characters")
        if not isinstance(table, dict) or not table:
            raise ValueError("transform.characters must list at least one character with its token and lora_path")
        return cls(characters=tuple(_trained_character(slug, entry) for slug, entry in sorted(table.items())))

    def by_slug(self) -> dict[str, TrainedCharacter]:
        return {character.slug: character for character in self.characters}

    def restricted_to(self, slugs: frozenset[str]) -> "CharacterLoraConfig":
        return CharacterLoraConfig(characters=tuple(
                character for character in self.characters if character.slug in slugs))


def _reference_paths(table: Any) -> dict[str, Path]:
    if not isinstance(table, dict):
        raise ValueError("transform.edit_painting.references must map a character slug to an image path")
    return {str(slug): Path(str(path)) for slug, path in table.items()}


def edit_painting_enabled(config_provider: ConfigProvider) -> bool:
    return config_provider.get_bool("transform.edit_painting.enabled", False)


@dataclass(frozen=True)
class EditPaintingConfig:
    model_id: str
    render_pixels: int
    context_ratio: float
    area_growth_ratio: float
    inference_steps: int
    true_cfg_scale: float
    instruction: str
    negative_prompt: str
    references_dir: Path
    references: dict[str, Path]
    use_character_loras: bool = False
    use_cleared_input: bool = False

    def __post_init__(self) -> None:
        if "{subject}" not in self.instruction:
            raise ValueError("transform.edit_painting.instruction must contain the {subject} placeholder")
        if self.area_growth_ratio < 0:
            raise ValueError(f"area_growth_ratio must not be negative, got {self.area_growth_ratio}")

    @classmethod
    def from_config_provider(cls, config_provider: ConfigProvider) -> EditPaintingConfig:
        return cls(
                model_id=config_provider.get_str("transform.edit_painting.model_id"),
                render_pixels=config_provider.get_int("transform.edit_painting.render_pixels"),
                context_ratio=config_provider.get_float("transform.edit_painting.context_ratio"),
                area_growth_ratio=config_provider.get_float("transform.edit_painting.area_growth_ratio"),
                inference_steps=config_provider.get_int("transform.edit_painting.inference_steps"),
                true_cfg_scale=config_provider.get_float("transform.edit_painting.true_cfg_scale"),
                instruction=config_provider.get_str("transform.edit_painting.instruction"),
                negative_prompt=config_provider.get_str("transform.edit_painting.negative_prompt"),
                use_character_loras=config_provider.get_bool("transform.edit_painting.use_character_loras",
                                                             cls.use_character_loras),
                use_cleared_input=config_provider.get_bool("transform.edit_painting.use_cleared_input",
                                                          cls.use_cleared_input),
                references_dir=config_provider.get_path("transform.edit_painting.references_dir"),
                references=_reference_paths(config_provider.get("transform.edit_painting.references", {})),
        )


@dataclass(frozen=True)
class CleanupConfig:
    rim_pixels: int
    rim_max_grey: int
    max_light_outline: float
    max_neutral_outline: float
    neutral_spread: int
    light_grey: int
    min_mean: int
    max_grey: int
    min_grey: int
    window_pixels: int
    max_deviation: float
    min_area: int
    outline_level: int
    max_channel_spread: int
    max_outline_fraction: float
    during_depict: bool = True

    def __post_init__(self) -> None:
        if self.window_pixels < 3 or self.window_pixels % 2 == 0:
            raise ValueError("cleanup window_pixels must be odd and at least 3")

    @classmethod
    def from_config_provider(cls, config_provider: ConfigProvider) -> CleanupConfig:
        return cls(
                during_depict=config_provider.get_bool("transform.cleanup.during_depict", cls.during_depict),
                rim_pixels=config_provider.get_int("transform.cleanup.rim_pixels"),
                rim_max_grey=config_provider.get_int("transform.cleanup.rim_max_grey"),
                min_grey=config_provider.get_int("transform.cleanup.min_grey"),
                max_grey=config_provider.get_int("transform.cleanup.max_grey"),
                min_mean=config_provider.get_int("transform.cleanup.min_mean"),
                light_grey=config_provider.get_int("transform.cleanup.light_grey"),
                neutral_spread=config_provider.get_int("transform.cleanup.neutral_spread"),
                max_neutral_outline=config_provider.get_float("transform.cleanup.max_neutral_outline"),
                max_light_outline=config_provider.get_float("transform.cleanup.max_light_outline"),
                window_pixels=config_provider.get_int("transform.cleanup.window_pixels"),
                max_deviation=config_provider.get_float("transform.cleanup.max_deviation"),
                min_area=config_provider.get_int("transform.cleanup.min_area"),
                outline_level=config_provider.get_int("transform.cleanup.outline_level"),
                max_channel_spread=config_provider.get_int("transform.cleanup.max_channel_spread"),
                max_outline_fraction=config_provider.get_float("transform.cleanup.max_outline_fraction"),
        )
