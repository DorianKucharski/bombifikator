from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy
import torch
from diffusers import (QwenImageControlNetModel, QwenImageControlNetPipeline, QwenImageInpaintPipeline,
                       QwenImagePipeline, QwenImageTransformer2DModel)
from diffusers.pipelines.qwenimage.pipeline_qwenimage_controlnet import calculate_shift
from PIL import Image

from reference_builder.torch_device import resolve_device
from sharedkernel.logger import get_logger
from transform.latent_lock import editable_patches
from transform.render_size import render_size
from transform.transform_config import DepthPaintingConfig, RenderingConfig, TrainedCharacter

LOGGER = get_logger("transform.qwen_painter")

_AI_TOOLKIT_LORA_PREFIX = "diffusion_model"


def _to_bgr(image: Image.Image) -> numpy.ndarray:
    return cv2.cvtColor(numpy.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)


class _CharacterAdapters:
    def __init__(self, transformer: QwenImageTransformer2DModel, characters: tuple[TrainedCharacter, ...]) -> None:
        if not characters:
            raise ValueError("painter needs at least one trained character")
        self._transformer = transformer
        self._tokens = {character.slug: character.token for character in characters}
        for character in characters:
            transformer.load_lora_adapter(str(character.lora_path), prefix=_AI_TOOLKIT_LORA_PREFIX,
                                          adapter_name=character.token)
            LOGGER.info("lora loaded: slug=%s token=%s path=%s", character.slug, character.token,
                        character.lora_path)
        self._active: str | None = None

    def activate(self, slug: str) -> None:
        if slug not in self._tokens:
            raise ValueError(f"no LoRA loaded for character '{slug}': add it to transform.characters")
        if slug != self._active:
            self._transformer.set_adapters([self._tokens[slug]])
            self._active = slug


def _transformer_with(config: RenderingConfig,
                      characters: tuple[TrainedCharacter, ...]) -> tuple[QwenImageTransformer2DModel,
                                                                        _CharacterAdapters]:
    transformer = QwenImageTransformer2DModel.from_pretrained(
            config.base_model_id, subfolder="transformer", torch_dtype=torch.bfloat16)
    return transformer, _CharacterAdapters(transformer, characters)


class QwenCharacterPainter:
    def __init__(self, config: RenderingConfig, characters: tuple[TrainedCharacter, ...]) -> None:
        self._config = config
        self._device = resolve_device(config.device)
        transformer, self._adapters = _transformer_with(config, characters)
        self._pipeline = QwenImagePipeline.from_pretrained(
                config.base_model_id, transformer=transformer, torch_dtype=torch.bfloat16)
        self._pipeline.enable_model_cpu_offload(device=self._device)
        self._pipeline.set_progress_bar_config(disable=True)
        LOGGER.info("painter loaded: model=%s characters=%d device=%s", config.base_model_id, len(characters),
                    self._device)

    def use(self, slug: str) -> None:
        self._adapters.activate(slug)

    def paint(self, prompt: str, negative_prompt: str, target_width: int, target_height: int,
              seed: int) -> numpy.ndarray:
        width, height = render_size(target_width, target_height, self._config.render_pixels)
        painted = self._pipeline(
                prompt=prompt,
                negative_prompt=negative_prompt,
                width=width,
                height=height,
                num_inference_steps=self._config.inference_steps,
                true_cfg_scale=self._config.true_cfg_scale,
                generator=torch.Generator(device=self._device).manual_seed(seed),
        ).images[0]
        return _to_bgr(painted)


@dataclass(frozen=True)
class EncodedPrompt:
    embeds: torch.Tensor
    mask: torch.Tensor

    def on(self, device: str) -> "EncodedPrompt":
        return EncodedPrompt(embeds=self.embeds.to(device), mask=self.mask.to(device))


class QwenPromptEncoder:
    def __init__(self, config: RenderingConfig) -> None:
        self._device = resolve_device(config.device)
        self._pipeline = QwenImagePipeline.from_pretrained(
                config.base_model_id, transformer=None, vae=None, torch_dtype=torch.bfloat16)
        self._pipeline.text_encoder.to(self._device)
        LOGGER.info("prompt encoder loaded: model=%s device=%s", config.base_model_id, self._device)

    @torch.inference_mode()
    def encode(self, prompt: str) -> EncodedPrompt:
        embeds, mask = self._pipeline.encode_prompt(prompt, device=torch.device(self._device))
        return EncodedPrompt(embeds=embeds.cpu(), mask=mask.cpu())


class QwenEmbeddedPainter:
    def __init__(self, config: RenderingConfig, characters: tuple[TrainedCharacter, ...]) -> None:
        self._config = config
        self._device = resolve_device(config.device)
        transformer, self._adapters = _transformer_with(config, characters)
        self._pipeline = QwenImagePipeline.from_pretrained(
                config.base_model_id, transformer=transformer, text_encoder=None, tokenizer=None,
                torch_dtype=torch.bfloat16)
        self._pipeline.set_progress_bar_config(disable=True)
        self._pipeline.transformer.to(self._device)
        self._pipeline.vae.to(self._device)
        LOGGER.info("embedded painter loaded: characters=%d device=%s", len(characters), self._device)

    def use(self, slug: str) -> None:
        self._adapters.activate(slug)

    def paint(self, positive: EncodedPrompt, negative: EncodedPrompt, target_width: int, target_height: int,
              seed: int) -> numpy.ndarray:
        width, height = render_size(target_width, target_height, self._config.render_pixels)
        positive_on_device, negative_on_device = positive.on(self._device), negative.on(self._device)
        painted = self._pipeline(
                prompt_embeds=positive_on_device.embeds,
                prompt_embeds_mask=positive_on_device.mask,
                negative_prompt_embeds=negative_on_device.embeds,
                negative_prompt_embeds_mask=negative_on_device.mask,
                width=width,
                height=height,
                num_inference_steps=self._config.inference_steps,
                true_cfg_scale=self._config.true_cfg_scale,
                generator=torch.Generator(device=self._device).manual_seed(seed),
        ).images[0]
        return _to_bgr(painted)


def _to_rgb_image(image: numpy.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))


def _to_mask_image(mask: numpy.ndarray) -> Image.Image:
    return Image.fromarray((mask > 0).astype(numpy.uint8) * 255, mode="L")


class QwenBackgroundFiller:
    def __init__(self, config: RenderingConfig) -> None:
        self._config = config
        self._device = resolve_device(config.device)
        self._pipeline = QwenImageInpaintPipeline.from_pretrained(
                config.base_model_id, text_encoder=None, tokenizer=None, torch_dtype=torch.bfloat16)
        self._pipeline.set_progress_bar_config(disable=True)
        self._pipeline.transformer.to(self._device)
        self._pipeline.vae.to(self._device)
        self._pipeline.vae.enable_tiling()
        LOGGER.info("background filler loaded: model=%s device=%s", config.base_model_id, self._device)

    def fill(self, positive: EncodedPrompt, negative: EncodedPrompt, scene: numpy.ndarray, hole: numpy.ndarray,
             seed: int) -> numpy.ndarray:
        positive_on_device, negative_on_device = positive.on(self._device), negative.on(self._device)
        filled = self._pipeline(
                prompt_embeds=positive_on_device.embeds,
                prompt_embeds_mask=positive_on_device.mask,
                negative_prompt_embeds=negative_on_device.embeds,
                negative_prompt_embeds_mask=negative_on_device.mask,
                image=_to_rgb_image(scene),
                mask_image=_to_mask_image(hole),
                width=scene.shape[1],
                height=scene.shape[0],
                strength=self._config.fill_strength,
                num_inference_steps=self._config.inference_steps,
                true_cfg_scale=self._config.true_cfg_scale,
                generator=torch.Generator(device=self._device).manual_seed(seed),
        ).images[0]
        return _to_bgr(filled)


class QwenScenePainter:
    def __init__(self, config: RenderingConfig, characters: tuple[TrainedCharacter, ...]) -> None:
        self._config = config
        self._device = resolve_device(config.device)
        transformer, self._adapters = _transformer_with(config, characters)
        self._pipeline = QwenImageInpaintPipeline.from_pretrained(
                config.base_model_id, transformer=transformer, text_encoder=None, tokenizer=None,
                torch_dtype=torch.bfloat16)
        self._pipeline.set_progress_bar_config(disable=True)
        self._pipeline.transformer.to(self._device)
        self._pipeline.vae.to(self._device)
        LOGGER.info("scene painter loaded: characters=%d device=%s", len(characters), self._device)

    def use(self, slug: str) -> None:
        self._adapters.activate(slug)

    def paint(self, positive: EncodedPrompt, negative: EncodedPrompt, scene: numpy.ndarray, mask: numpy.ndarray,
              seed: int) -> numpy.ndarray:
        positive_on_device, negative_on_device = positive.on(self._device), negative.on(self._device)
        painted = self._pipeline(
                prompt_embeds=positive_on_device.embeds,
                prompt_embeds_mask=positive_on_device.mask,
                negative_prompt_embeds=negative_on_device.embeds,
                negative_prompt_embeds_mask=negative_on_device.mask,
                image=_to_rgb_image(scene),
                mask_image=_to_mask_image(mask),
                width=scene.shape[1],
                height=scene.shape[0],
                strength=self._config.scene_strength,
                num_inference_steps=self._config.inference_steps,
                true_cfg_scale=self._config.true_cfg_scale,
                generator=torch.Generator(device=self._device).manual_seed(seed),
        ).images[0]
        return _to_bgr(painted)


class QwenDepthPainter:
    def __init__(self, config: RenderingConfig, depth: DepthPaintingConfig,
                 characters: tuple[TrainedCharacter, ...]) -> None:
        self._config = config
        self._depth = depth
        self._device = resolve_device(config.device)
        transformer, self._adapters = _transformer_with(config, characters)
        controlnet = QwenImageControlNetModel.from_pretrained(depth.controlnet_id, torch_dtype=torch.bfloat16)
        self._pipeline = QwenImageControlNetPipeline.from_pretrained(
                config.base_model_id, transformer=transformer, controlnet=controlnet, text_encoder=None,
                tokenizer=None, torch_dtype=torch.bfloat16)
        self._pipeline.set_progress_bar_config(disable=True)
        self._pipeline.vae.enable_tiling()
        for module in (self._pipeline.transformer, self._pipeline.controlnet, self._pipeline.vae):
            module.to(self._device)
        LOGGER.info("depth painter loaded: controlnet=%s characters=%d device=%s", depth.controlnet_id,
                    len(characters), self._device)

    def use(self, slug: str) -> None:
        self._adapters.activate(slug)

    @torch.inference_mode()
    def _packed_latents(self, scene: numpy.ndarray) -> torch.Tensor:
        vae = self._pipeline.vae
        height, width = scene.shape[:2]
        pixels = self._pipeline.image_processor.preprocess(_to_rgb_image(scene), height=height, width=width)
        latents = vae.encode(pixels.unsqueeze(2).to(self._device, torch.bfloat16)).latent_dist.mode()
        mean = torch.tensor(vae.config.latents_mean).view(1, vae.config.z_dim, 1, 1, 1).to(latents)
        std = torch.tensor(vae.config.latents_std).view(1, vae.config.z_dim, 1, 1, 1).to(latents)
        normalised = (latents - mean) / std
        return self._pipeline._pack_latents(normalised, 1, vae.config.z_dim, normalised.shape[3],
                                            normalised.shape[4])

    @staticmethod
    def _latent_mask(mask: numpy.ndarray, like: torch.Tensor, locked: numpy.ndarray | None = None) -> torch.Tensor:
        editable = editable_patches(mask)
        if locked is not None:
            editable &= ~locked
        return torch.from_numpy(editable.astype(numpy.float32)).reshape(1, -1, 1).to(like)

    def _refinement_start(self, original: torch.Tensor, noise: torch.Tensor,
                          strength: float) -> tuple[torch.Tensor, list[float]]:
        steps = self._config.inference_steps
        remaining = max(1, int(steps * strength))
        sigmas = numpy.linspace(1.0, 1 / steps, steps)[-remaining:].tolist()
        scheduler = self._pipeline.scheduler
        config = scheduler.config
        shift = calculate_shift(original.shape[1], config.get("base_image_seq_len", 256),
                                config.get("max_image_seq_len", 4096), config.get("base_shift", 0.5),
                                config.get("max_shift", 1.15))
        scheduler.set_timesteps(sigmas=sigmas, device=self._device, mu=shift)
        return scheduler.scale_noise(original, scheduler.timesteps[:1], noise), sigmas

    def paint(self, positive: EncodedPrompt, negative: EncodedPrompt, scene: numpy.ndarray, mask: numpy.ndarray,
              control: numpy.ndarray, conditioning_scale: float, seed: int, strength: float = 1.0,
              locked: numpy.ndarray | None = None) -> numpy.ndarray:
        if not 0 <= strength <= 1:
            raise ValueError(f"strength must be in [0, 1], got {strength}")
        if strength == 0:
            return scene
        height, width = scene.shape[:2]
        original = self._packed_latents(scene)
        generator = torch.Generator(device=self._device).manual_seed(seed)
        noise = torch.randn(original.shape, generator=generator, device=self._device, dtype=original.dtype)
        painted_area = self._latent_mask(mask, original, locked)
        if strength < 1:
            latents, sigmas = self._refinement_start(original, noise, strength)
        else:
            latents, sigmas = noise.clone(), None

        def kept_outside_mask(pipeline: QwenImageControlNetPipeline, index: int, timestep: torch.Tensor,
                              tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
            timesteps = pipeline.scheduler.timesteps
            background = original if index >= len(timesteps) - 1 else pipeline.scheduler.scale_noise(
                    original, timesteps[index + 1:index + 2], noise)
            return {"latents": (1 - painted_area) * background + painted_area * tensors["latents"]}

        positive_on_device, negative_on_device = positive.on(self._device), negative.on(self._device)
        painted = self._pipeline(
                prompt_embeds=positive_on_device.embeds,
                prompt_embeds_mask=positive_on_device.mask,
                negative_prompt_embeds=negative_on_device.embeds,
                negative_prompt_embeds_mask=negative_on_device.mask,
                control_image=Image.fromarray(control),
                controlnet_conditioning_scale=conditioning_scale,
                control_guidance_end=self._depth.guidance_end,
                width=width,
                height=height,
                num_inference_steps=self._config.inference_steps,
                true_cfg_scale=self._config.true_cfg_scale,
                latents=latents,
                **({"sigmas": sigmas} if sigmas is not None else {}),
                callback_on_step_end=kept_outside_mask,
                generator=generator,
        ).images[0]
        return _to_bgr(painted)
