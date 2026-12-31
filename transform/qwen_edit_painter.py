from __future__ import annotations

import cv2
import numpy
import torch
from diffusers import QwenImageEditPlusPipeline, QwenImageTransformer2DModel
from PIL import Image

from reference_builder.torch_device import resolve_device
from sharedkernel.logger import get_logger
from transform.edit_painting import EditRequest
from transform.latent_lock import editable_patches
from transform.qwen_painter import CharacterAdapters
from transform.transform_config import EditPaintingConfig, RenderingConfig, TrainedCharacter

LOGGER = get_logger("transform.qwen_edit_painter")


def _to_rgb_image(image: numpy.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))


def _to_bgr(image: Image.Image) -> numpy.ndarray:
    return cv2.cvtColor(numpy.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)


class QwenEditPainter:
    def __init__(self, rendering: RenderingConfig, edit: EditPaintingConfig,
                 characters: tuple[TrainedCharacter, ...]) -> None:
        self._edit = edit
        self._device = resolve_device(rendering.device)
        transformer = QwenImageTransformer2DModel.from_pretrained(edit.model_id, subfolder="transformer",
                                                                  torch_dtype=torch.bfloat16)
        self._adapters = CharacterAdapters(transformer, characters) if edit.use_character_loras else None
        self._pipeline = QwenImageEditPlusPipeline.from_pretrained(edit.model_id, transformer=transformer,
                                                                   torch_dtype=torch.bfloat16)
        self._pipeline.set_progress_bar_config(disable=True)
        self._pipeline.vae.enable_tiling()
        self._pipeline.to(self._device)
        LOGGER.info("edit painter loaded: model=%s loras=%s device=%s", edit.model_id, edit.use_character_loras,
                    self._device)

    def use(self, slug: str) -> None:
        if self._adapters is not None:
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

    def paint(self, request: EditRequest) -> numpy.ndarray:
        height, width = request.scene.shape[:2]
        original = self._packed_latents(request.scene)
        generator = torch.Generator(device=self._device).manual_seed(request.seed)
        noise = torch.randn(original.shape, generator=generator, device=self._device, dtype=original.dtype)
        editable = torch.from_numpy(editable_patches(request.area).astype(numpy.float32)).reshape(1, -1, 1)
        editable = editable.to(original)

        def kept_outside_area(pipeline: QwenImageEditPlusPipeline, index: int, timestep: torch.Tensor,
                              tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
            timesteps = pipeline.scheduler.timesteps
            background = original if index >= len(timesteps) - 1 else pipeline.scheduler.scale_noise(
                    original, timesteps[index + 1:index + 2], noise)
            return {"latents": (1 - editable) * background + editable * tensors["latents"]}

        painted = self._pipeline(
                image=[_to_rgb_image(request.scene), *(_to_rgb_image(image) for image in request.references)],
                prompt=request.instruction,
                negative_prompt=self._edit.negative_prompt,
                true_cfg_scale=self._edit.true_cfg_scale,
                height=height,
                width=width,
                num_inference_steps=self._edit.inference_steps,
                latents=noise.clone(),
                callback_on_step_end=kept_outside_area,
                generator=generator,
        ).images[0]
        return _to_bgr(painted)
