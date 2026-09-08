from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy
import torch
from diffusers import QwenImageEditPlusPipeline, QwenImagePipeline, QwenImageTransformer2DModel
from huggingface_hub import hf_hub_download
from nunchaku import NunchakuQwenImageTransformer2DModel
from PIL import Image

from reference_builder.torch_device import resolve_device
from sharedkernel.logger import get_logger
from transform.render_size import render_size
from transform.transform_config import RenderingConfig

LOGGER = get_logger("transform.qwen_editor")

_AI_TOOLKIT_LORA_PREFIX = "diffusion_model"


def _to_pil(image: numpy.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))


def _to_bgr(image: Image.Image) -> numpy.ndarray:
    return cv2.cvtColor(numpy.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)


def _quantized_transformer(repo_id: str, transformer_file: str) -> NunchakuQwenImageTransformer2DModel:
    return NunchakuQwenImageTransformer2DModel.from_pretrained(hf_hub_download(repo_id, transformer_file))


class QwenEditor:
    def __init__(self, config: RenderingConfig) -> None:
        self._config = config
        self._device = resolve_device(config.device)
        self._pipeline = QwenImageEditPlusPipeline.from_pretrained(
                config.model_id,
                transformer=_quantized_transformer(config.transformer_repo_id, config.transformer_file),
                torch_dtype=torch.bfloat16,
        ).to(self._device)
        self._pipeline.set_progress_bar_config(disable=True)
        LOGGER.info("editor loaded: model=%s device=%s", config.model_id, self._device)

    def edit(self, images: Sequence[numpy.ndarray], prompt: str, negative_prompt: str,
             target_width: int, target_height: int, seed: int) -> numpy.ndarray:
        width, height = render_size(target_width, target_height, self._config.render_pixels)
        edited = self._pipeline(
                image=[_to_pil(image) for image in images],
                prompt=prompt,
                negative_prompt=negative_prompt,
                width=width,
                height=height,
                num_inference_steps=self._config.inference_steps,
                true_cfg_scale=self._config.true_cfg_scale,
                generator=torch.Generator(device=self._device).manual_seed(seed),
        ).images[0]
        return _to_bgr(edited)


class QwenCharacterPainter:
    def __init__(self, config: RenderingConfig, lora_path: Path) -> None:
        self._config = config
        self._device = resolve_device(config.device)
        transformer = QwenImageTransformer2DModel.from_pretrained(
                config.base_model_id, subfolder="transformer", torch_dtype=torch.bfloat16)
        transformer.load_lora_adapter(str(lora_path), prefix=_AI_TOOLKIT_LORA_PREFIX)
        self._pipeline = QwenImagePipeline.from_pretrained(
                config.base_model_id, transformer=transformer, torch_dtype=torch.bfloat16)
        self._pipeline.enable_model_cpu_offload(device=self._device)
        self._pipeline.set_progress_bar_config(disable=True)
        LOGGER.info("painter loaded: model=%s lora=%s device=%s", config.base_model_id, lora_path, self._device)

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

    def encode(self, prompt: str) -> EncodedPrompt:
        embeds, mask = self._pipeline.encode_prompt(prompt, device=torch.device(self._device))
        return EncodedPrompt(embeds=embeds.cpu(), mask=mask.cpu())


class QwenEmbeddedPainter:
    def __init__(self, config: RenderingConfig, lora_path: Path) -> None:
        self._config = config
        self._device = resolve_device(config.device)
        transformer = QwenImageTransformer2DModel.from_pretrained(
                config.base_model_id, subfolder="transformer", torch_dtype=torch.bfloat16)
        transformer.load_lora_adapter(str(lora_path), prefix=_AI_TOOLKIT_LORA_PREFIX)
        self._pipeline = QwenImagePipeline.from_pretrained(
                config.base_model_id, transformer=transformer, text_encoder=None, tokenizer=None,
                torch_dtype=torch.bfloat16)
        self._pipeline.set_progress_bar_config(disable=True)
        self._pipeline.transformer.to(self._device)
        self._pipeline.vae.to(self._device)
        LOGGER.info("embedded painter loaded: lora=%s device=%s", lora_path, self._device)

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
