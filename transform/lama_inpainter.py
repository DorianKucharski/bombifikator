from __future__ import annotations

from pathlib import Path

import cv2
import httpx
import numpy
import torch

from reference_builder.torch_device import resolve_device
from sharedkernel.logger import get_logger
from sharedkernel.utils.paths import ensure_directory

LOGGER = get_logger("transform.lama_inpainter")

_CHECKPOINT_URL = "https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt"
_CHECKPOINT_NAME = "big-lama.pt"
_DOWNLOAD_TIMEOUT_SECONDS = 900.0
_SIZE_MULTIPLE = 8


def _downloaded_checkpoint(weights_dir: Path) -> Path:
    checkpoint = ensure_directory(weights_dir) / _CHECKPOINT_NAME
    if checkpoint.exists():
        return checkpoint
    partial = checkpoint.with_suffix(".part")
    LOGGER.info("downloading lama checkpoint: url=%s to=%s", _CHECKPOINT_URL, checkpoint)
    with httpx.stream("GET", _CHECKPOINT_URL, follow_redirects=True, timeout=_DOWNLOAD_TIMEOUT_SECONDS) as response:
        response.raise_for_status()
        with partial.open("wb") as sink:
            for chunk in response.iter_bytes():
                sink.write(chunk)
    partial.rename(checkpoint)
    LOGGER.info("lama checkpoint ready: bytes=%d", checkpoint.stat().st_size)
    return checkpoint


def _padding_after(length: int) -> int:
    return -length % _SIZE_MULTIPLE


def _to_bgr(filled: torch.Tensor) -> numpy.ndarray:
    rgb = filled[0].permute(1, 2, 0).clamp(0.0, 1.0).mul(255.0).byte().cpu().numpy()
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


class LamaInpainter:
    def __init__(self, weights_dir: Path, device: str) -> None:
        self._device = resolve_device(device)
        self._model = torch.jit.load(str(_downloaded_checkpoint(weights_dir)), map_location=self._device)
        self._model.eval().to(self._device)
        LOGGER.info("lama inpainter loaded: device=%s", self._device)

    def inpainted(self, photo: numpy.ndarray, people: numpy.ndarray) -> numpy.ndarray:
        height, width = photo.shape[:2]
        bottom, right = _padding_after(height), _padding_after(width)
        with torch.inference_mode():
            filled = self._model(
                    self._photograph_tensor(cv2.copyMakeBorder(photo, 0, bottom, 0, right, cv2.BORDER_REFLECT)),
                    self._hole_tensor(cv2.copyMakeBorder(people, 0, bottom, 0, right, cv2.BORDER_CONSTANT, value=0)),
            )
        return _to_bgr(filled)[:height, :width]

    def _photograph_tensor(self, photo: numpy.ndarray) -> torch.Tensor:
        channels_last = cv2.cvtColor(photo, cv2.COLOR_BGR2RGB).astype(numpy.float32) / 255.0
        return torch.from_numpy(channels_last).permute(2, 0, 1).unsqueeze(0).to(self._device)

    def _hole_tensor(self, people: numpy.ndarray) -> torch.Tensor:
        binary = (people > 0).astype(numpy.float32)
        return torch.from_numpy(binary).unsqueeze(0).unsqueeze(0).to(self._device)
