from __future__ import annotations

import cv2
import numpy
import rembg

from reference_builder.onnx_cudnn import preloaded_cudnn
from sharedkernel.logger import get_logger

LOGGER = get_logger("reference_builder.background_remover")

DEFAULT_MODEL = "u2net"
_CPU_PROVIDERS = ["CPUExecutionProvider"]


class BackgroundRemover:
    def __init__(self, model_name: str = DEFAULT_MODEL, on_cpu: bool = False) -> None:
        if on_cpu:
            self._session = rembg.new_session(model_name, providers=_CPU_PROVIDERS)
        else:
            preloaded_cudnn()
            self._session = rembg.new_session(model_name)
        LOGGER.info("background remover ready: model=%s cpu=%s", model_name, on_cpu)

    def cut_out(self, image: numpy.ndarray) -> numpy.ndarray:
        cut = rembg.remove(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), session=self._session)
        return cv2.cvtColor(numpy.asarray(cut), cv2.COLOR_RGBA2BGRA)
