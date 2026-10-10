from __future__ import annotations

import cv2
import numpy
from PIL import Image
from transformers import pipeline

from sharedkernel.logger import get_logger

LOGGER = get_logger("transform.depth_estimator")


class DepthEstimator:
    def __init__(self, model_id: str, device: str) -> None:
        self._pipeline = pipeline("depth-estimation", model=model_id, device=device)
        LOGGER.info("depth model loaded: model=%s device=%s", model_id, device)

    def disparity(self, image: numpy.ndarray) -> numpy.ndarray:
        predicted = self._pipeline(Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))["predicted_depth"]
        raw = numpy.asarray(predicted.squeeze().cpu().numpy(), dtype=numpy.float32)
        return cv2.resize(raw, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)
