from __future__ import annotations

import ctypes
import sys
from pathlib import Path

from sharedkernel.logger import get_logger

LOGGER = get_logger("reference_builder.onnx_cudnn")

_CUDNN_LIBRARY_NAME = "libcudnn.so.9"


def _torch_cudnn_directory() -> Path:
    return Path(sys.prefix) / f"lib/python{sys.version_info.major}.{sys.version_info.minor}" \
        / "site-packages/nvidia/cudnn/lib"


def preloaded_cudnn() -> bool:
    library = _torch_cudnn_directory() / _CUDNN_LIBRARY_NAME
    if not library.is_file():
        return False
    try:
        ctypes.CDLL(str(library), mode=ctypes.RTLD_GLOBAL)
    except OSError as failure:
        LOGGER.warning("cudnn preload failed, rembg stays on cpu: library=%s reason=%s", library, failure)
        return False
    LOGGER.info("cudnn preloaded for onnxruntime: library=%s", library)
    return True
