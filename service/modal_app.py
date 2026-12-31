from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "bombifikator"
IDLE_SECONDS_BEFORE_SLEEP = 5 * 60
POD_KEY = "pod"
_MODELS_ROOT = "/models"
_PHOTOS_ROOT = "/photos"
_APP_ROOT = "/root"
_BASE_MODEL = "Qwen/Qwen-Image"
_CONTROLNET = "InstantX/Qwen-Image-ControlNet-Union"
_SMALL_MODELS = ("depth-anything/Depth-Anything-V2-Large-hf", "IDEA-Research/grounding-dino-base")
_SEGMENTATION_WEIGHTS = f"{_MODELS_ROOT}/weights/yolo11x-seg.pt"
_SOURCE_PACKAGES = ("codex", "reference_builder", "service", "sharedkernel", "transform")

models_volume = modal.Volume.from_name("bombifikator-models", create_if_missing=True)
photos_volume = modal.Volume.from_name("bombifikator-photos", create_if_missing=True)
live_records = modal.Dict.from_name("bombifikator-live-records", create_if_missing=True)
pod_reports = modal.Dict.from_name("bombifikator-pod-reports", create_if_missing=True)

gpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install("torch==2.8.0", "torchvision==0.23.0", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install(
            "accelerate==1.16.0", "anthropic==2.25.0", "diffusers==0.36.0", "httpx", "huggingface_hub==1.33.0",
            "numpy==2.5.5", "onnxruntime-gpu==1.22.0", "opencv-python-headless==5.1.0.95", "peft==0.22.0",
            "pillow", "rembg==2.0.98", "safetensors==0.8.0", "scikit-learn", "timm==1.0.32", "tomli-w",
            "transformers==5.24.1", "typer", "ultralytics==8.4.265",
    )
    .env({
        "HF_HOME": f"{_MODELS_ROOT}/huggingface",
        "U2NET_HOME": f"{_MODELS_ROOT}/rembg",
        "YOLO_CONFIG_DIR": "/tmp",
        "BOMBIFIKATOR_TRANSFORM_WEIGHTS_DIR": f"{_MODELS_ROOT}/weights",
        "BOMBIFIKATOR_TRANSFORM_SEGMENTATION_MODEL_ID": _SEGMENTATION_WEIGHTS,
        "BOMBIFIKATOR_TRANSFORM_RENDERING_HEAD_DEVICE": "cuda",
        "BOMBIFIKATOR_TRANSFORM_DEPTH_PAINTING_MATTE_ON_CPU": "false",
        "BOMBIFIKATOR_TRANSFORM_DEPTH_PAINTING_SAVE_DEBUG": "false",
    })
    .run_commands(f"ln -s {_MODELS_ROOT}/data {_APP_ROOT}/data")
    .add_local_file("config/config.toml", f"{_APP_ROOT}/config/config.toml")
    .add_local_python_source(*_SOURCE_PACKAGES)
)
web_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("fastapi>=0.115")
    .add_local_python_source("service", "sharedkernel")
)

app = modal.App(APP_NAME)


@app.function(image=gpu_image, volumes={_MODELS_ROOT: models_volume}, timeout=60 * 60, cpu=8, memory=16 * 1024)
def download_models() -> None:
    import rembg
    from huggingface_hub import snapshot_download
    from ultralytics import YOLO

    from transform.lama_inpainter import LamaInpainter

    for repository in (_BASE_MODEL, _CONTROLNET, *_SMALL_MODELS):
        print(repository, snapshot_download(repository))
    Path(_SEGMENTATION_WEIGHTS).parent.mkdir(parents=True, exist_ok=True)
    YOLO(_SEGMENTATION_WEIGHTS)
    rembg.new_session("birefnet-general", providers=["CPUExecutionProvider"])
    LamaInpainter(Path(f"{_MODELS_ROOT}/weights"), "cpu")
    models_volume.commit()


@app.cls(
        image=gpu_image,
        gpu=["RTX-PRO-6000", "H200"],
        memory=48 * 1024,
        cpu=8,
        volumes={_MODELS_ROOT: models_volume, _PHOTOS_ROOT: photos_volume},
        secrets=[modal.Secret.from_name("bombifikator")],
        max_containers=1,
        scaledown_window=IDLE_SECONDS_BEFORE_SLEEP,
        startup_timeout=20 * 60,
        timeout=30 * 60,
)
class PhotoPod:
    @modal.enter()
    def load(self) -> None:
        from service.photo_library import PhotoLibrary
        from service.photo_transformer import PhotoTransformer, warm_models
        from service.pod_state import PodPhase
        from service.transform_settings import TransformSettings
        from sharedkernel.config_provider import ConfigProvider

        self._library = PhotoLibrary(Path(_PHOTOS_ROOT))
        settings = TransformSettings.from_config_provider(ConfigProvider.from_file(Path("config/config.toml")))
        warm = warm_models(settings, lambda step, steps: self._report(PodPhase.LOADING, step, steps))
        self._transformer = PhotoTransformer(settings, warm)
        self._report(PodPhase.READY)

    @modal.exit()
    def fall_asleep(self) -> None:
        from service.pod_state import PodPhase

        self._report(PodPhase.ASLEEP)

    def _report(self, phase: Any, step: int = 0, steps: int = 0) -> None:
        from service.pod_state import PodReport

        pod_reports[POD_KEY] = PodReport(phase, time.time(), step, steps).to_dict()

    @modal.method()
    def wake(self) -> None:
        from service.pod_state import PodPhase

        self._report(PodPhase.READY)

    @modal.method()
    def transform(self, photo_id: str) -> None:
        from service.photo_record import PhotoFailure, PhotoRecord
        from service.photo_transformer import NoPeopleError, UnreadablePhotoError
        from service.pod_state import PodPhase

        self._report(PodPhase.WORKING)
        photos_volume.reload()
        record = PhotoRecord.from_dict(live_records[photo_id])
        input_dir, work_dir = self._library.input_dir(photo_id), self._library.work_dir(photo_id)
        version = record.versions + 1

        def show_person(person: int, people: int) -> None:
            live_records[photo_id] = record.painting(person, people, time.time()).to_dict()

        try:
            live_records[photo_id] = record.describing(time.time()).to_dict()
            self._transformer.describe(input_dir, work_dir)
            self._transformer.paint(input_dir, work_dir, version, self._library.version_path(photo_id, version),
                                    show_person)
            outcome = record.finished(time.time())
        except NoPeopleError:
            outcome = record.failed(PhotoFailure.NO_PEOPLE, time.time())
        except UnreadablePhotoError:
            outcome = record.failed(PhotoFailure.UNREADABLE, time.time())
        except Exception as failure:
            print(f"transform failed: photo={photo_id} type={type(failure).__name__} reason={failure}")
            outcome = record.failed(PhotoFailure.INTERNAL, time.time())
        self._library.save(outcome)
        photos_volume.commit()
        live_records[photo_id] = outcome.to_dict()
        self._report(PodPhase.READY)


@app.function(image=web_image, volumes={_PHOTOS_ROOT: photos_volume}, scaledown_window=2 * 60, max_containers=1)
@modal.concurrent(max_inputs=50)
@modal.asgi_app()
def web() -> Any:
    from service.photo_library import PhotoLibrary
    from service.pod_state import PodReport, PodStatus, observed_status
    from service.web_api import ServiceBackend, create_web_api

    pod = PhotoPod()

    def pod_status() -> PodStatus:
        stats = pod.transform.get_current_stats()
        fields = pod_reports.get(POD_KEY)
        return observed_status(PodReport.from_dict(fields) if fields else None, stats.num_total_runners,
                               stats.backlog, IDLE_SECONDS_BEFORE_SLEEP)

    return create_web_api(ServiceBackend(
            library=PhotoLibrary(Path(_PHOTOS_ROOT)),
            storage=photos_volume,
            live_records=live_records,
            start_transform=lambda photo_id: pod.transform.spawn(photo_id),
            wake_pod=lambda: pod.wake.spawn(),
            pod_status=pod_status,
    ))
