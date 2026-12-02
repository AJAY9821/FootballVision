"""Hardware detection and adaptive AI runtime configuration."""

from __future__ import annotations

import os
import threading
from dataclasses import asdict, dataclass
from typing import Any

import torch
from inference_models import AutoModel

_DETECTOR_LOCK = threading.Lock()
_GLOBAL_DETECTOR: Any = None
_GLOBAL_DETECTOR_DEVICE: str | None = None


@dataclass(frozen=True)
class HardwareProfile:
    """Detected compute capabilities and recommended adaptive pipeline defaults."""

    device: str
    device_name: str
    cpu_cores: int
    has_cuda: bool
    has_mps: bool
    recommended_stride: int
    recommended_chunk_seconds: int
    recommended_threads: int
    recommended_adaptive: bool
    max_queue_frames: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize hardware profile for API responses."""
        return asdict(self)


def detect_hardware() -> HardwareProfile:
    """Inspect CPU, CUDA, and Apple MPS availability to choose adaptive defaults."""
    cpu_cores = os.cpu_count() or 4
    has_cuda = bool(torch.cuda.is_available())
    mps_backend = getattr(torch.backends, "mps", None)
    has_mps = bool(mps_backend is not None and mps_backend.is_available())

    if has_cuda:
        device = "cuda"
        device_name = torch.cuda.get_device_name(0)
        recommended_stride = 1
        recommended_chunk_seconds = 5
        recommended_adaptive = False
        max_queue_frames = 48
    elif has_mps:
        device = "mps"
        device_name = "Apple Silicon GPU (MPS)"
        recommended_stride = 2
        recommended_chunk_seconds = 5
        recommended_adaptive = True
        max_queue_frames = 32
    else:
        device = "cpu"
        device_name = f"CPU ({cpu_cores} logical cores)"
        recommended_stride = 3 if cpu_cores <= 8 else 2
        recommended_chunk_seconds = 5
        recommended_adaptive = True
        max_queue_frames = 24

    recommended_threads = max(1, min(cpu_cores, 8))
    return HardwareProfile(
        device=device,
        device_name=device_name,
        cpu_cores=cpu_cores,
        has_cuda=has_cuda,
        has_mps=has_mps,
        recommended_stride=recommended_stride,
        recommended_chunk_seconds=recommended_chunk_seconds,
        recommended_threads=recommended_threads,
        recommended_adaptive=recommended_adaptive,
        max_queue_frames=max_queue_frames,
    )


def preload_detector_device(profile: HardwareProfile) -> None:
    """Apply safe PyTorch runtime settings for the selected device."""
    if profile.device == "cpu":
        try:
            torch.set_num_threads(profile.recommended_threads)
        except Exception:
            pass


def get_detector(device: str | None = None) -> Any:
    """Load and cache the RF-DETR Nano model on the best available device."""
    global _GLOBAL_DETECTOR, _GLOBAL_DETECTOR_DEVICE
    profile = detect_hardware()
    target_device = device or profile.device

    with _DETECTOR_LOCK:
        if _GLOBAL_DETECTOR is not None and _GLOBAL_DETECTOR_DEVICE == target_device:
            return _GLOBAL_DETECTOR

        preload_detector_device(profile)
        try:
            print(f"Loading RF-DETR Nano model on device={target_device}...")
            _GLOBAL_DETECTOR = AutoModel.from_pretrained("rfdetr-nano", device=target_device)
            _GLOBAL_DETECTOR_DEVICE = target_device
        except Exception as exc:
            if target_device != "cpu":
                print(f"GPU load failed ({exc}); falling back to CPU.")
                _GLOBAL_DETECTOR = AutoModel.from_pretrained("rfdetr-nano", device="cpu")
                _GLOBAL_DETECTOR_DEVICE = "cpu"
            else:
                raise
        print(f"Model loaded successfully on {_GLOBAL_DETECTOR_DEVICE}.")
        return _GLOBAL_DETECTOR
