"""Incremental chunk-based football video analytics pipeline."""

from .chunk_processor import MatchAnalyticsState, PlayerAccumulator
from .hardware import HardwareProfile, detect_hardware, get_detector, preload_detector_device

__all__ = [
    "HardwareProfile",
    "MatchAnalyticsState",
    "PlayerAccumulator",
    "detect_hardware",
    "get_detector",
    "preload_detector_device",
]
