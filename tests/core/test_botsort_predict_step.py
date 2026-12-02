# ------------------------------------------------------------------------
# Trackers
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

from __future__ import annotations

import numpy as np
import pytest
import supervision as sv

from trackers.core.botsort.tracker import BoTSORTTracker


def _det_at(x1: float, y1: float, x2: float, y2: float, conf: float = 0.9) -> sv.Detections:
    return sv.Detections(
        xyxy=np.array([[x1, y1, x2, y2]], dtype=np.float32),
        confidence=np.array([conf], dtype=np.float32),
    )


def test_predict_and_compensate_preserves_tracks_without_aging_occlusion_budget() -> None:
    """Intermediate prediction-only frames must not exhaust lost_track_buffer."""
    tracker = BoTSORTTracker(
        lost_track_buffer=2,
        frame_rate=25.0,
        track_activation_threshold=0.3,
        enable_cmc=False,
    )
    # Seed velocity across two confirmed frames
    r0 = tracker.update(_det_at(100.0, 100.0, 140.0, 180.0), timestamp=0.0)
    r1 = tracker.update(_det_at(110.0, 100.0, 150.0, 180.0), timestamp=0.04)
    tid = int(r1.tracker_id[0])
    assert int(r0.tracker_id[0]) == tid

    # Run 10 intermediate prediction frames (far exceeding lost_track_buffer=2)
    last_pred = None
    for step in range(2, 12):
        last_pred = tracker.predict_and_compensate(timestamp=step * 0.04)
        assert len(last_pred) == 1
        assert int(last_pred.tracker_id[0]) == tid
        assert tracker.tracks[0].time_since_update == 0

    assert last_pred is not None
    # Next real detection continues with identical tracker ID
    next_x1 = float(last_pred.xyxy[0][0])
    r_next = tracker.update(_det_at(next_x1, 100.0, next_x1 + 40.0, 180.0), timestamp=0.48)
    assert len(r_next) == 1
    assert int(r_next.tracker_id[0]) == tid


def test_predict_and_compensate_applies_cmc_shift() -> None:
    """CMC translation passed to predict_and_compensate shifts predicted boxes."""
    tracker = BoTSORTTracker(enable_cmc=False)
    tracker.update(_det_at(100.0, 100.0, 150.0, 200.0), timestamp=0.0)

    shift = np.array([[1.0, 0.0, 25.0], [0.0, 1.0, -10.0]], dtype=np.float64)
    pred = tracker.predict_and_compensate(timestamp=0.04, cmc_transform=shift)
    assert len(pred) == 1
    assert pred.xyxy[0][0] == pytest.approx(125.0, abs=1.0)
    assert pred.xyxy[0][1] == pytest.approx(90.0, abs=1.0)


def test_predict_and_compensate_rejects_frame_and_cmc_together() -> None:
    """Passing both frame and cmc_transform raises ValueError."""
    tracker = BoTSORTTracker(enable_cmc=False)
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    shift = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    with pytest.raises(ValueError, match="received both frame and cmc_transform"):
        tracker.predict_and_compensate(frame=frame, cmc_transform=shift)


def test_assignment_margin_tracks_ambiguity() -> None:
    """Near-tie Stage-1 matches expose small last_match_min_margin."""
    sim = np.array([[0.80, 0.77], [0.10, 0.85]], dtype=np.float64)
    margin = BoTSORTTracker._compute_assignment_margin(sim, [(0, 0), (1, 1)])
    assert margin == pytest.approx(0.03, abs=1e-6)
