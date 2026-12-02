"""Hybrid frame-by-frame & chunk-checkpointed football analytics processor.

Combines scheduled RF-DETR detection intervals + intelligent event-triggered
extra-frame inference with continuous per-frame BoT-SORT Kalman + CMC tracking,
strictly separating confirmed physical metrics from intermediate predictions.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
import supervision as sv
import torch

from trackers import BoTSORTTracker, ByteTrackTracker

MAX_SPRINT_KMH = 38.0
SPRINT_THRESHOLD_KMH = 21.0
SPRINT_HYSTERESIS_KMH = 18.0
SPRINT_COOLDOWN_S = 2.0
MAX_ACCEL_KMH_PER_S = 18.0
MIN_CONFIRM_DETECTIONS = 4
MAX_RADAR_PATH_POINTS = 1000
RADAR_EMIT_MIN_INTERVAL_S = 0.18  # ~5 Hz smooth radar trajectory points


def _compute_hsv_hist(frame_bgr: np.ndarray) -> np.ndarray:
    """Compute a normalized coarse HSV histogram for fast scene-cut detection."""
    small = cv2.resize(frame_bgr, (64, 64), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
    return hist


def _detect_pitch_y_start(frame_bgr: np.ndarray, height: int) -> int:
    """Locate the upper vertical boundary of the green pitch grass."""
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    green_mask = cv2.inRange(hsv, (30, 35, 35), (90, 255, 255))
    row_green = np.mean(green_mask > 0, axis=1)
    if np.any(row_green > 0.40):
        return int(np.argmax(row_green > 0.40))
    return int(height * 0.15)


def _sample_torso_brightness(frame_bgr: np.ndarray, box: np.ndarray, width: int, height: int) -> float:
    """Compute perceived luminance of a player's upper-middle jersey crop."""
    box_h = float(box[3] - box[1])
    box_w = float(box[2] - box[0])
    y1 = max(0, int(box[1] + box_h * 0.20))
    y2 = min(height, int(box[1] + box_h * 0.50))
    x1 = max(0, int(box[0] + box_w * 0.30))
    x2 = min(width, int(box[0] + box_w * 0.70))
    if y2 <= y1 or x2 <= x1:
        return 128.0
    crop = frame_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return 128.0
    avg_bgr = crop.mean(axis=(0, 1))
    return float(0.299 * avg_bgr[2] + 0.587 * avg_bgr[1] + 0.114 * avg_bgr[0])


def _compute_player_appearance_hist(
    frame_bgr: np.ndarray, box: np.ndarray, width: int, height: int
) -> np.ndarray | None:
    """Compute normalized 16x8 HS color histogram of a player's torso+shorts crop."""
    box_h = float(box[3] - box[1])
    box_w = float(box[2] - box[0])
    y1 = max(0, int(box[1] + box_h * 0.15))
    y2 = min(height, int(box[1] + box_h * 0.80))
    x1 = max(0, int(box[0] + box_w * 0.20))
    x2 = min(width, int(box[0] + box_w * 0.80))
    if y2 <= y1 + 4 or x2 <= x1 + 4:
        return None
    crop = frame_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=1.0, beta=0.0, norm_type=cv2.NORM_L1)
    return hist.astype(np.float32)


def _seed_two_team_centroids(brightness_values: list[float]) -> tuple[float, float]:
    """Compute simple 1D 2-means split separating dark vs light jersey brightness."""
    arr = np.array(brightness_values, dtype=np.float64)
    c_dark = float(np.percentile(arr, 25))
    c_white = float(np.percentile(arr, 75))
    if abs(c_white - c_dark) < 5.0:
        med = float(np.median(arr))
        return max(0.0, med - 20.0), min(255.0, med + 20.0)

    for _ in range(8):
        mask_white = np.abs(arr - c_white) <= np.abs(arr - c_dark)
        if np.any(mask_white):
            c_white = float(np.mean(arr[mask_white]))
        if np.any(~mask_white):
            c_dark = float(np.mean(arr[~mask_white]))
    return min(c_dark, c_white), max(c_dark, c_white)


def _max_pairwise_iou(boxes: np.ndarray) -> tuple[float, int]:
    """Return (max_iou, overlapping_pairs_count) among active player boxes."""
    n = len(boxes)
    if n < 2:
        return 0.0, 0
    x1 = boxes[:, 0][:, None]
    y1 = boxes[:, 1][:, None]
    x2 = boxes[:, 2][:, None]
    y2 = boxes[:, 3][:, None]

    inter_w = np.maximum(0.0, np.minimum(x2, x2.T) - np.maximum(x1, x1.T))
    inter_h = np.maximum(0.0, np.minimum(y2, y2.T) - np.maximum(y1, y1.T))
    inter = inter_w * inter_h
    areas = np.maximum(1.0, (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))
    union = areas[:, None] + areas[None, :] - inter
    iou_mat = inter / np.maximum(union, 1e-6)
    np.fill_diagonal(iou_mat, 0.0)
    upper = iou_mat[np.triu_indices(n, k=1)]
    if upper.size == 0:
        return 0.0, 0
    return float(np.max(upper)), int(np.sum(upper > 0.25))


@dataclass
class PlayerAccumulator:
    """Bounded per-player state persisted continuously across chunks."""

    player_id: int
    first_seen_frame: int
    last_seen_frame: int
    first_seen_s: float
    last_time_s: float
    last_pos: tuple[float, float]
    height_samples: list[float] = field(default_factory=list)
    total_dist_m: float = 0.0
    last_valid_speed: float = 0.0
    speed_window: deque[float] = field(default_factory=lambda: deque(maxlen=5))
    top_speed_kmh: float = 0.0
    speed_sum_kmh: float = 0.0
    speed_count: int = 0
    brightness_sum: float = 0.0
    brightness_count: int = 0
    walk_frames: int = 0
    jog_frames: int = 0
    run_frames: int = 0
    sprint_frames: int = 0
    frames_active: int = 1
    is_sprinting: bool = False
    last_sprint_event_s: float = -10.0
    sprint_events: list[dict[str, float]] = field(default_factory=list)
    last_radar_emit_s: float = -1.0
    radar_path_norm: list[list[float]] = field(default_factory=list)
    last_norm_pos: tuple[float, float] = (0.5, 0.5)
    appearance_hist: Any = None

    def append_height(self, h: float) -> None:
        """Keep bounded height samples for stable pixel-to-meter calibration."""
        if len(self.height_samples) < 60:
            self.height_samples.append(h)
        elif self.frames_active % 10 == 0:
            idx = (self.frames_active // 10) % 60
            self.height_samples[idx] = h

    def append_path_point(self, x_norm: float, y_norm: float) -> None:
        """Store compact normalized path coordinates capped for 90-min safety."""
        self.radar_path_norm.append([round(x_norm, 3), round(y_norm, 3)])
        if len(self.radar_path_norm) > MAX_RADAR_PATH_POINTS:
            self.radar_path_norm = self.radar_path_norm[::2]

    @property
    def avg_brightness(self) -> float:
        return self.brightness_sum / max(self.brightness_count, 1)


class MatchAnalyticsState:
    """Stateful hybrid analytics engine executed frame-by-frame with chunk commits."""

    def __init__(
        self,
        *,
        job_id: str,
        source_video_path: str,
        tracker_type: str,
        fps: float,
        width: int,
        height: int,
        total_video_frames: int,
        start_frame: int = 0,
        max_frames: int = 0,
        chunk_seconds: int = 5,
        sampling_stride: int = 1,
        adaptive_detection: bool = True,
        target_player_id: int | None = None,
    ) -> None:
        self.job_id = job_id
        self.source_video_path = source_video_path
        self.tracker_type = tracker_type.lower()
        self.fps = max(float(fps), 1.0)
        self.width = max(int(width), 1)
        self.height = max(int(height), 1)
        self.total_video_frames = max(int(total_video_frames), 0)
        self.start_frame = max(0, int(start_frame))
        self.max_frames = max(0, int(max_frames))
        self.chunk_seconds = max(2, int(chunk_seconds))
        self.sampling_stride = max(1, int(sampling_stride))
        self.adaptive_detection = bool(adaptive_detection)
        self.target_player_id = target_player_id

        if self.max_frames > 0:
            desired_end = self.start_frame + self.max_frames
            self.end_frame_limit = (
                min(self.total_video_frames, desired_end) if self.total_video_frames > 0 else desired_end
            )
        else:
            self.end_frame_limit = self.total_video_frames

        self.chunk_frame_span = max(int(round(self.fps * self.chunk_seconds)), self.sampling_stride)

        if self.tracker_type == "botsort":
            self.tracker: Any = BoTSORTTracker(
                lost_track_buffer=180,
                minimum_consecutive_frames=3,
                frame_rate=self.fps,
                enable_cmc=True,
                cmc_method="sparseOptFlow",
                track_activation_threshold=0.35,
                high_conf_det_threshold=0.25,
            )
        else:
            self.tracker = ByteTrackTracker(
                lost_track_buffer=180,
                minimum_consecutive_frames=3,
                frame_rate=self.fps,
                track_activation_threshold=0.35,
                high_conf_det_threshold=0.25,
            )

        self.players: dict[int, PlayerAccumulator] = {}
        self._tentative: dict[int, PlayerAccumulator] = {}
        self.id_alias_map: dict[int, int] = {}
        self._next_display_id: int = 1
        self.stitched_tracks_total: int = 0
        self.prev_hsv_hist: np.ndarray | None = None
        self.team_centroids_seeded: bool = False
        self.team_dark_centroid: float = 95.0
        self.team_white_centroid: float = 175.0
        self.calibration_brightness_pool: list[float] = []

        self.next_frame_idx: int = self.start_frame
        self.chunk_index: int = 0
        self.frames_decoded_total: int = 0
        self.frames_detected_total: int = 0
        self.frames_predicted_total: int = 0
        self.extra_det_triggers_total: int = 0
        self.total_compute_s: float = 0.0
        self.total_ball_detections: int = 0

        # Adaptive extra-detection state signals
        self._last_max_det_speed_kmh: float = 0.0
        self._last_ball_norm: list[float] | None = None
        self._last_ball_time_s: float = -10.0
        self._extra_det_cooldown: int = 0
        self._prev_lost_tracks_count: int = 0
        self._last_trigger_reason: str | None = None

        # Chunk persistence buffers (cleared on chunk commit)
        self._chunk_delta_positions: dict[str, list[list[Any]]] = {}
        self._chunk_delta_ball: list[list[float]] = []
        self._chunk_delta_action_centers: list[list[float]] = []
        self._chunk_delta_overlays: list[Any] = []
        self._chunk_ball_hits: int = 0
        self._chunk_detected_frames: int = 0

        # Continuous live frame-batch streaming buffers (cleared on pop_live_frame_batch)
        self._live_positions: dict[str, list[list[Any]]] = {}
        self._live_ball: list[list[float]] = []
        self._live_overlays: list[Any] = []
        self._last_emitted_time_s: float = 0.0
        self._last_emitted_frame_idx: int = self.start_frame - 1

    def calibrate_reference_frame(self, frame_bgr: np.ndarray, detector: Any) -> dict[str, Any]:
        """Extract team jersey centroids and pitch boundary from the reference frame."""
        with torch.inference_mode():
            predictions = detector(frame_bgr)
        if not predictions:
            return {"players_detected": 0, "seeded": False}

        raw = predictions[0].to_supervision()
        if len(raw) == 0 or raw.class_id is None:
            return {"players_detected": 0, "seeded": False}

        persons = raw[np.isin(raw.class_id, [0, 1])]
        pitch_y = _detect_pitch_y_start(frame_bgr, self.height)
        if len(persons) > 0 and pitch_y > 0:
            persons = persons[persons.xyxy[:, 3] > pitch_y]

        brightness_vals = [
            _sample_torso_brightness(frame_bgr, box, self.width, self.height) for box in persons.xyxy
        ]
        if len(brightness_vals) >= 4:
            self.team_dark_centroid, self.team_white_centroid = _seed_two_team_centroids(brightness_vals)
            self.team_centroids_seeded = True

        return {
            "players_detected": int(len(persons)),
            "pitch_y_start": pitch_y,
            "seeded": self.team_centroids_seeded,
            "team_dark_centroid": round(self.team_dark_centroid, 1),
            "team_white_centroid": round(self.team_white_centroid, 1),
        }

    def _classify_is_white(self, avg_brightness: float) -> bool:
        """Classify team using seeded 2-means split (fallback to mid-threshold)."""
        if self.team_centroids_seeded:
            split = (self.team_dark_centroid + self.team_white_centroid) / 2.0
        else:
            split = 132.0
        return avg_brightness >= split

    def _find_stitch_candidate(
        self,
        active_canonical_ids: set[int],
        foot_x_norm: float,
        foot_y_norm: float,
        brightness: float,
        app_hist: np.ndarray | None,
        current_time_sec: float,
    ) -> int | None:
        """Find a recently lost confirmed player matching this re-entering track."""
        entry_is_white = self._classify_is_white(brightness)
        best_tid: int | None = None
        best_score = 0.0

        for cand_tid, cand_acc in self.players.items():
            if cand_tid in active_canonical_ids:
                continue
            gap_s = current_time_sec - cand_acc.last_time_s
            if gap_s < 0.35 or gap_s > 12.0 or cand_acc.frames_active < 4:
                continue
            if self._classify_is_white(cand_acc.avg_brightness) != entry_is_white:
                continue

            ex, ey = cand_acc.last_norm_pos
            dist_norm = float(np.hypot(foot_x_norm - ex, foot_y_norm - ey))
            same_left = ex < 0.16 and foot_x_norm < 0.20 and abs(foot_y_norm - ey) < 0.30
            same_right = ex > 0.84 and foot_x_norm > 0.80 and abs(foot_y_norm - ey) < 0.30
            same_top = ey < 0.28 and foot_y_norm < 0.32 and abs(foot_x_norm - ex) < 0.30
            same_bottom = ey > 0.82 and foot_y_norm > 0.78 and abs(foot_x_norm - ex) < 0.30
            near_occlusion = dist_norm < 0.18
            if not (same_left or same_right or same_top or same_bottom or near_occlusion):
                continue

            hist_corr = 0.65
            if app_hist is not None and cand_acc.appearance_hist is not None:
                hist_corr = float(cv2.compareHist(cand_acc.appearance_hist, app_hist, cv2.HISTCMP_CORREL))
                if hist_corr < 0.50:
                    continue

            score = 0.65 * max(0.0, hist_corr) + 0.35 * max(0.0, 1.0 - dist_norm / 0.35)
            if score >= 0.55 and score > best_score:
                best_score = score
                best_tid = cand_tid

        return best_tid

    def _resolve_or_stitch_id(
        self,
        raw_tid: int,
        active_canonical_ids: set[int],
        foot_x_norm: float,
        foot_y_norm: float,
        brightness: float,
        app_hist: np.ndarray | None,
        current_time_sec: float,
    ) -> tuple[int, bool]:
        """Resolve an existing ID alias or stitch a re-entering player back to their lost ID."""
        if raw_tid in self.id_alias_map:
            return self.id_alias_map[raw_tid], False

        best_tid = self._find_stitch_candidate(
            active_canonical_ids, foot_x_norm, foot_y_norm, brightness, app_hist, current_time_sec
        )
        if best_tid is not None:
            self.id_alias_map[raw_tid] = best_tid
            self.stitched_tracks_total += 1
            return best_tid, True
        new_display_id = self._next_display_id
        self._next_display_id += 1
        self.id_alias_map[raw_tid] = new_display_id
        return new_display_id, False

    def merge_player_ids(self, source_id: int, target_id: int) -> bool:
        """Manually merge a split player ID into a target player ID in state."""
        if source_id == target_id or source_id not in self.players or target_id not in self.players:
            return False
        src = self.players.pop(source_id)
        dst = self.players[target_id]
        dst.frames_active += src.frames_active
        dst.total_dist_m += src.total_dist_m
        dst.top_speed_kmh = max(dst.top_speed_kmh, src.top_speed_kmh)
        dst.speed_sum_kmh += src.speed_sum_kmh
        dst.speed_count += src.speed_count
        dst.brightness_sum += src.brightness_sum
        dst.brightness_count += src.brightness_count
        dst.walk_frames += src.walk_frames
        dst.jog_frames += src.jog_frames
        dst.run_frames += src.run_frames
        dst.sprint_frames += src.sprint_frames
        dst.sprint_events = sorted(dst.sprint_events + src.sprint_events, key=lambda e: e["time_s"])
        dst.last_seen_frame = max(dst.last_seen_frame, src.last_seen_frame)
        if src.last_time_s > dst.last_time_s:
            dst.last_time_s = src.last_time_s
            dst.last_pos = src.last_pos
            dst.last_norm_pos = src.last_norm_pos
        self.id_alias_map[source_id] = target_id
        for k, v in list(self.id_alias_map.items()):
            if v == source_id:
                self.id_alias_map[k] = target_id
        return True

    def _check_scene_cut(self, frame_bgr: np.ndarray) -> bool:
        """Detect hard broadcast/replay camera cuts and reset CMC safely."""
        curr_hist = _compute_hsv_hist(frame_bgr)
        is_cut = False
        if self.prev_hsv_hist is not None:
            corr = float(cv2.compareHist(self.prev_hsv_hist, curr_hist, cv2.HISTCMP_CORREL))
            if corr < 0.55:
                is_cut = True
                if self.tracker_type == "botsort" and self.tracker.cmc is not None:
                    self.tracker.cmc.reset()
        self.prev_hsv_hist = curr_hist
        return is_cut

    def _should_run_extra_detection(self, is_scene_cut: bool) -> str | None:
        """Evaluate whether an intermediate frame warrants event-triggered RF-DETR inference."""
        if not self.adaptive_detection or self.sampling_stride <= 1:
            return None

        if is_scene_cut:
            self._extra_det_cooldown = 1
            return "scene_cut"

        # Cool down between adaptive triggers so scheduled sampling keeps throughput high
        if self._extra_det_cooldown > 0:
            self._extra_det_cooldown -= 1
            return None

        reason: str | None = None
        if self.tracker_type == "botsort":
            curr_lost = getattr(self.tracker, "last_lost_tracks_count", 0)
            lost_increased = curr_lost > self._prev_lost_tracks_count
            self._prev_lost_tracks_count = curr_lost

            if lost_increased:
                reason = "occlusion_recovery"
            elif getattr(self.tracker, "last_match_min_margin", 1.0) < 0.05:
                reason = "id_ambiguity"
            elif getattr(self.tracker, "last_low_conf_ratio", 0.0) > 0.35:
                reason = "low_confidence"
            elif getattr(self.tracker, "last_cmc_shift_norm", 0.0) > 18.0:
                reason = "rapid_camera_pan"

        if reason is None and self._last_max_det_speed_kmh > 30.0:
            reason = "high_speed_sprint"

        if reason is None and getattr(self.tracker, "tracks", None):
            active_boxes = [t.get_state_bbox() for t in self.tracker.tracks if t.tracker_id != -1]
            if len(active_boxes) >= 3:
                box_arr = np.array(active_boxes, dtype=np.float32)
                _, overlap_pairs = _max_pairwise_iou(box_arr)
                if overlap_pairs >= 3:
                    reason = "player_overlap"
                elif getattr(self.tracker, "last_cmc_shift_norm", 0.0) > 10.0:
                    margin_px = self.width * 0.03
                    near_edge = np.any((box_arr[:, 0] < margin_px) | (box_arr[:, 2] > (self.width - margin_px)))
                    if near_edge:
                        reason = "border_entry"

        if reason is not None:
            self._extra_det_cooldown = 2
        return reason

    def process_step(self, frame_bgr: np.ndarray, frame_idx: int, detector: Any) -> dict[str, Any]:
        """Run either scheduled/triggered RF-DETR+BoT-SORT OR continuous tracker prediction."""
        is_cut = self._check_scene_cut(frame_bgr)
        rel_idx = frame_idx - self.start_frame
        is_scheduled = rel_idx % self.sampling_stride == 0

        if is_scheduled:
            self._last_trigger_reason = None
            return self.process_detection_frame(frame_bgr, frame_idx, detector, mode_reason="scheduled")

        trigger_reason = self._should_run_extra_detection(is_cut)
        if trigger_reason is not None:
            self.extra_det_triggers_total += 1
            self._last_trigger_reason = trigger_reason
            return self.process_detection_frame(frame_bgr, frame_idx, detector, mode_reason=trigger_reason)

        self._last_trigger_reason = None
        return self.process_tracking_frame(frame_bgr, frame_idx)

    def process_detection_frame(
        self, frame_bgr: np.ndarray, frame_idx: int, detector: Any, *, mode_reason: str = "scheduled"
    ) -> dict[str, Any]:
        """Run full RF-DETR inference, BoT-SORT association, and confirmed physical analytics."""
        current_time_sec = round(frame_idx / self.fps, 3)

        with torch.inference_mode():
            predictions = detector(frame_bgr)

        ball_norm: list[float] | None = None
        if not predictions:
            detections = sv.Detections.empty()
        else:
            raw_detections = predictions[0].to_supervision()
            if len(raw_detections) > 0 and raw_detections.class_id is not None:
                ball_mask = np.isin(raw_detections.class_id, [32, 36, 37]) & (raw_detections.confidence > 0.10)
                if np.any(ball_mask):
                    ball_dets = raw_detections[ball_mask]
                    best_idx = int(np.argmax(ball_dets.confidence))
                    bbox = ball_dets.xyxy[best_idx]
                    bx_norm = round(float((bbox[0] + bbox[2]) / 2.0) / self.width, 4)
                    by_norm = round(float((bbox[1] + bbox[3]) / 2.0) / self.height, 4)
                    ball_norm = [bx_norm, by_norm]
                    self._last_ball_norm = ball_norm
                    self._last_ball_time_s = current_time_sec
                    pt = [round(current_time_sec, 2), bx_norm, by_norm]
                    self._chunk_delta_ball.append(pt)
                    self._live_ball.append(pt)
                    self._chunk_ball_hits += 1
                    self.total_ball_detections += 1

                detections = raw_detections[np.isin(raw_detections.class_id, [0, 1])]
                if len(detections) > 0:
                    pitch_y_start = _detect_pitch_y_start(frame_bgr, self.height)
                    min_box_h = max(18.0, self.height * 0.03)
                    box_heights = detections.xyxy[:, 3] - detections.xyxy[:, 1]
                    pitch_mask = (detections.xyxy[:, 3] > (pitch_y_start + int(self.height * 0.01))) & (
                        box_heights >= min_box_h
                    )
                    if detections.confidence is not None:
                        pitch_mask &= detections.confidence >= 0.25
                    detections = detections[pitch_mask]
            else:
                detections = sv.Detections.empty()

        if self.tracker_type == "botsort":
            tracked = self.tracker.update(detections, frame=frame_bgr, timestamp=current_time_sec)
        else:
            tracked = self.tracker.update(detections, timestamp=current_time_sec)

        if len(tracked) > 0:
            cx_mean = float(np.mean((tracked.xyxy[:, 0] + tracked.xyxy[:, 2]) / 2.0))
            cy_mean = float(np.mean((tracked.xyxy[:, 1] + tracked.xyxy[:, 3]) / 2.0))
            self._chunk_delta_action_centers.append(
                [round(current_time_sec, 2), round(cx_mean / self.width, 4), round(cy_mean / self.height, 4)]
            )

        overlay_boxes: list[list[Any]] = []
        frame_max_speed = 0.0

        if tracked.tracker_id is not None:
            active_canonical_ids: set[int] = {
                self.id_alias_map.get(int(t), int(t))
                for t in tracked.tracker_id
                if int(t) != -1 and (int(t) in self.id_alias_map or int(t) in self.players)
            }
            for box, tid in zip(tracked.xyxy, tracked.tracker_id):
                raw_tid_int = int(tid)
                if raw_tid_int == -1:
                    continue

                cx = float((box[0] + box[2]) / 2.0)
                cy = float((box[1] + box[3]) / 2.0)
                foot_x_norm = round(cx / self.width, 4)
                foot_y_norm = round(float(box[3]) / self.height, 4)
                box_h = float(box[3] - box[1])
                brightness = _sample_torso_brightness(frame_bgr, box, self.width, self.height)
                app_hist = _compute_player_appearance_hist(frame_bgr, box, self.width, self.height)

                if not self.team_centroids_seeded:
                    self.calibration_brightness_pool.append(brightness)
                    if len(self.calibration_brightness_pool) >= 16:
                        self.team_dark_centroid, self.team_white_centroid = _seed_two_team_centroids(
                            self.calibration_brightness_pool
                        )
                        self.team_centroids_seeded = True
                        self.calibration_brightness_pool.clear()

                if raw_tid_int in self.id_alias_map:
                    tid_int = self.id_alias_map[raw_tid_int]
                    just_stitched = False
                else:
                    tent = self._tentative.get(raw_tid_int)
                    if tent is None:
                        tent = PlayerAccumulator(
                            player_id=raw_tid_int,
                            first_seen_frame=frame_idx,
                            last_seen_frame=frame_idx,
                            first_seen_s=current_time_sec,
                            last_time_s=current_time_sec,
                            last_pos=(cx, cy),
                            last_norm_pos=(foot_x_norm, foot_y_norm),
                            appearance_hist=app_hist,
                        )
                        tent.append_height(box_h)
                        tent.brightness_sum = brightness
                        tent.brightness_count = 1
                        tent.walk_frames = 1
                        tent.speed_window.append(0.0)
                        tent.speed_count = 1
                        tent.append_path_point(foot_x_norm, foot_y_norm)
                        self._tentative[raw_tid_int] = tent
                        continue

                    tent.frames_active += 1
                    tent.last_seen_frame = frame_idx
                    tent.last_time_s = current_time_sec
                    tent.last_pos = (cx, cy)
                    tent.last_norm_pos = (foot_x_norm, foot_y_norm)
                    tent.append_height(box_h)
                    tent.brightness_sum += brightness
                    tent.brightness_count += 1
                    if app_hist is not None:
                        if tent.appearance_hist is None:
                            tent.appearance_hist = app_hist
                        else:
                            blended = 0.85 * tent.appearance_hist + 0.15 * app_hist
                            cv2.normalize(blended, blended, alpha=1.0, beta=0.0, norm_type=cv2.NORM_L1)
                            tent.appearance_hist = blended
                    tent.append_path_point(foot_x_norm, foot_y_norm)

                    if tent.frames_active < MIN_CONFIRM_DETECTIONS:
                        continue

                    # Graduated from probation: stitch to lost player or assign clean sequential ID
                    self._tentative.pop(raw_tid_int, None)
                    best_tid = self._find_stitch_candidate(
                        active_canonical_ids,
                        foot_x_norm,
                        foot_y_norm,
                        tent.avg_brightness,
                        tent.appearance_hist,
                        current_time_sec,
                    )
                    if best_tid is not None:
                        self.id_alias_map[raw_tid_int] = best_tid
                        self.stitched_tracks_total += 1
                        tid_int = best_tid
                        just_stitched = True
                    else:
                        tid_int = self._next_display_id
                        self._next_display_id += 1
                        tent.player_id = tid_int
                        self.id_alias_map[raw_tid_int] = tid_int
                        self.players[tid_int] = tent
                        just_stitched = True

                active_canonical_ids.add(tid_int)
                if self.target_player_id is not None and tid_int != self.target_player_id:
                    continue

                acc = self.players.get(tid_int)
                if acc is None:
                    acc = PlayerAccumulator(
                        player_id=tid_int,
                        first_seen_frame=frame_idx,
                        last_seen_frame=frame_idx,
                        first_seen_s=current_time_sec,
                        last_time_s=current_time_sec,
                        last_pos=(cx, cy),
                        last_norm_pos=(foot_x_norm, foot_y_norm),
                        appearance_hist=app_hist,
                    )
                    acc.append_height(box_h)
                    acc.brightness_sum = brightness
                    acc.brightness_count = 1
                    acc.walk_frames = 1
                    acc.speed_window.append(0.0)
                    acc.speed_count = 1
                    acc.append_path_point(foot_x_norm, foot_y_norm)
                    self.players[tid_int] = acc
                else:
                    acc.frames_active += 1
                    acc.last_seen_frame = frame_idx
                    acc.append_height(box_h)
                    acc.brightness_sum += brightness
                    acc.brightness_count += 1
                    acc.last_norm_pos = (foot_x_norm, foot_y_norm)
                    if app_hist is not None:
                        if acc.appearance_hist is None:
                            acc.appearance_hist = app_hist
                        else:
                            blended = 0.85 * acc.appearance_hist + 0.15 * app_hist
                            cv2.normalize(blended, blended, alpha=1.0, beta=0.0, norm_type=cv2.NORM_L1)
                            acc.appearance_hist = blended

                    dt = max(current_time_sec - acc.last_time_s, 1.0 / self.fps)
                    if just_stitched or dt > 1.2:
                        # Reset baseline position after off-screen gap so teleport distance isn't added
                        acc.last_pos = (cx, cy)
                        acc.last_time_s = current_time_sec
                        acc.append_path_point(foot_x_norm, foot_y_norm)
                    else:
                        # Confirmed physical distance & speed using exact elapsed dt
                        median_h = float(np.median(acc.height_samples))
                        m_per_px = 1.78 / max(median_h, 20.0)

                        dist_px = float(np.hypot(cx - acc.last_pos[0], cy - acc.last_pos[1]))
                        dist_m = dist_px * m_per_px
                        raw_speed_kmh = (dist_m / dt) * 3.6

                        if raw_speed_kmh > MAX_SPRINT_KMH:
                            speed_kmh = acc.last_valid_speed
                            max_plausible_dist = (MAX_SPRINT_KMH / 3.6) * dt
                            acc.total_dist_m += min(dist_m, max_plausible_dist)
                        else:
                            # Clamp physically impossible single-step speed spikes from box jitter
                            max_delta = max(4.0, MAX_ACCEL_KMH_PER_S * dt)
                            if acc.frames_active > 2 and raw_speed_kmh > acc.last_valid_speed + max_delta:
                                speed_kmh = acc.last_valid_speed + max_delta
                            else:
                                speed_kmh = raw_speed_kmh
                            acc.last_valid_speed = speed_kmh
                            acc.total_dist_m += dist_m

                        acc.last_pos = (cx, cy)
                        acc.last_time_s = current_time_sec
                        acc.speed_window.append(speed_kmh)
                        smoothed_spd = float(sum(acc.speed_window) / len(acc.speed_window))
                        frame_max_speed = max(frame_max_speed, smoothed_spd)

                        acc.top_speed_kmh = max(acc.top_speed_kmh, smoothed_spd)
                        acc.speed_sum_kmh += smoothed_spd
                        acc.speed_count += 1

                        if smoothed_spd < 7.2:
                            acc.walk_frames += 1
                        elif smoothed_spd < 14.4:
                            acc.jog_frames += 1
                        elif smoothed_spd < SPRINT_THRESHOLD_KMH:
                            acc.run_frames += 1
                        else:
                            acc.sprint_frames += 1

                        if smoothed_spd >= SPRINT_THRESHOLD_KMH:
                            if not acc.is_sprinting:
                                if acc.sprint_events and (current_time_sec - acc.last_sprint_event_s) < SPRINT_COOLDOWN_S:
                                    acc.sprint_events[-1]["speed_kmh"] = max(
                                        acc.sprint_events[-1]["speed_kmh"], round(smoothed_spd, 1)
                                    )
                                else:
                                    acc.sprint_events.append(
                                        {"time_s": round(current_time_sec, 2), "speed_kmh": round(smoothed_spd, 1)}
                                    )
                                acc.is_sprinting = True
                            elif acc.sprint_events:
                                acc.sprint_events[-1]["speed_kmh"] = max(
                                    acc.sprint_events[-1]["speed_kmh"], round(smoothed_spd, 1)
                                )
                            acc.last_sprint_event_s = current_time_sec
                        elif smoothed_spd < SPRINT_HYSTERESIS_KMH:
                            acc.is_sprinting = False

                        acc.append_path_point(foot_x_norm, foot_y_norm)

                if current_time_sec - acc.last_radar_emit_s >= RADAR_EMIT_MIN_INTERVAL_S or acc.last_radar_emit_s < 0:
                    acc.last_radar_emit_s = current_time_sec
                    radar_pt = [round(current_time_sec, 2), foot_x_norm, foot_y_norm, 1]
                    self._chunk_delta_positions.setdefault(str(tid_int), []).append(radar_pt)
                    self._live_positions.setdefault(str(tid_int), []).append(radar_pt)

                is_white = 1 if self._classify_is_white(acc.avg_brightness) else 0
                # Format: [tid, is_white, x1, y1, x2, y2, state (1=confirmed det, 0=predicted)]
                overlay_boxes.append(
                    [
                        tid_int,
                        is_white,
                        round(float(box[0]) / self.width, 4),
                        round(float(box[1]) / self.height, 4),
                        round(float(box[2]) / self.width, 4),
                        round(float(box[3]) / self.height, 4),
                        1,
                    ]
                )

        # Prune stale tentative tracks that disappeared before confirming
        if self._tentative:
            for stale_tid in [
                k for k, t in self._tentative.items() if (current_time_sec - t.last_time_s) > 3.0
            ]:
                self._tentative.pop(stale_tid, None)

        self._last_max_det_speed_kmh = frame_max_speed
        frame_rec = [round(current_time_sec, 2), overlay_boxes, ball_norm, 1, mode_reason]
        self._chunk_delta_overlays.append(frame_rec)
        self._live_overlays.append(frame_rec)
        self._chunk_detected_frames += 1
        self.frames_detected_total += 1
        self._last_emitted_time_s = current_time_sec
        self._last_emitted_frame_idx = frame_idx
        return {"mode": "det", "reason": mode_reason, "time_s": current_time_sec, "boxes": len(overlay_boxes)}

    def process_tracking_frame(self, frame_bgr: np.ndarray, frame_idx: int) -> dict[str, Any]:
        """Run fast Kalman + CMC tracking prediction without RF-DETR or polluting physical metrics."""
        current_time_sec = round(frame_idx / self.fps, 3)

        if self.tracker_type == "botsort":
            predicted = self.tracker.predict_and_compensate(frame=frame_bgr, timestamp=current_time_sec)
        else:
            # ByteTrack lightweight state extrapolation without aging occlusion buffers
            pred_boxes = []
            pred_ids = []
            for t in self.tracker.tracks:
                if t.tracker_id != -1 and t.time_since_update == 0:
                    pred_boxes.append(t.get_state_bbox())
                    pred_ids.append(t.tracker_id)
            if pred_boxes:
                predicted = sv.Detections(xyxy=np.array(pred_boxes, dtype=np.float32))
                predicted.tracker_id = np.array(pred_ids, dtype=int)
            else:
                predicted = sv.Detections.empty()
                predicted.tracker_id = np.array([], dtype=int)

        overlay_boxes: list[list[Any]] = []
        if predicted.tracker_id is not None:
            for box, tid in zip(predicted.xyxy, predicted.tracker_id):
                raw_tid_int = int(tid)
                if raw_tid_int == -1:
                    continue
                tid_int = self.id_alias_map.get(raw_tid_int, raw_tid_int)
                if self.target_player_id is not None and tid_int != self.target_player_id:
                    continue
                acc = self.players.get(tid_int)
                if acc is None:
                    continue

                cx = float((box[0] + box[2]) / 2.0)
                foot_x_norm = round(min(1.0, max(0.0, cx / self.width)), 4)
                foot_y_norm = round(min(1.0, max(0.0, float(box[3]) / self.height)), 4)

                # Visual-only 5 Hz radar update tagged as predicted (0); does NOT change total_dist_m or speeds!
                if current_time_sec - acc.last_radar_emit_s >= RADAR_EMIT_MIN_INTERVAL_S:
                    acc.last_radar_emit_s = current_time_sec
                    radar_pt = [round(current_time_sec, 2), foot_x_norm, foot_y_norm, 0]
                    self._chunk_delta_positions.setdefault(str(tid_int), []).append(radar_pt)
                    self._live_positions.setdefault(str(tid_int), []).append(radar_pt)

                is_white = 1 if self._classify_is_white(acc.avg_brightness) else 0
                overlay_boxes.append(
                    [
                        tid_int,
                        is_white,
                        round(min(1.0, max(0.0, float(box[0]) / self.width)), 4),
                        round(min(1.0, max(0.0, float(box[1]) / self.height)), 4),
                        round(min(1.0, max(0.0, float(box[2]) / self.width)), 4),
                        round(min(1.0, max(0.0, float(box[3]) / self.height)), 4),
                        0,
                    ]
                )

        # Carry recent ball hint softly only if seen within 0.25s
        ball_hint = self._last_ball_norm if (current_time_sec - self._last_ball_time_s) <= 0.25 else None
        frame_rec = [round(current_time_sec, 2), overlay_boxes, ball_hint, 0, "track_pred"]
        self._chunk_delta_overlays.append(frame_rec)
        self._live_overlays.append(frame_rec)
        self.frames_predicted_total += 1
        self._last_emitted_time_s = current_time_sec
        self._last_emitted_frame_idx = frame_idx
        return {"mode": "pred", "reason": "track_pred", "time_s": current_time_sec, "boxes": len(overlay_boxes)}

    def build_players_summary(self, current_frame_idx: int) -> list[dict[str, Any]]:
        """Compile FIFA-capped active player physical metrics up to current_frame_idx."""
        elapsed_video_s = max(0.5, (current_frame_idx - self.start_frame) / self.fps)
        if not self.team_centroids_seeded and len(self.players) >= 4:
            all_b = [p.avg_brightness for p in self.players.values()]
            self.team_dark_centroid, self.team_white_centroid = _seed_two_team_centroids(all_b)
            self.team_centroids_seeded = True

        eff_fps = self.fps / self.sampling_stride
        min_req_frames = max(2, min(int(eff_fps * 1.5), int(eff_fps * elapsed_video_s * 0.35)))
        min_req_dist = max(0.2, min(8.0, elapsed_video_s * 0.32))

        players_summary: list[dict[str, Any]] = []
        for tid, acc in self.players.items():
            if acc.frames_active < min_req_frames or acc.total_dist_m < min_req_dist:
                continue

            total_f = max(acc.walk_frames + acc.jog_frames + acc.run_frames + acc.sprint_frames, 1)
            avg_spd = acc.speed_sum_kmh / max(acc.speed_count, 1)
            is_white = self._classify_is_white(acc.avg_brightness)

            players_summary.append(
                {
                    "id": tid,
                    "team": "Team White" if is_white else "Team Dark",
                    "frames_active": acc.frames_active,
                    "distance_m": round(acc.total_dist_m, 1),
                    "top_speed_kmh": round(acc.top_speed_kmh, 1),
                    "avg_speed_kmh": round(avg_spd, 1),
                    "sprint_count": len(acc.sprint_events),
                    "sprint_events": acc.sprint_events[-25:],
                    "speed_zones": {
                        "walk_pct": round((acc.walk_frames / total_f) * 100.0, 1),
                        "jog_pct": round((acc.jog_frames / total_f) * 100.0, 1),
                        "run_pct": round((acc.run_frames / total_f) * 100.0, 1),
                        "sprint_pct": round((acc.sprint_frames / total_f) * 100.0, 1),
                    },
                    "positions_norm": acc.radar_path_norm,
                }
            )

        players_summary.sort(key=lambda x: (x["distance_m"], x["sprint_count"]), reverse=True)
        if len(players_summary) > 23:
            players_summary = players_summary[:23]
        return players_summary

    def pop_live_frame_batch(self, current_frame_idx: int, elapsed_compute_s: float) -> dict[str, Any] | None:
        """Pop accumulated micro-batch of frame overlays & radar points for real-time SSE emission."""
        if not self._live_overlays and not self._live_positions and not self._live_ball:
            return None

        total_span = max(1, (self.end_frame_limit - self.start_frame)) if self.end_frame_limit > self.start_frame else 1
        done_span = max(0, current_frame_idx - self.start_frame)
        progress_pct = round(min(100.0, (done_span / total_span) * 100.0), 1)
        overall_fps = round(self.frames_decoded_total / max(self.total_compute_s + elapsed_compute_s, 0.01), 1)

        batch = {
            "job_id": self.job_id,
            "horizon_frame": current_frame_idx,
            "horizon_s": round(current_frame_idx / self.fps, 2),
            "progress_pct": progress_pct,
            "processing_fps": overall_fps,
            "frames_detected": self.frames_detected_total,
            "frames_predicted": self.frames_predicted_total,
            "extra_triggers": self.extra_det_triggers_total,
            "last_trigger_reason": self._last_trigger_reason,
            "delta_overlays": self._live_overlays,
            "delta_time_positions": self._live_positions,
            "delta_ball": self._live_ball,
        }
        self._live_overlays = []
        self._live_positions = {}
        self._live_ball = []
        return batch

    def build_metrics_snapshot(self, current_frame_idx: int, elapsed_compute_s: float) -> dict[str, Any]:
        """Build throttled 1 Hz physical & tactical leaderboard update."""
        players_summary = self.build_players_summary(current_frame_idx)
        total_span = max(1, (self.end_frame_limit - self.start_frame)) if self.end_frame_limit > self.start_frame else 1
        done_span = max(0, current_frame_idx - self.start_frame)
        progress_pct = round(min(100.0, (done_span / total_span) * 100.0), 1)
        overall_fps = round(self.frames_decoded_total / max(self.total_compute_s + elapsed_compute_s, 0.01), 1)

        return {
            "job_id": self.job_id,
            "horizon_s": round(current_frame_idx / self.fps, 2),
            "progress_pct": progress_pct,
            "processing_fps": overall_fps,
            "frames_detected": self.frames_detected_total,
            "frames_predicted": self.frames_predicted_total,
            "extra_triggers": self.extra_det_triggers_total,
            "total_players_tracked": len(players_summary),
            "players": players_summary,
        }

    def finalize_chunk_payload(self, chunk_start_frame: int, chunk_end_frame: int, chunk_compute_s: float) -> dict[str, Any]:
        """Persist chunk analytics snapshot, enforce FIFA roster cap, and reset chunk buffers."""
        self.total_compute_s += chunk_compute_s
        players_summary = self.build_players_summary(chunk_end_frame)

        allowed_ids = {str(p["id"]) for p in players_summary}
        filtered_delta_positions = {
            tid_str: pts for tid_str, pts in self._chunk_delta_positions.items() if tid_str in allowed_ids
        }

        if self._chunk_ball_hits >= max(2, int(max(self._chunk_detected_frames, 1) * 0.08)):
            delta_ball = sorted(self._chunk_delta_ball, key=lambda x: x[0])
        else:
            delta_ball = self._chunk_delta_action_centers[::2] if self._chunk_delta_action_centers else []

        overall_fps = round(self.frames_decoded_total / max(self.total_compute_s, 0.01), 1)
        total_span = max(1, (self.end_frame_limit - self.start_frame)) if self.end_frame_limit > self.start_frame else 1
        done_span = max(0, chunk_end_frame - self.start_frame)
        progress_pct = round(min(100.0, (done_span / total_span) * 100.0), 1)

        payload: dict[str, Any] = {
            "job_id": self.job_id,
            "chunk_index": self.chunk_index,
            "chunk_start_frame": chunk_start_frame,
            "chunk_end_frame": chunk_end_frame,
            "chunk_start_s": round(chunk_start_frame / self.fps, 2),
            "chunk_end_s": round(chunk_end_frame / self.fps, 2),
            "horizon_s": round(chunk_end_frame / self.fps, 2),
            "progress_pct": progress_pct,
            "frames_decoded": self.frames_decoded_total,
            "frames_detected": self.frames_detected_total,
            "frames_predicted": self.frames_predicted_total,
            "extra_triggers": self.extra_det_triggers_total,
            "processing_fps": overall_fps,
            "total_players_tracked": len(players_summary),
            "players": players_summary,
            "delta_time_positions": filtered_delta_positions,
            "delta_ball": delta_ball,
            "delta_overlays": self._chunk_delta_overlays,
        }

        self._chunk_delta_positions = {}
        self._chunk_delta_ball = []
        self._chunk_delta_action_centers = []
        self._chunk_delta_overlays = []
        self._chunk_ball_hits = 0
        self._chunk_detected_frames = 0
        self.chunk_index += 1
        return payload
