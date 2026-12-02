//! Pure-Rust Football Analytics Engine matching `backend/pipeline/chunk_processor.py`.
//!
//! Includes pitch-only filtering, 2-means team jersey classification, 4-frame hidden
//! probation, clean sequential Display IDs (`#1..#23`), edge+HSV Auto Track Stitching,
//! speed smoothing + acceleration cap, 2s sprint cooldown, and MessagePack checkpoints.

use std::collections::{HashMap, HashSet, VecDeque};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::detector::{Detection, RfDetrDetector};
use crate::tracker::{FootballTracker, TrackerKind};

pub const MAX_SPRINT_KMH: f32 = 38.0;
pub const SPRINT_THRESHOLD_KMH: f32 = 21.0;
pub const SPRINT_HYSTERESIS_KMH: f32 = 18.0;
pub const SPRINT_COOLDOWN_S: f64 = 2.0;
pub const MAX_ACCEL_KMH_PER_S: f32 = 18.0;
pub const MIN_CONFIRM_DETECTIONS: usize = 4;
pub const MAX_RADAR_PATH_POINTS: usize = 1000;
pub const RADAR_EMIT_MIN_INTERVAL_S: f64 = 0.18;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SprintEvent {
    pub time_s: f64,
    pub speed_kmh: f64,
}

#[inline]
fn round1(v: f32) -> f64 {
    ((v as f64) * 10.0).round() / 10.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlayerAccumulator {
    pub player_id: i64,
    pub first_seen_frame: usize,
    pub last_seen_frame: usize,
    pub first_seen_s: f64,
    pub last_time_s: f64,
    pub last_pos: (f32, f32),
    pub height_samples: Vec<f32>,
    pub total_dist_m: f32,
    pub last_valid_speed: f32,
    pub speed_window: VecDeque<f32>,
    pub top_speed_kmh: f32,
    pub speed_sum_kmh: f32,
    pub speed_count: usize,
    pub brightness_sum: f32,
    pub brightness_count: usize,
    pub walk_frames: usize,
    pub jog_frames: usize,
    pub run_frames: usize,
    pub sprint_frames: usize,
    pub frames_active: usize,
    pub is_sprinting: bool,
    pub last_sprint_event_s: f64,
    pub sprint_events: Vec<SprintEvent>,
    pub last_radar_emit_s: f64,
    pub radar_path_norm: Vec<[f32; 2]>,
    pub last_norm_pos: (f32, f32),
    pub appearance_hist: Option<Vec<f32>>,
}

impl PlayerAccumulator {
    pub fn new(
        player_id: i64,
        frame_idx: usize,
        time_s: f64,
        pos: (f32, f32),
        norm_pos: (f32, f32),
        box_h: f32,
        brightness: f32,
        app_hist: Option<Vec<f32>>,
    ) -> Self {
        let mut sw = VecDeque::with_capacity(5);
        sw.push_back(0.0);
        let mut acc = Self {
            player_id,
            first_seen_frame: frame_idx,
            last_seen_frame: frame_idx,
            first_seen_s: time_s,
            last_time_s: time_s,
            last_pos: pos,
            height_samples: Vec::with_capacity(60),
            total_dist_m: 0.0,
            last_valid_speed: 0.0,
            speed_window: sw,
            top_speed_kmh: 0.0,
            speed_sum_kmh: 0.0,
            speed_count: 1,
            brightness_sum: brightness,
            brightness_count: 1,
            walk_frames: 1,
            jog_frames: 0,
            run_frames: 0,
            sprint_frames: 0,
            frames_active: 1,
            is_sprinting: false,
            last_sprint_event_s: -10.0,
            sprint_events: Vec::new(),
            last_radar_emit_s: -1.0,
            radar_path_norm: Vec::new(),
            last_norm_pos: norm_pos,
            appearance_hist: app_hist,
        };
        acc.append_height(box_h);
        acc.append_path_point(norm_pos.0, norm_pos.1);
        acc
    }

    pub fn append_height(&mut self, h: f32) {
        if self.height_samples.len() < 60 {
            self.height_samples.push(h);
        } else if self.frames_active.is_multiple_of(10) {
            let idx = (self.frames_active / 10) % 60;
            self.height_samples[idx] = h;
        }
    }

    pub fn append_path_point(&mut self, x_norm: f32, y_norm: f32) {
        self.radar_path_norm.push([(x_norm * 1000.0).round() / 1000.0, (y_norm * 1000.0).round() / 1000.0]);
        if self.radar_path_norm.len() > MAX_RADAR_PATH_POINTS {
            self.radar_path_norm = self.radar_path_norm.iter().step_by(2).cloned().collect();
        }
    }

    pub fn avg_brightness(&self) -> f32 {
        self.brightness_sum / (self.brightness_count.max(1) as f32)
    }

    pub fn median_height(&self) -> f32 {
        if self.height_samples.is_empty() {
            return 60.0;
        }
        let mut s = self.height_samples.clone();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        s[s.len() / 2]
    }
}

/// Convert RGB [0..255] to OpenCV-compatible HSV (`H: 0..179`, `S: 0..255`, `V: 0..255`).
#[inline]
fn rgb_to_hsv_cv(r: u8, g: u8, b: u8) -> (u8, u8, u8) {
    let rf = r as f32 / 255.0;
    let gf = g as f32 / 255.0;
    let bf = b as f32 / 255.0;
    let max = rf.max(gf).max(bf);
    let min = rf.min(gf).min(bf);
    let diff = max - min;

    let mut h = if diff <= 1e-6 {
        0.0
    } else if (max - rf).abs() < 1e-6 {
        60.0 * (((gf - bf) / diff) % 6.0)
    } else if (max - gf).abs() < 1e-6 {
        60.0 * (((bf - rf) / diff) + 2.0)
    } else {
        60.0 * (((rf - gf) / diff) + 4.0)
    };
    if h < 0.0 {
        h += 360.0;
    }
    let s = if max <= 1e-6 { 0.0 } else { diff / max };
    ((h * 0.5).round().clamp(0.0, 179.0) as u8, (s * 255.0).round().clamp(0.0, 255.0) as u8, (max * 255.0).round().clamp(0.0, 255.0) as u8)
}

/// Locate the upper vertical boundary of the green pitch grass.
pub fn detect_pitch_y_start(rgb: &[u8], width: usize, height: usize) -> usize {
    let stride = 4usize; // fast subsampled scan
    for y in (0..height).step_by(2) {
        let mut green = 0usize;
        let mut total = 0usize;
        let row_off = y * width * 3;
        for x in (0..width).step_by(stride) {
            let p = row_off + x * 3;
            let (h, s, v) = rgb_to_hsv_cv(rgb[p], rgb[p + 1], rgb[p + 2]);
            if (30..=90).contains(&h) && s >= 35 && v >= 35 {
                green += 1;
            }
            total += 1;
        }
        if total > 0 && (green as f32 / total as f32) > 0.40 {
            return y;
        }
    }
    (height as f32 * 0.15) as usize
}

/// Compute perceived luminance of a player's upper-middle jersey crop.
pub fn sample_torso_brightness(rgb: &[u8], box_xyxy: [f32; 4], width: usize, height: usize) -> f32 {
    let box_h = box_xyxy[3] - box_xyxy[1];
    let box_w = box_xyxy[2] - box_xyxy[0];
    let y1 = (box_xyxy[1] + box_h * 0.20).max(0.0) as usize;
    let y2 = ((box_xyxy[1] + box_h * 0.50).min(height as f32)) as usize;
    let x1 = (box_xyxy[0] + box_w * 0.30).max(0.0) as usize;
    let x2 = ((box_xyxy[0] + box_w * 0.70).min(width as f32)) as usize;
    if y2 <= y1 || x2 <= x1 {
        return 128.0;
    }
    let mut sum = 0.0_f64;
    let mut cnt = 0usize;
    for y in y1..y2 {
        let row_off = y * width * 3;
        for x in x1..x2 {
            let p = row_off + x * 3;
            sum += 0.299 * rgb[p] as f64 + 0.587 * rgb[p + 1] as f64 + 0.114 * rgb[p + 2] as f64;
            cnt += 1;
        }
    }
    if cnt == 0 { 128.0 } else { (sum / cnt as f64) as f32 }
}

/// Compute L1-normalized 16x8 HS color histogram of a player's torso+shorts crop.
pub fn compute_player_appearance_hist(rgb: &[u8], box_xyxy: [f32; 4], width: usize, height: usize) -> Option<Vec<f32>> {
    let box_h = box_xyxy[3] - box_xyxy[1];
    let box_w = box_xyxy[2] - box_xyxy[0];
    let y1 = (box_xyxy[1] + box_h * 0.15).max(0.0) as usize;
    let y2 = ((box_xyxy[1] + box_h * 0.80).min(height as f32)) as usize;
    let x1 = (box_xyxy[0] + box_w * 0.20).max(0.0) as usize;
    let x2 = ((box_xyxy[0] + box_w * 0.80).min(width as f32)) as usize;
    if y2 <= y1 + 4 || x2 <= x1 + 4 {
        return None;
    }
    let mut hist = vec![0.0_f32; 16 * 8];
    let mut total = 0.0_f32;
    for y in (y1..y2).step_by(2) {
        let row_off = y * width * 3;
        for x in (x1..x2).step_by(2) {
            let p = row_off + x * 3;
            let (h, s, _) = rgb_to_hsv_cv(rgb[p], rgb[p + 1], rgb[p + 2]);
            let h_bin = ((h as usize * 16) / 180).min(15);
            let s_bin = ((s as usize * 8) / 256).min(7);
            hist[h_bin * 8 + s_bin] += 1.0;
            total += 1.0;
        }
    }
    if total <= 0.0 {
        return None;
    }
    for v in &mut hist {
        *v /= total;
    }
    Some(hist)
}

/// Compute normalized 16x16 HS histogram over a downsampled grid for scene-cut detection.
fn compute_scene_hsv_hist(rgb: &[u8], width: usize, height: usize) -> Vec<f32> {
    let mut hist = vec![0.0_f32; 256];
    let step_y = (height / 64).max(1);
    let step_x = (width / 64).max(1);
    let mut total = 0.0_f32;
    for y in (0..height).step_by(step_y) {
        let row_off = y * width * 3;
        for x in (0..width).step_by(step_x) {
            let p = row_off + x * 3;
            let (h, s, _) = rgb_to_hsv_cv(rgb[p], rgb[p + 1], rgb[p + 2]);
            let hb = ((h as usize * 16) / 180).min(15);
            let sb = ((s as usize * 16) / 256).min(15);
            hist[hb * 16 + sb] += 1.0;
            total += 1.0;
        }
    }
    if total > 0.0 {
        for v in &mut hist {
            *v /= total;
        }
    }
    hist
}

/// OpenCV `HISTCMP_CORREL` Pearson correlation between two equal-length histograms.
pub fn compare_hist_correl(h1: &[f32], h2: &[f32]) -> f32 {
    let n = h1.len().min(h2.len());
    if n == 0 {
        return 0.0;
    }
    let mean1 = h1[..n].iter().sum::<f32>() / n as f32;
    let mean2 = h2[..n].iter().sum::<f32>() / n as f32;
    let mut num = 0.0_f64;
    let mut d1 = 0.0_f64;
    let mut d2 = 0.0_f64;
    for i in 0..n {
        let a = (h1[i] - mean1) as f64;
        let b = (h2[i] - mean2) as f64;
        num += a * b;
        d1 += a * a;
        d2 += b * b;
    }
    let denom = (d1 * d2).sqrt();
    if denom <= 1e-12 { 0.0 } else { (num / denom) as f32 }
}

/// 1D 2-means split separating dark vs light jersey brightness.
pub fn seed_two_team_centroids(values: &[f32]) -> (f32, f32) {
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = sorted.len();
    let mut c_dark = sorted[n / 4];
    let mut c_white = sorted[(3 * n) / 4];
    if (c_white - c_dark).abs() < 5.0 {
        let med = sorted[n / 2];
        return ((med - 20.0).max(0.0), (med + 20.0).min(255.0));
    }
    for _ in 0..8 {
        let (mut sum_w, mut cnt_w, mut sum_d, mut cnt_d) = (0.0_f32, 0usize, 0.0_f32, 0usize);
        for &v in values {
            if (v - c_white).abs() <= (v - c_dark).abs() {
                sum_w += v;
                cnt_w += 1;
            } else {
                sum_d += v;
                cnt_d += 1;
            }
        }
        if cnt_w > 0 {
            c_white = sum_w / cnt_w as f32;
        }
        if cnt_d > 0 {
            c_dark = sum_d / cnt_d as f32;
        }
    }
    (c_dark.min(c_white), c_dark.max(c_white))
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BallTrackerState {
    pub x: f32,
    pub y: f32,
    pub vx: f32,
    pub vy: f32,
    pub has_ball: bool,
    pub last_seen_s: f64,
    pub lost_frames: usize,
    pub possessor_id: Option<i64>,
    pub pending_jump: Option<(f32, f32, usize)>,
}

#[derive(Serialize, Deserialize)]
pub struct MatchAnalyticsState {
    pub job_id: String,
    pub source_video_path: String,
    pub tracker_type: String,
    pub fps: f64,
    pub width: usize,
    pub height: usize,
    pub total_video_frames: usize,
    pub start_frame: usize,
    pub end_frame_limit: usize,
    pub max_frames: usize,
    pub chunk_seconds: usize,
    pub sampling_stride: usize,
    pub adaptive_detection: bool,
    pub target_player_id: Option<i64>,
    pub chunk_frame_span: usize,

    pub players: HashMap<i64, PlayerAccumulator>,
    pub tentative: HashMap<i64, PlayerAccumulator>,
    pub id_alias_map: HashMap<i64, i64>,
    pub next_display_id: i64,
    pub stitched_tracks_total: usize,
    pub prev_hsv_hist: Option<Vec<f32>>,
    pub team_centroids_seeded: bool,
    pub team_dark_centroid: f32,
    pub team_white_centroid: f32,
    pub calibration_brightness_pool: Vec<f32>,

    pub next_frame_idx: usize,
    pub chunk_index: usize,
    pub frames_decoded_total: usize,
    pub frames_detected_total: usize,
    pub frames_predicted_total: usize,
    pub extra_det_triggers_total: usize,
    pub total_compute_s: f64,
    pub total_ball_detections: usize,

    pub last_ball_norm: Option<[f32; 2]>,
    pub last_ball_time_s: f64,
    pub ball_state: BallTrackerState,
    pub last_max_det_speed_kmh: f32,

    // Current chunk micro-buffers
    pub chunk_delta_overlays: Vec<Value>,
    pub chunk_delta_positions: HashMap<String, Vec<[f64; 4]>>,
    pub chunk_delta_ball: Vec<[f64; 3]>,
    pub chunk_delta_action_centers: Vec<[f64; 3]>,
    pub chunk_ball_hits: usize,
    pub chunk_detected_frames: usize,

    // Live SSE micro-buffers
    pub live_overlays: Vec<Value>,
    pub live_positions: HashMap<String, Vec<[f64; 4]>>,
    pub live_ball: Vec<[f64; 3]>,

    #[serde(skip)]
    tracker: Option<FootballTracker>,
}

impl MatchAnalyticsState {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        job_id: String,
        source_video_path: String,
        tracker_type: String,
        fps: f64,
        width: usize,
        height: usize,
        total_video_frames: usize,
        start_frame: usize,
        max_frames: usize,
        chunk_seconds: usize,
        sampling_stride: usize,
        adaptive_detection: bool,
        target_player_id: Option<i64>,
    ) -> Self {
        let fps = fps.max(1.0);
        let chunk_seconds = chunk_seconds.max(2);
        let sampling_stride = sampling_stride.max(1);
        let end_frame_limit = if max_frames > 0 {
            let desired = start_frame + max_frames;
            if total_video_frames > 0 { total_video_frames.min(desired) } else { desired }
        } else {
            total_video_frames
        };
        let chunk_frame_span = ((fps * chunk_seconds as f64).round() as usize).max(sampling_stride);
        let kind = if tracker_type.eq_ignore_ascii_case("bytetrack") {
            TrackerKind::ByteTrack
        } else {
            TrackerKind::BotSort
        };

        Self {
            job_id,
            source_video_path,
            tracker_type: tracker_type.to_lowercase(),
            fps,
            width: width.max(1),
            height: height.max(1),
            total_video_frames,
            start_frame,
            end_frame_limit,
            max_frames,
            chunk_seconds,
            sampling_stride,
            adaptive_detection,
            target_player_id,
            chunk_frame_span,
            players: HashMap::new(),
            tentative: HashMap::new(),
            id_alias_map: HashMap::new(),
            next_display_id: 1,
            stitched_tracks_total: 0,
            prev_hsv_hist: None,
            team_centroids_seeded: false,
            team_dark_centroid: 95.0,
            team_white_centroid: 175.0,
            calibration_brightness_pool: Vec::new(),
            next_frame_idx: start_frame,
            chunk_index: 0,
            frames_decoded_total: 0,
            frames_detected_total: 0,
            frames_predicted_total: 0,
            extra_det_triggers_total: 0,
            total_compute_s: 0.0,
            total_ball_detections: 0,
            last_ball_norm: None,
            last_ball_time_s: -1.0,
            ball_state: BallTrackerState::default(),
            last_max_det_speed_kmh: 0.0,
            chunk_delta_overlays: Vec::new(),
            chunk_delta_positions: HashMap::new(),
            chunk_delta_ball: Vec::new(),
            chunk_delta_action_centers: Vec::new(),
            chunk_ball_hits: 0,
            chunk_detected_frames: 0,
            live_overlays: Vec::new(),
            live_positions: HashMap::new(),
            live_ball: Vec::new(),
            tracker: Some(FootballTracker::new(kind, fps.round() as usize)),
        }
    }

    pub fn ensure_tracker(&mut self) {
        if self.tracker.is_none() {
            let kind = if self.tracker_type == "bytetrack" {
                TrackerKind::ByteTrack
            } else {
                TrackerKind::BotSort
            };
            self.tracker = Some(FootballTracker::new(kind, self.fps.round() as usize));
        }
    }

    pub fn classify_is_white(&self, avg_brightness: f32) -> bool {
        let split = if self.team_centroids_seeded {
            (self.team_dark_centroid + self.team_white_centroid) / 2.0
        } else {
            132.0
        };
        avg_brightness >= split
    }

    pub fn calibrate_reference_frame(&mut self, rgb: &[u8], detector: &mut RfDetrDetector) {
        if let Ok(raw) = detector.detect_rgb24(rgb, self.width as u32, self.height as u32, 0.25) {
            let pitch_y = detect_pitch_y_start(rgb, self.width, self.height) as f32;
            let mut bvals = Vec::new();
            for d in raw {
                if (d.class_id == 0 || d.class_id == 1) && d.xyxy[3] > pitch_y {
                    bvals.push(sample_torso_brightness(rgb, d.xyxy, self.width, self.height));
                }
            }
            if bvals.len() >= 4 {
                let (d, w) = seed_two_team_centroids(&bvals);
                self.team_dark_centroid = d;
                self.team_white_centroid = w;
                self.team_centroids_seeded = true;
            }
        }
    }

    fn find_stitch_candidate(
        &self,
        active_canonical_ids: &HashSet<i64>,
        foot_x_norm: f32,
        foot_y_norm: f32,
        brightness: f32,
        app_hist: Option<&Vec<f32>>,
        current_time_sec: f64,
    ) -> Option<i64> {
        let entry_is_white = self.classify_is_white(brightness);
        let mut best_tid: Option<i64> = None;
        let mut best_score = 0.0_f32;

        for (&cand_tid, cand_acc) in &self.players {
            if active_canonical_ids.contains(&cand_tid) {
                continue;
            }
            let gap_s = current_time_sec - cand_acc.last_time_s;
            if !(0.35..=12.0).contains(&gap_s) || cand_acc.frames_active < 4 {
                continue;
            }
            if self.classify_is_white(cand_acc.avg_brightness()) != entry_is_white {
                continue;
            }
            let (ex, ey) = cand_acc.last_norm_pos;
            let dist_norm = (foot_x_norm - ex).hypot(foot_y_norm - ey);
            let same_left = ex < 0.16 && foot_x_norm < 0.20 && (foot_y_norm - ey).abs() < 0.30;
            let same_right = ex > 0.84 && foot_x_norm > 0.80 && (foot_y_norm - ey).abs() < 0.30;
            let same_top = ey < 0.28 && foot_y_norm < 0.32 && (foot_x_norm - ex).abs() < 0.30;
            let same_bottom = ey > 0.82 && foot_y_norm > 0.78 && (foot_x_norm - ex).abs() < 0.30;
            let near_occ = dist_norm < 0.18;
            if !(same_left || same_right || same_top || same_bottom || near_occ) {
                continue;
            }

            let mut hist_corr = 0.65_f32;
            if let (Some(h_new), Some(h_old)) = (app_hist, cand_acc.appearance_hist.as_ref()) {
                hist_corr = compare_hist_correl(h_old, h_new);
                if hist_corr < 0.50 {
                    continue;
                }
            }
            let score = 0.65 * hist_corr.max(0.0) + 0.35 * (1.0 - dist_norm / 0.35).max(0.0);
            if score >= 0.55 && score > best_score {
                best_score = score;
                best_tid = Some(cand_tid);
            }
        }
        best_tid
    }

    pub fn merge_player_ids(&mut self, source_id: i64, target_id: i64) -> bool {
        if source_id == target_id || !self.players.contains_key(&source_id) || !self.players.contains_key(&target_id) {
            return false;
        }
        let src = self.players.remove(&source_id).expect("checked");
        let dst = self.players.get_mut(&target_id).expect("checked");
        dst.frames_active += src.frames_active;
        dst.total_dist_m += src.total_dist_m;
        dst.top_speed_kmh = dst.top_speed_kmh.max(src.top_speed_kmh);
        dst.speed_sum_kmh += src.speed_sum_kmh;
        dst.speed_count += src.speed_count;
        dst.brightness_sum += src.brightness_sum;
        dst.brightness_count += src.brightness_count;
        dst.walk_frames += src.walk_frames;
        dst.jog_frames += src.jog_frames;
        dst.run_frames += src.run_frames;
        dst.sprint_frames += src.sprint_frames;
        dst.sprint_events.extend(src.sprint_events);
        dst.sprint_events.sort_by(|a, b| a.time_s.partial_cmp(&b.time_s).unwrap_or(std::cmp::Ordering::Equal));
        dst.last_seen_frame = dst.last_seen_frame.max(src.last_seen_frame);
        if src.last_time_s > dst.last_time_s {
            dst.last_time_s = src.last_time_s;
            dst.last_pos = src.last_pos;
            dst.last_norm_pos = src.last_norm_pos;
        }
        self.id_alias_map.insert(source_id, target_id);
        let keys: Vec<i64> = self.id_alias_map.keys().copied().collect();
        for k in keys {
            if self.id_alias_map.get(&k) == Some(&source_id) {
                self.id_alias_map.insert(k, target_id);
            }
        }
        true
    }

    pub fn process_step(&mut self, rgb: &[u8], frame_idx: usize, detector: &mut RfDetrDetector) {
        self.ensure_tracker();
        let curr_hist = compute_scene_hsv_hist(rgb, self.width, self.height);
        let is_cut = self
            .prev_hsv_hist
            .as_ref()
            .is_some_and(|prev| compare_hist_correl(prev, &curr_hist) < 0.55);
        self.prev_hsv_hist = Some(curr_hist);

        let rel_idx = frame_idx.saturating_sub(self.start_frame);
        let is_scheduled = rel_idx.is_multiple_of(self.sampling_stride);
        if is_scheduled || (self.adaptive_detection && is_cut) {
            let reason = if is_scheduled { "scheduled" } else { "scene_cut" };
            if !is_scheduled {
                self.extra_det_triggers_total += 1;
            }
            self.process_detection_frame(rgb, frame_idx, detector, reason);
        } else {
            self.process_tracking_frame(frame_idx);
        }
        self.frames_decoded_total += 1;
        self.next_frame_idx = frame_idx + 1;
    }

    fn pick_best_ball_candidate(&self, dets: &[Detection], pitch_y_start: f32) -> Option<(f32, f32, f32)> {
        let w_f = self.width as f32;
        let h_f = self.height as f32;
        let mut best: Option<(f32, f32, f32, f32)> = None; // (score, nx, ny, conf)

        for d in dets {
            if d.class_id != 37 || d.confidence < 0.14 {
                continue;
            }
            let bw = (d.xyxy[2] - d.xyxy[0]).max(1.0);
            let bh = (d.xyxy[3] - d.xyxy[1]).max(1.0);
            if bw > w_f * 0.06 || bh > h_f * 0.08 || bw < 3.0 || bh < 3.0 {
                continue;
            }
            let aspect = bw / bh;
            if !(0.35..=2.8).contains(&aspect) {
                continue;
            }
            let cx = (d.xyxy[0] + d.xyxy[2]) * 0.5;
            let cy = (d.xyxy[1] + d.xyxy[3]) * 0.5;
            if cy < pitch_y_start - 10.0 {
                continue;
            }
            let nx = (cx / w_f).clamp(0.0, 1.0);
            let ny = (cy / h_f).clamp(0.0, 1.0);

            let mut score = d.confidence;
            if self.ball_state.has_ball && self.ball_state.lost_frames <= 12 {
                let dist = (nx - self.ball_state.x).hypot(ny - self.ball_state.y);
                if dist < 0.15 {
                    score += (0.15 - dist) * 1.5;
                }
            }
            if best.is_none_or(|b| score > b.0) {
                best = Some((score, nx, ny, d.confidence));
            }
        }
        best.map(|(_, nx, ny, conf)| (nx, ny, conf))
    }

    fn process_detection_frame(&mut self, rgb: &[u8], frame_idx: usize, detector: &mut RfDetrDetector, mode_reason: &str) {
        let current_time_sec = ((frame_idx as f64 / self.fps) * 1000.0).round() / 1000.0;
        let raw_dets = detector
            .detect_rgb24(rgb, self.width as u32, self.height as u32, 0.14)
            .unwrap_or_default();

        let pitch_y_raw = detect_pitch_y_start(rgb, self.width, self.height) as f32;
        let pitch_y_start = pitch_y_raw + self.height as f32 * 0.01;

        // 1. Strict full-frame ball filter (`class_id == 37` sports ball + size/pitch checks)
        let mut ball_cand = self.pick_best_ball_candidate(&raw_dets, pitch_y_raw);

        // 2. Zoomed 384x384 ROI ball search when full-frame downscaling missed the tiny ball
        if ball_cand.is_none() {
            let w_f = self.width as f32;
            let h_f = self.height as f32;
            let roi = if self.ball_state.has_ball && self.ball_state.lost_frames <= 10 {
                let dt = (current_time_sec - self.ball_state.last_seen_s).clamp(0.0, 0.8) as f32;
                let px = (self.ball_state.x + self.ball_state.vx * dt).clamp(0.05, 0.95) * w_f;
                let py = (self.ball_state.y + self.ball_state.vy * dt).clamp(0.05, 0.95) * h_f;
                let rw = w_f * 0.32;
                let rh = h_f * 0.45;
                Some([px - rw * 0.5, py - rh * 0.5, px + rw * 0.5, py + rh * 0.5])
            } else if (frame_idx / self.sampling_stride.max(1)).is_multiple_of(8) {
                // Periodic half-pitch zoomed scan if ball has been lost
                if (frame_idx / self.sampling_stride.max(1)).is_multiple_of(16) {
                    Some([0.0, pitch_y_raw, w_f * 0.55, h_f * 0.96])
                } else {
                    Some([w_f * 0.45, pitch_y_raw, w_f, h_f * 0.96])
                }
            } else {
                None
            };

            if let Some(roi_box) = roi
                && let Ok(roi_dets) =
                    detector.detect_rgb24_roi(rgb, self.width as u32, self.height as u32, roi_box, 0.14)
            {
                ball_cand = self.pick_best_ball_candidate(&roi_dets, pitch_y_raw);
            }
        }

        // 3. 2D velocity / outlier gate + possession snap
        let mut ball_norm: Option<[f32; 2]> = None;
        if let Some((nx, ny, _conf)) = ball_cand {
            let mut accepted = true;
            if self.ball_state.has_ball && self.ball_state.lost_frames <= 8 {
                let dt = (current_time_sec - self.ball_state.last_seen_s).clamp(0.02, 1.0) as f32;
                let px = self.ball_state.x + self.ball_state.vx * dt;
                let py = self.ball_state.y + self.ball_state.vy * dt;
                let jump = (nx - px).hypot(ny - py);
                if jump > 0.22 {
                    if let Some((jx, jy, _)) = self.ball_state.pending_jump
                        && (nx - jx).hypot(ny - jy) < 0.08
                    {
                        self.ball_state.pending_jump = None;
                    } else {
                        self.ball_state.pending_jump = Some((nx, ny, frame_idx));
                        accepted = false;
                    }
                } else {
                    self.ball_state.pending_jump = None;
                }
            }

            if accepted {
                if self.ball_state.has_ball {
                    let dt = (current_time_sec - self.ball_state.last_seen_s).max(0.03) as f32;
                    let inst_vx = (nx - self.ball_state.x) / dt;
                    let inst_vy = (ny - self.ball_state.y) / dt;
                    self.ball_state.vx = 0.5 * self.ball_state.vx + 0.5 * inst_vx.clamp(-1.2, 1.2);
                    self.ball_state.vy = 0.5 * self.ball_state.vy + 0.5 * inst_vy.clamp(-1.2, 1.2);
                }
                self.ball_state.x = nx;
                self.ball_state.y = ny;
                self.ball_state.has_ball = true;
                self.ball_state.last_seen_s = current_time_sec;
                self.ball_state.lost_frames = 0;

                // Nearest confirmed player foot within 5% screen distance = ball possessor
                let mut best_p: Option<(f32, i64)> = None;
                for (&tid, acc) in &self.players {
                    let d = (nx - acc.last_norm_pos.0).hypot(ny - acc.last_norm_pos.1);
                    if d < 0.05 && best_p.is_none_or(|b| d < b.0) {
                        best_p = Some((d, tid));
                    }
                }
                self.ball_state.possessor_id = best_p.map(|p| p.1);

                let bx = (nx * 10000.0).round() / 10000.0;
                let by = (ny * 10000.0).round() / 10000.0;
                ball_norm = Some([bx, by]);
                self.last_ball_norm = ball_norm;
                self.last_ball_time_s = current_time_sec;
                let pt = [(current_time_sec * 100.0).round() / 100.0, bx as f64, by as f64];
                self.chunk_delta_ball.push(pt);
                self.live_ball.push(pt);
                self.chunk_ball_hits += 1;
                self.total_ball_detections += 1;
            }
        }

        if ball_norm.is_none() {
            self.ball_state.lost_frames += 1;
            if self.ball_state.lost_frames <= 15
                && let Some(pid) = self.ball_state.possessor_id
                && let Some(acc) = self.players.get(&pid)
            {
                // Snap ball to possessor's foot during brief occlusion
                let bx = acc.last_norm_pos.0;
                let by = acc.last_norm_pos.1;
                self.ball_state.x = bx;
                self.ball_state.y = by;
                ball_norm = Some([bx, by]);
                let pt = [(current_time_sec * 100.0).round() / 100.0, bx as f64, by as f64];
                self.chunk_delta_ball.push(pt);
                self.live_ball.push(pt);
            } else if self.ball_state.has_ball && self.ball_state.lost_frames <= 6 {
                // Smooth damped extrapolation during fast passes
                let dt = (1.0 / (self.fps / self.sampling_stride as f64).max(1.0)) as f32;
                self.ball_state.x = (self.ball_state.x + self.ball_state.vx * dt).clamp(0.0, 1.0);
                self.ball_state.y = (self.ball_state.y + self.ball_state.vy * dt).clamp(0.0, 1.0);
                self.ball_state.vx *= 0.85;
                self.ball_state.vy *= 0.85;
                let bx = (self.ball_state.x * 10000.0).round() / 10000.0;
                let by = (self.ball_state.y * 10000.0).round() / 10000.0;
                ball_norm = Some([bx, by]);
                let pt = [(current_time_sec * 100.0).round() / 100.0, bx as f64, by as f64];
                self.chunk_delta_ball.push(pt);
                self.live_ball.push(pt);
            }
        }

        // Pitch-only person filtering
        let min_box_h = 18.0_f32.max(self.height as f32 * 0.03);
        let person_dets: Vec<Detection> = raw_dets
            .into_iter()
            .filter(|d| {
                (d.class_id == 0 || d.class_id == 1)
                    && d.confidence >= 0.25
                    && d.xyxy[3] > pitch_y_start
                    && (d.xyxy[3] - d.xyxy[1]) >= min_box_h
            })
            .collect();

        let tracked = self.tracker.as_mut().expect("tracker initialized").update(&person_dets);

        let mut active_canonical_ids: HashSet<i64> = tracked
            .iter()
            .filter_map(|t| self.id_alias_map.get(&t.raw_track_id).copied())
            .collect();

        let mut overlay_boxes: Vec<Value> = Vec::new();
        let mut frame_max_speed = 0.0_f32;

        for t in tracked {
            let raw_tid = t.raw_track_id;
            let cx = (t.xyxy[0] + t.xyxy[2]) * 0.5;
            let cy = (t.xyxy[1] + t.xyxy[3]) * 0.5;
            let foot_x_norm = ((cx / self.width as f32) * 10000.0).round() / 10000.0;
            let foot_y_norm = ((t.xyxy[3] / self.height as f32) * 10000.0).round() / 10000.0;
            let box_h = t.xyxy[3] - t.xyxy[1];
            let brightness = sample_torso_brightness(rgb, t.xyxy, self.width, self.height);
            let app_hist = compute_player_appearance_hist(rgb, t.xyxy, self.width, self.height);

            if !self.team_centroids_seeded {
                self.calibration_brightness_pool.push(brightness);
                if self.calibration_brightness_pool.len() >= 16 {
                    let (d, w) = seed_two_team_centroids(&self.calibration_brightness_pool);
                    self.team_dark_centroid = d;
                    self.team_white_centroid = w;
                    self.team_centroids_seeded = true;
                    self.calibration_brightness_pool.clear();
                }
            }

            let (tid_int, just_stitched) = if let Some(&canon) = self.id_alias_map.get(&raw_tid) {
                (canon, false)
            } else {
                let tent_done = {
                    let tent = self.tentative.entry(raw_tid).or_insert_with(|| {
                        PlayerAccumulator::new(
                            raw_tid,
                            frame_idx,
                            current_time_sec,
                            (cx, cy),
                            (foot_x_norm, foot_y_norm),
                            box_h,
                            brightness,
                            app_hist.clone(),
                        )
                    });
                    if tent.last_seen_frame != frame_idx {
                        tent.frames_active += 1;
                        tent.last_seen_frame = frame_idx;
                        tent.last_time_s = current_time_sec;
                        tent.last_pos = (cx, cy);
                        tent.last_norm_pos = (foot_x_norm, foot_y_norm);
                        tent.append_height(box_h);
                        tent.brightness_sum += brightness;
                        tent.brightness_count += 1;
                        if let Some(ref h_new) = app_hist {
                            match tent.appearance_hist.as_mut() {
                                None => tent.appearance_hist = Some(h_new.clone()),
                                Some(h_old) => {
                                    let mut sum = 0.0_f32;
                                    for (o, n) in h_old.iter_mut().zip(h_new.iter()) {
                                        *o = 0.85 * *o + 0.15 * *n;
                                        sum += *o;
                                    }
                                    if sum > 0.0 {
                                        for o in h_old.iter_mut() {
                                            *o /= sum;
                                        }
                                    }
                                }
                            }
                        }
                        tent.append_path_point(foot_x_norm, foot_y_norm);
                    }
                    tent.frames_active >= MIN_CONFIRM_DETECTIONS
                };

                if !tent_done {
                    continue;
                }
                let mut tent = self.tentative.remove(&raw_tid).expect("exists");
                let avg_b = tent.avg_brightness();
                if let Some(best_tid) = self.find_stitch_candidate(
                    &active_canonical_ids,
                    foot_x_norm,
                    foot_y_norm,
                    avg_b,
                    tent.appearance_hist.as_ref(),
                    current_time_sec,
                ) {
                    self.id_alias_map.insert(raw_tid, best_tid);
                    self.stitched_tracks_total += 1;
                    (best_tid, true)
                } else {
                    let new_id = self.next_display_id;
                    self.next_display_id += 1;
                    tent.player_id = new_id;
                    self.id_alias_map.insert(raw_tid, new_id);
                    self.players.insert(new_id, tent);
                    (new_id, true)
                }
            };

            active_canonical_ids.insert(tid_int);
            if self.target_player_id.is_some_and(|target| target != tid_int) {
                continue;
            }

            let is_white_flag = if self.classify_is_white(
                self.players.get(&tid_int).map_or(brightness, |p| p.avg_brightness()),
            ) {
                1
            } else {
                0
            };

            if let Some(acc) = self.players.get_mut(&tid_int) {
                if !just_stitched {
                    acc.frames_active += 1;
                    acc.last_seen_frame = frame_idx;
                    acc.append_height(box_h);
                    acc.brightness_sum += brightness;
                    acc.brightness_count += 1;
                    acc.last_norm_pos = (foot_x_norm, foot_y_norm);

                    let dt = (current_time_sec - acc.last_time_s).max(1.0 / self.fps) as f32;
                    if dt > 1.2 {
                        acc.last_pos = (cx, cy);
                        acc.last_time_s = current_time_sec;
                    } else {
                        let m_per_px = 1.78 / acc.median_height().max(20.0);
                        let dist_px = (cx - acc.last_pos.0).hypot(cy - acc.last_pos.1);
                        let dist_m = dist_px * m_per_px;
                        let raw_spd = (dist_m / dt) * 3.6;

                        let speed_kmh = if raw_spd > MAX_SPRINT_KMH {
                            let max_dist = (MAX_SPRINT_KMH / 3.6) * dt;
                            acc.total_dist_m += dist_m.min(max_dist);
                            acc.last_valid_speed
                        } else {
                            let max_delta = (MAX_ACCEL_KMH_PER_S * dt).max(4.0);
                            let spd = if acc.frames_active > 2 && raw_spd > acc.last_valid_speed + max_delta {
                                acc.last_valid_speed + max_delta
                            } else {
                                raw_spd
                            };
                            acc.last_valid_speed = spd;
                            acc.total_dist_m += dist_m;
                            spd
                        };

                        acc.last_pos = (cx, cy);
                        acc.last_time_s = current_time_sec;
                        if acc.speed_window.len() == 5 {
                            acc.speed_window.pop_front();
                        }
                        acc.speed_window.push_back(speed_kmh);
                        let smoothed = acc.speed_window.iter().sum::<f32>() / acc.speed_window.len() as f32;
                        frame_max_speed = frame_max_speed.max(smoothed);
                        acc.top_speed_kmh = acc.top_speed_kmh.max(smoothed);
                        acc.speed_sum_kmh += smoothed;
                        acc.speed_count += 1;

                        if smoothed < 7.2 {
                            acc.walk_frames += 1;
                        } else if smoothed < 14.4 {
                            acc.jog_frames += 1;
                        } else if smoothed < SPRINT_THRESHOLD_KMH {
                            acc.run_frames += 1;
                        } else {
                            acc.sprint_frames += 1;
                        }

                        let spd_rounded = round1(smoothed);
                        if smoothed >= SPRINT_THRESHOLD_KMH {
                            if !acc.is_sprinting {
                                if let Some(last_ev) = acc.sprint_events.last_mut()
                                    && (current_time_sec - acc.last_sprint_event_s) < SPRINT_COOLDOWN_S
                                {
                                    last_ev.speed_kmh = last_ev.speed_kmh.max(spd_rounded);
                                } else {
                                    acc.sprint_events.push(SprintEvent {
                                        time_s: (current_time_sec * 100.0).round() / 100.0,
                                        speed_kmh: spd_rounded,
                                    });
                                }
                                acc.is_sprinting = true;
                            } else if let Some(last_ev) = acc.sprint_events.last_mut() {
                                last_ev.speed_kmh = last_ev.speed_kmh.max(spd_rounded);
                            }
                            acc.last_sprint_event_s = current_time_sec;
                        } else if smoothed < SPRINT_HYSTERESIS_KMH {
                            acc.is_sprinting = false;
                        }
                    }
                    acc.append_path_point(foot_x_norm, foot_y_norm);
                }

                if acc.last_radar_emit_s < 0.0 || (current_time_sec - acc.last_radar_emit_s) >= RADAR_EMIT_MIN_INTERVAL_S {
                    acc.last_radar_emit_s = current_time_sec;
                    let rpt = [(current_time_sec * 100.0).round() / 100.0, foot_x_norm as f64, foot_y_norm as f64, 1.0];
                    self.chunk_delta_positions.entry(tid_int.to_string()).or_default().push(rpt);
                    self.live_positions.entry(tid_int.to_string()).or_default().push(rpt);
                }
            }

            overlay_boxes.push(json!([
                tid_int,
                is_white_flag,
                ((t.xyxy[0] / self.width as f32) * 10000.0).round() / 10000.0,
                ((t.xyxy[1] / self.height as f32) * 10000.0).round() / 10000.0,
                ((t.xyxy[2] / self.width as f32) * 10000.0).round() / 10000.0,
                ((t.xyxy[3] / self.height as f32) * 10000.0).round() / 10000.0,
                1
            ]));
        }

        // Prune stale tentative tracks
        self.tentative.retain(|_, t| (current_time_sec - t.last_time_s) <= 3.0);
        self.last_max_det_speed_kmh = frame_max_speed;

        // Compute mean active-player action center as ball fallback when tiny ball is occluded
        if !overlay_boxes.is_empty() {
            let mut sum_x = 0.0_f64;
            let mut sum_y = 0.0_f64;
            let cnt = overlay_boxes.len() as f64;
            for ov in &overlay_boxes {
                let x1 = ov[2].as_f64().unwrap_or(0.5);
                let y1 = ov[3].as_f64().unwrap_or(0.5);
                let x2 = ov[4].as_f64().unwrap_or(0.5);
                let y2 = ov[5].as_f64().unwrap_or(0.5);
                sum_x += (x1 + x2) * 0.5;
                sum_y += (y1 + y2) * 0.5;
            }
            let ac_x = ((sum_x / cnt) * 10000.0).round() / 10000.0;
            let ac_y = ((sum_y / cnt) * 10000.0).round() / 10000.0;
            let ac_pt = [(current_time_sec * 100.0).round() / 100.0, ac_x, ac_y];
            self.chunk_delta_action_centers.push(ac_pt);
            if !self.ball_state.has_ball && ball_norm.is_none() {
                self.live_ball.push(ac_pt);
            }
        }

        let rec = json!([(current_time_sec * 100.0).round() / 100.0, overlay_boxes, ball_norm, 1, mode_reason]);
        self.chunk_delta_overlays.push(rec.clone());
        self.live_overlays.push(rec);
        self.chunk_detected_frames += 1;
        self.frames_detected_total += 1;
    }

    fn process_tracking_frame(&mut self, frame_idx: usize) {
        let current_time_sec = ((frame_idx as f64 / self.fps) * 1000.0).round() / 1000.0;
        let predicted = self.tracker.as_mut().expect("tracker").update(&[]);
        let mut overlay_boxes: Vec<Value> = Vec::new();
        for t in predicted {
            let Some(&tid_int) = self.id_alias_map.get(&t.raw_track_id) else {
                continue;
            };
            if self.target_player_id.is_some_and(|target| target != tid_int) {
                continue;
            }
            let (avg_b, foot_x_norm, foot_y_norm) = {
                let Some(acc) = self.players.get_mut(&tid_int) else {
                    continue;
                };
                let cx = (t.xyxy[0] + t.xyxy[2]) * 0.5;
                let fx = ((cx / self.width as f32) * 10000.0).round() / 10000.0;
                let fy = ((t.xyxy[3] / self.height as f32) * 10000.0).round() / 10000.0;
                if acc.last_radar_emit_s < 0.0 || (current_time_sec - acc.last_radar_emit_s) >= RADAR_EMIT_MIN_INTERVAL_S {
                    acc.last_radar_emit_s = current_time_sec;
                    let rpt = [(current_time_sec * 100.0).round() / 100.0, fx as f64, fy as f64, 0.0];
                    self.chunk_delta_positions.entry(tid_int.to_string()).or_default().push(rpt);
                    self.live_positions.entry(tid_int.to_string()).or_default().push(rpt);
                }
                (acc.avg_brightness(), fx, fy)
            };
            let is_white_flag = if self.classify_is_white(avg_b) { 1 } else { 0 };
            let _ = (foot_x_norm, foot_y_norm);
            overlay_boxes.push(json!([
                tid_int,
                is_white_flag,
                ((t.xyxy[0] / self.width as f32) * 10000.0).round() / 10000.0,
                ((t.xyxy[1] / self.height as f32) * 10000.0).round() / 10000.0,
                ((t.xyxy[2] / self.width as f32) * 10000.0).round() / 10000.0,
                ((t.xyxy[3] / self.height as f32) * 10000.0).round() / 10000.0,
                0
            ]));
        }
        let rec = json!([(current_time_sec * 100.0).round() / 100.0, overlay_boxes, Value::Null, 0, "predicted"]);
        self.chunk_delta_overlays.push(rec.clone());
        self.live_overlays.push(rec);
        self.frames_predicted_total += 1;
    }

    pub fn build_players_summary(&mut self, current_frame_idx: usize) -> Vec<Value> {
        let elapsed_s = (current_frame_idx.saturating_sub(self.start_frame) as f64 / self.fps).max(0.5);
        let eff_fps = self.fps / self.sampling_stride as f64;
        let min_req_frames = (eff_fps * 1.5).min(eff_fps * elapsed_s * 0.35).max(2.0) as usize;
        let min_req_dist = (elapsed_s * 0.32).clamp(0.2, 8.0) as f32;

        let mut list: Vec<(f64, usize, Value)> = Vec::new();
        for (&tid, acc) in &self.players {
            if acc.frames_active < min_req_frames || acc.total_dist_m < min_req_dist {
                continue;
            }
            let total_f = (acc.walk_frames + acc.jog_frames + acc.run_frames + acc.sprint_frames).max(1) as f64;
            let avg_spd = acc.speed_sum_kmh / acc.speed_count.max(1) as f32;
            let is_white = self.classify_is_white(acc.avg_brightness());
            let recent_sprints: Vec<&SprintEvent> = acc.sprint_events.iter().rev().take(25).collect();
            let sprints_json: Vec<Value> = recent_sprints
                .into_iter()
                .rev()
                .map(|e| json!({"time_s": e.time_s, "speed_kmh": e.speed_kmh}))
                .collect();
            let dist_rounded = round1(acc.total_dist_m);
            list.push((
                dist_rounded,
                acc.sprint_events.len(),
                json!({
                    "id": tid,
                    "team": if is_white { "Team White" } else { "Team Dark" },
                    "frames_active": acc.frames_active,
                    "distance_m": dist_rounded,
                    "top_speed_kmh": round1(acc.top_speed_kmh),
                    "avg_speed_kmh": round1(avg_spd),
                    "sprint_count": acc.sprint_events.len(),
                    "sprint_events": sprints_json,
                    "speed_zones": {
                        "walk_pct": ((acc.walk_frames as f64 / total_f) * 1000.0).round() / 10.0,
                        "jog_pct": ((acc.jog_frames as f64 / total_f) * 1000.0).round() / 10.0,
                        "run_pct": ((acc.run_frames as f64 / total_f) * 1000.0).round() / 10.0,
                        "sprint_pct": ((acc.sprint_frames as f64 / total_f) * 1000.0).round() / 10.0,
                    },
                    "positions_norm": acc.radar_path_norm,
                }),
            ));
        }
        list.sort_by(|a, b| {
            b.0.partial_cmp(&a.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| b.1.cmp(&a.1))
        });
        list.truncate(23);
        list.into_iter().map(|x| x.2).collect()
    }

    pub fn finalize_chunk_payload(&mut self, chunk_start_frame: usize, chunk_end_frame: usize, chunk_compute_s: f64) -> Value {
        self.total_compute_s += chunk_compute_s;
        let players_summary = self.build_players_summary(chunk_end_frame);
        let allowed_ids: HashSet<String> = players_summary
            .iter()
            .filter_map(|p| p["id"].as_i64().map(|id| id.to_string()))
            .collect();

        let filtered_pos: HashMap<String, Vec<[f64; 4]>> = self
            .chunk_delta_positions
            .drain()
            .filter(|(k, _)| allowed_ids.contains(k))
            .collect();

        let ball = if self.chunk_ball_hits >= ((self.chunk_detected_frames.max(1) as f64 * 0.08) as usize).max(2) {
            std::mem::take(&mut self.chunk_delta_ball)
        } else {
            let ac = std::mem::take(&mut self.chunk_delta_action_centers);
            ac.into_iter().step_by(2).collect()
        };

        let total_span = if self.end_frame_limit > self.start_frame {
            (self.end_frame_limit - self.start_frame).max(1)
        } else {
            1
        };
        let done_span = chunk_end_frame.saturating_sub(self.start_frame);
        let progress_pct = ((done_span as f64 / total_span as f64) * 100.0).min(100.0);
        let payload = json!({
            "job_id": self.job_id,
            "chunk_index": self.chunk_index,
            "chunk_start_frame": chunk_start_frame,
            "chunk_end_frame": chunk_end_frame,
            "chunk_start_s": ((chunk_start_frame as f64 / self.fps) * 100.0).round() / 100.0,
            "chunk_end_s": ((chunk_end_frame as f64 / self.fps) * 100.0).round() / 100.0,
            "horizon_s": ((chunk_end_frame as f64 / self.fps) * 100.0).round() / 100.0,
            "progress_pct": (progress_pct * 10.0).round() / 10.0,
            "frames_decoded": self.frames_decoded_total,
            "frames_detected": self.frames_detected_total,
            "frames_predicted": self.frames_predicted_total,
            "extra_triggers": self.extra_det_triggers_total,
            "processing_fps": ((self.frames_decoded_total as f64 / self.total_compute_s.max(0.01)) * 10.0).round() / 10.0,
            "total_players_tracked": players_summary.len(),
            "players": players_summary,
            "delta_time_positions": filtered_pos,
            "delta_ball": ball,
            "delta_overlays": std::mem::take(&mut self.chunk_delta_overlays),
        });
        self.chunk_index += 1;
        self.chunk_ball_hits = 0;
        self.chunk_detected_frames = 0;
        payload
    }
}
