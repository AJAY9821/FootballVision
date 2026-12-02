//! Unified `trackforge` wrapper for BoT-SORT (with CMC) and ByteTrack.

use crate::detector::Detection;
use trackforge::trackers::botsort::BotSort;
use trackforge::trackers::byte_track::ByteTrack;
use trackforge::trackers::common::CameraMotion;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrackerKind {
    BotSort,
    ByteTrack,
}

#[derive(Debug, Clone)]
pub struct TrackedObject {
    pub raw_track_id: i64,
    pub xyxy: [f32; 4],
    pub confidence: f32,
}

pub enum FootballTracker {
    BotSort(BotSort),
    ByteTrack(ByteTrack),
}

impl FootballTracker {
    pub fn new(kind: TrackerKind, _frame_rate: usize) -> Self {
        match kind {
            TrackerKind::BotSort => Self::BotSort(BotSort::new(
                0.35, // track_thresh
                180,  // track_buffer
                0.8,  // match_thresh
                0.25, // det_thresh
                0.5,  // proximity_thresh
                0.25, // appearance_thresh
            )),
            TrackerKind::ByteTrack => Self::ByteTrack(ByteTrack::new(
                0.35, // track_thresh
                180,  // track_buffer
                0.8,  // match_thresh
                0.25, // det_thresh
            )),
        }
    }

    pub fn update(&mut self, detections: &[Detection]) -> Vec<TrackedObject> {
        self.update_with_cmc(detections, None)
    }

    pub fn update_with_cmc(
        &mut self,
        detections: &[Detection],
        camera_motion: Option<&CameraMotion>,
    ) -> Vec<TrackedObject> {
        let tlwh_dets: Vec<([f32; 4], f32, i64)> = detections
            .iter()
            .map(|d| {
                let [x1, y1, x2, y2] = d.xyxy;
                ([x1, y1, (x2 - x1).max(1.0), (y2 - y1).max(1.0)], d.confidence, d.class_id)
            })
            .collect();

        match self {
            Self::BotSort(bot) => {
                let cmc = camera_motion.cloned().unwrap_or_else(CameraMotion::identity);
                bot.update_with_camera_motion(tlwh_dets, &[], &cmc)
                    .into_iter()
                    .map(|t| {
                        let [x, y, w, h] = t.tlwh;
                        TrackedObject {
                            raw_track_id: t.track_id as i64,
                            xyxy: [x, y, x + w, y + h],
                            confidence: t.score,
                        }
                    })
                    .collect()
            }
            Self::ByteTrack(bt) => bt
                .update(tlwh_dets)
                .into_iter()
                .map(|t| {
                    let [x, y, w, h] = t.tlwh;
                    TrackedObject {
                        raw_track_id: t.track_id as i64,
                        xyxy: [x, y, x + w, y + h],
                        confidence: t.score,
                    }
                })
                .collect(),
        }
    }
}
