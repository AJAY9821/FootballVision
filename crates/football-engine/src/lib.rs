//! Native Rust Football AI & Tracking Engine (`ort` + `trackforge` + analytics).

pub mod analytics;
pub mod detector;
pub mod job_manager;
pub mod server;
pub mod tracker;
pub mod video_io;

pub use analytics::MatchAnalyticsState;
pub use detector::{Detection, RfDetrDetector};
pub use job_manager::{CreateJobParams, HardwareProfile, RustJobManager, StreamEvent, detect_hardware};
pub use tracker::{FootballTracker, TrackedObject, TrackerKind};

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;
    use std::process::Command;

    #[test]
    fn phase1_ort_and_trackforge_parity_on_sample_frame0() {
        let model_path = Path::new("../../backend/models/rfdetr-nano.onnx");
        let video_path = Path::new("../../backend/samples/sample_match.mp4");
        let golden_path = Path::new("../../tests/golden/sample_match_baseline.json");
        assert!(model_path.exists(), "missing rfdetr-nano.onnx");
        assert!(video_path.exists(), "missing sample_match.mp4");

        // Probe width x height via ffprobe
        let probe = Command::new("ffprobe")
            .args([
                "-v", "error", "-select_streams", "v:0",
                "-show_entries", "stream=width,height", "-of", "csv=s=x:p=0",
                video_path.to_str().unwrap(),
            ])
            .output()
            .expect("ffprobe failed");
        let dims: Vec<u32> = String::from_utf8_lossy(&probe.stdout)
            .trim()
            .split('x')
            .map(|s| s.parse().unwrap())
            .collect();
        let (w, h) = (dims[0], dims[1]);

        // Decode frame 0 as RGB24 via ffmpeg
        let dec = Command::new("ffmpeg")
            .args([
                "-v", "error", "-i", video_path.to_str().unwrap(),
                "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
            ])
            .output()
            .expect("ffmpeg failed");
        assert_eq!(dec.stdout.len(), (w * h * 3) as usize);

        let mut det = RfDetrDetector::load(model_path, 4).expect("load onnx");
        let dets = det.detect_rgb24(&dec.stdout, w, h, 0.25).expect("detect frame 0");
        println!("Rust ORT frame-0 detections >=0.25: {}", dets.len());
        assert!(dets.len() >= 10, "Expected >=10 detections on frame 0, got {}", dets.len());

        // Verify parity vs Python golden frame0_detections
        let golden: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(golden_path).unwrap()).unwrap();
        let py_dets = golden["frame0_detections"].as_array().unwrap();
        println!("Python golden frame-0 detections >=0.25: {}", py_dets.len());

        let mut matched_iou_gt_85 = 0usize;
        for py in py_dets {
            let pb: Vec<f32> = py["xyxy"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
            let p_cls = py["class_id"].as_i64().unwrap();
            let best_iou = dets
                .iter()
                .filter(|d| d.class_id == p_cls)
                .map(|d| {
                    let ix1 = d.xyxy[0].max(pb[0]);
                    let iy1 = d.xyxy[1].max(pb[1]);
                    let ix2 = d.xyxy[2].min(pb[2]);
                    let iy2 = d.xyxy[3].min(pb[3]);
                    let inter = (ix2 - ix1).max(0.0) * (iy2 - iy1).max(0.0);
                    let area_a = (d.xyxy[2] - d.xyxy[0]).max(0.0) * (d.xyxy[3] - d.xyxy[1]).max(0.0);
                    let area_b = (pb[2] - pb[0]).max(0.0) * (pb[3] - pb[1]).max(0.0);
                    inter / (area_a + area_b - inter + 1e-6)
                })
                .fold(0.0_f32, f32::max);
            if best_iou >= 0.85 {
                matched_iou_gt_85 += 1;
            }
        }
        println!("Matched Python->Rust boxes with IoU>=0.85: {}/{}", matched_iou_gt_85, py_dets.len());
        assert!(matched_iou_gt_85 * 10 >= py_dets.len() * 8, "Expected >=80% box parity");

        // Feed person detections into trackforge BoT-SORT & ByteTrack
        let persons: Vec<Detection> = dets.into_iter().filter(|d| d.class_id == 0 || d.class_id == 1).collect();
        let mut bot = FootballTracker::new(TrackerKind::BotSort, 25);
        let bot_tracks = bot.update(&persons);
        let mut bt = FootballTracker::new(TrackerKind::ByteTrack, 25);
        let bt_tracks = bt.update(&persons);
        println!("trackforge BoTSORT tracks: {}, ByteTrack tracks: {}", bot_tracks.len(), bt_tracks.len());
        assert!(!bot_tracks.is_empty() && !bt_tracks.is_empty());
    }

    #[test]
    fn phase2_30_frame_analytics_and_checkpoint_roundtrip() {
        use std::io::Read;
        let model_path = Path::new("../../backend/models/rfdetr-nano.onnx");
        let video_path = Path::new("../../backend/samples/sample_match.mp4");
        let (w, h, fps) = (1920usize, 1080usize, 25.0_f64);
        let frame_bytes = w * h * 3;

        let mut child = Command::new("ffmpeg")
            .args([
                "-v", "error", "-i", video_path.to_str().unwrap(),
                "-frames:v", "30", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
            ])
            .stdout(std::process::Stdio::piped())
            .spawn()
            .expect("spawn ffmpeg");
        let mut stdout = child.stdout.take().unwrap();

        let mut det = RfDetrDetector::load(model_path, 4).unwrap();
        let mut state = MatchAnalyticsState::new(
            "rust_p2_test".into(),
            video_path.to_string_lossy().into_owned(),
            "botsort".into(),
            fps, w, h, 30, 0, 30, 5, 3, true, None,
        );

        let mut buf = vec![0u8; frame_bytes];
        for f_idx in 0..30 {
            if stdout.read_exact(&mut buf).is_err() {
                break;
            }
            if f_idx == 0 {
                state.calibrate_reference_frame(&buf, &mut det);
            }
            state.process_step(&buf, f_idx, &mut det);
        }
        let _ = child.wait();

        // Verify rmp-serde checkpoint roundtrip
        let encoded = rmp_serde::to_vec(&state).expect("msgpack serialize");
        let mut restored: MatchAnalyticsState = rmp_serde::from_slice(&encoded).expect("msgpack deserialize");
        let chunk = restored.finalize_chunk_payload(0, 30, 1.0);
        let players = chunk["players"].as_array().unwrap();
        println!("Phase 2 Rust tracked players (30 frames): {}, msgpack bytes: {}", players.len(), encoded.len());
        assert!(!players.is_empty(), "Expected active tracked players");
        // Verify sequential clean IDs (#1, #2, ...)
        let ids: Vec<i64> = players.iter().map(|p| p["id"].as_i64().unwrap()).collect();
        assert!(ids.iter().all(|&id| id >= 1), "IDs must start at 1: {:?}", ids);
        if players.len() >= 2 {
            assert!(restored.merge_player_ids(ids[players.len() - 1], ids[0]));
        }
    }
}
