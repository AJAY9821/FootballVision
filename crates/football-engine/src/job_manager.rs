//! Rust JobManager: bounded FFmpeg decode queue, atomic checkpoints (`checkpoint.msgpack`),
//! pause/resume/cancel/delete, merge-players, storage retention, and H.264 MP4 export.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crossbeam_channel::{Receiver, Sender, bounded, unbounded};
use serde::Serialize;
use serde_json::{Value, json};

use crate::analytics::MatchAnalyticsState;
use crate::detector::RfDetrDetector;
use crate::video_io::{FramePipeReader, probe_video_metadata};

#[derive(Debug, Clone, Serialize)]
pub struct HardwareProfile {
    pub device: String,
    pub device_name: String,
    pub cpu_cores: usize,
    pub has_cuda: bool,
    pub has_mps: bool,
    pub recommended_stride: usize,
    pub recommended_chunk_seconds: usize,
    pub recommended_threads: usize,
    pub recommended_adaptive: bool,
    pub max_queue_frames: usize,
}

pub fn detect_hardware() -> HardwareProfile {
    let cpu_cores = thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let recommended_threads = cpu_cores.clamp(1, 8);
    let recommended_stride = if cpu_cores <= 8 { 3 } else { 2 };
    HardwareProfile {
        device: "cpu".into(),
        device_name: format!("CPU ({cpu_cores} logical cores · Rust ONNX)"),
        cpu_cores,
        has_cuda: false,
        has_mps: false,
        recommended_stride,
        recommended_chunk_seconds: 5,
        recommended_threads,
        recommended_adaptive: true,
        max_queue_frames: 24,
    }
}

fn now_secs() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn now_millis() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0)
}

fn atomic_write_bytes(target: &Path, data: &[u8]) -> Result<(), String> {
    if let Some(parent) = target.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let tmp = target.with_extension("tmp");
    {
        let mut f = fs::File::create(&tmp).map_err(|e| e.to_string())?;
        f.write_all(data).map_err(|e| e.to_string())?;
        f.sync_all().map_err(|e| e.to_string())?;
    }
    fs::rename(&tmp, target).map_err(|e| e.to_string())
}

fn atomic_write_json(target: &Path, payload: &Value) -> Result<(), String> {
    let raw = serde_json::to_vec(payload).map_err(|e| e.to_string())?;
    atomic_write_bytes(target, &raw)
}

#[derive(Debug, Clone)]
pub struct StreamEvent {
    pub event: String,
    pub data: Value,
}

pub struct JobRuntime {
    pause_flag: Arc<AtomicBool>,
    cancel_flag: Arc<AtomicBool>,
    subscribers: Mutex<Vec<Sender<StreamEvent>>>,
}

impl JobRuntime {
    fn new() -> Self {
        Self {
            pause_flag: Arc::new(AtomicBool::new(false)),
            cancel_flag: Arc::new(AtomicBool::new(false)),
            subscribers: Mutex::new(Vec::new()),
        }
    }

    fn subscribe(&self) -> Receiver<StreamEvent> {
        let (tx, rx) = unbounded();
        if let Ok(mut subs) = self.subscribers.lock() {
            subs.push(tx);
        }
        rx
    }

    fn publish(&self, event: &str, data: Value) {
        let msg = StreamEvent {
            event: event.to_string(),
            data,
        };
        if let Ok(mut subs) = self.subscribers.lock() {
            subs.retain(|tx| tx.send(msg.clone()).is_ok());
        }
    }
}

pub struct CreateJobParams {
    pub source_video_path: String,
    pub source_video_url: String,
    pub source_filename: String,
    pub is_local_reference: bool,
    pub tracker_type: String,
    pub chunk_seconds: usize,
    pub sampling_stride: usize,
    pub adaptive_detection: bool,
    pub start_frame: usize,
    pub max_frames: usize,
    pub target_player_id: Option<i64>,
}

pub struct RustJobManager {
    pub jobs_dir: PathBuf,
    pub outputs_dir: PathBuf,
    pub uploads_dir: PathBuf,
    pub model_path: PathBuf,
    runtimes: Mutex<HashMap<String, Arc<JobRuntime>>>,
    detector: Arc<Mutex<Option<RfDetrDetector>>>,
}

impl RustJobManager {
    pub fn new(jobs_dir: PathBuf, outputs_dir: PathBuf, uploads_dir: PathBuf, model_path: PathBuf) -> Self {
        let _ = fs::create_dir_all(&jobs_dir);
        let _ = fs::create_dir_all(&outputs_dir);
        let _ = fs::create_dir_all(&uploads_dir);
        let mgr = Self {
            jobs_dir,
            outputs_dir,
            uploads_dir,
            model_path,
            runtimes: Mutex::new(HashMap::new()),
            detector: Arc::new(Mutex::new(None)),
        };
        mgr.recover_interrupted_manifests();
        let _ = mgr.cleanup_storage(15, 24.0, false);
        mgr
    }

    fn job_dir(&self, job_id: &str) -> PathBuf {
        self.jobs_dir.join(job_id)
    }

    fn manifest_path(&self, job_id: &str) -> PathBuf {
        self.job_dir(job_id).join("manifest.json")
    }

    fn checkpoint_path(&self, job_id: &str) -> PathBuf {
        self.job_dir(job_id).join("checkpoint.msgpack")
    }

    fn chunks_dir(&self, job_id: &str) -> PathBuf {
        self.job_dir(job_id).join("chunks")
    }

    fn get_or_create_runtime(&self, job_id: &str) -> Arc<JobRuntime> {
        let mut map = self.runtimes.lock().expect("runtimes lock");
        map.entry(job_id.to_string())
            .or_insert_with(|| Arc::new(JobRuntime::new()))
            .clone()
    }

    fn recover_interrupted_manifests(&self) {
        let Ok(entries) = fs::read_dir(&self.jobs_dir) else {
            return;
        };
        for entry in entries.flatten() {
            let mf = entry.path().join("manifest.json");
            if let Ok(raw) = fs::read_to_string(&mf)
                && let Ok(mut v) = serde_json::from_str::<Value>(&raw)
                && v["status"].as_str() == Some("running")
            {
                v["status"] = json!("paused");
                v["status_detail"] = json!("Interrupted by server restart — ready to resume from checkpoint");
                let _ = atomic_write_json(&mf, &v);
            }
        }
    }

    pub fn read_manifest(&self, job_id: &str) -> Option<Value> {
        let raw = fs::read_to_string(self.manifest_path(job_id)).ok()?;
        serde_json::from_str(&raw).ok()
    }

    pub fn list_jobs(&self, limit: usize) -> Vec<Value> {
        let mut out = Vec::new();
        if let Ok(entries) = fs::read_dir(&self.jobs_dir) {
            for entry in entries.flatten() {
                let mf = entry.path().join("manifest.json");
                if let Ok(raw) = fs::read_to_string(mf)
                    && let Ok(v) = serde_json::from_str::<Value>(&raw)
                {
                    out.push(v);
                }
            }
        }
        out.sort_by(|a, b| {
            let ca = a["created_at"].as_f64().unwrap_or(0.0);
            let cb = b["created_at"].as_f64().unwrap_or(0.0);
            cb.partial_cmp(&ca).unwrap_or(std::cmp::Ordering::Equal)
        });
        out.truncate(limit);
        out
    }

    pub fn load_completed_chunks(&self, job_id: &str) -> Vec<Value> {
        let cdir = self.chunks_dir(job_id);
        let Ok(entries) = fs::read_dir(cdir) else {
            return Vec::new();
        };
        let mut files: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("chunk_") && n.ends_with(".json"))
            })
            .collect();
        files.sort();
        files
            .into_iter()
            .filter_map(|p| fs::read_to_string(p).ok())
            .filter_map(|s| serde_json::from_str(&s).ok())
            .collect()
    }

    pub fn load_window_overlays(&self, job_id: &str, t0: f64, t1: f64) -> Value {
        let chunks = self.load_completed_chunks(job_id);
        let mut overlays = Vec::new();
        let mut ball = Vec::new();
        for ch in chunks {
            let cs = ch["chunk_start_s"].as_f64().unwrap_or(0.0);
            let ce = ch["chunk_end_s"].as_f64().unwrap_or(0.0);
            if ce < t0 || cs > t1 {
                continue;
            }
            if let Some(arr) = ch["delta_overlays"].as_array() {
                for item in arr {
                    let ts = item[0].as_f64().unwrap_or(0.0);
                    if (t0..=t1).contains(&ts) {
                        overlays.push(item.clone());
                    }
                }
            }
            if let Some(arr) = ch["delta_ball"].as_array() {
                for pt in arr {
                    let ts = pt[0].as_f64().unwrap_or(0.0);
                    if (t0..=t1).contains(&ts) {
                        ball.push(pt.clone());
                    }
                }
            }
        }
        json!({ "job_id": job_id, "t0": t0, "t1": t1, "overlays": overlays, "ball": ball })
    }

    pub fn subscribe_stream(&self, job_id: &str) -> (Arc<JobRuntime>, Receiver<StreamEvent>) {
        let rt = self.get_or_create_runtime(job_id);
        let rx = rt.subscribe();
        (rt, rx)
    }

    fn save_checkpoint(&self, job_id: &str, state: &MatchAnalyticsState) -> Result<(), String> {
        let data = rmp_serde::to_vec(state).map_err(|e| e.to_string())?;
        atomic_write_bytes(&self.checkpoint_path(job_id), &data)
    }

    fn load_checkpoint(&self, job_id: &str) -> Option<MatchAnalyticsState> {
        let bytes = fs::read(self.checkpoint_path(job_id)).ok()?;
        rmp_serde::from_slice(&bytes).ok()
    }

    pub fn create_job(self: &Arc<Self>, params: CreateJobParams) -> Result<Value, String> {
        let meta = probe_video_metadata(Path::new(&params.source_video_path))?;
        let job_id = format!("job_{}", now_millis());
        let resolved_url = if params.source_video_url == "__LOCAL_JOB_STREAM__" {
            format!("/api/jobs/{job_id}/source-video")
        } else {
            params.source_video_url
        };

        let state = MatchAnalyticsState::new(
            job_id.clone(),
            params.source_video_path.clone(),
            params.tracker_type,
            meta.fps,
            meta.width,
            meta.height,
            meta.total_frames,
            params.start_frame,
            params.max_frames,
            params.chunk_seconds,
            params.sampling_stride,
            params.adaptive_detection,
            params.target_player_id,
        );

        let hw = detect_hardware();
        let manifest = json!({
            "job_id": job_id,
            "created_at": now_secs(),
            "status": "running",
            "status_detail": "Starting continuous hybrid Rust AI pipeline...",
            "source_video_path": params.source_video_path,
            "source_video_url": resolved_url,
            "source_filename": params.source_filename,
            "is_local_reference": params.is_local_reference,
            "tracker_type": state.tracker_type,
            "device": hw.device,
            "fps": (meta.fps * 1000.0).round() / 1000.0,
            "width": meta.width,
            "height": meta.height,
            "total_video_frames": meta.total_frames,
            "duration_s": (meta.duration_s * 100.0).round() / 100.0,
            "start_frame": state.start_frame,
            "end_frame_limit": state.end_frame_limit,
            "max_frames": state.max_frames,
            "chunk_seconds": state.chunk_seconds,
            "sampling_stride": state.sampling_stride,
            "adaptive_detection": state.adaptive_detection,
            "target_player_id": state.target_player_id,
            "last_completed_chunk": -1,
            "next_frame_idx": state.next_frame_idx,
            "horizon_s": ((state.start_frame as f64 / meta.fps.max(1.0)) * 100.0).round() / 100.0,
            "progress_pct": 0.0,
            "processing_fps": 0.0,
            "export_video_url": Value::Null,
        });

        fs::create_dir_all(self.chunks_dir(&job_id)).map_err(|e| e.to_string())?;
        atomic_write_json(&self.manifest_path(&job_id), &manifest)?;
        self.save_checkpoint(&job_id, &state)?;
        self.start_worker(job_id, state);
        Ok(manifest)
    }

    fn start_worker(self: &Arc<Self>, job_id: String, mut state: MatchAnalyticsState) {
        let rt = self.get_or_create_runtime(&job_id);
        rt.pause_flag.store(false, Ordering::SeqCst);
        rt.cancel_flag.store(false, Ordering::SeqCst);
        let mgr = Arc::clone(self);

        thread::spawn(move || {
            mgr.run_job_loop(&job_id, &mut state, &rt);
        });
    }

    fn run_job_loop(&self, job_id: &str, state: &mut MatchAnalyticsState, rt: &JobRuntime) {
        let hw = detect_hardware();
        let manifest = self.read_manifest(job_id).unwrap_or_else(|| json!({}));
        rt.publish("job_started", json!({ "job_id": job_id, "manifest": manifest }));

        // Ensure ONNX detector is loaded
        {
            let mut guard = self.detector.lock().expect("detector lock");
            if guard.is_none() {
                match RfDetrDetector::load(&self.model_path, hw.recommended_threads) {
                    Ok(det) => *guard = Some(det),
                    Err(e) => {
                        self.mark_error(job_id, rt, &format!("Failed to load ONNX model: {e}"));
                        return;
                    }
                }
            }
        }

        let (tx, rx) = bounded::<Option<(usize, Vec<u8>)>>(hw.max_queue_frames);
        let cancel_dec = Arc::clone(&rt.cancel_flag);
        let pause_dec = Arc::clone(&rt.pause_flag);
        let vpath = PathBuf::from(&state.source_video_path);
        let start_f = state.next_frame_idx;
        let end_f = state.end_frame_limit;
        let fps = state.fps;
        let w = state.width;
        let h = state.height;

        let dec_handle = thread::spawn(move || {
            let Ok(mut reader) = FramePipeReader::spawn(&vpath, start_f, fps, w, h) else {
                let _ = tx.send(None);
                return;
            };
            let mut idx = start_f;
            loop {
                if cancel_dec.load(Ordering::SeqCst) || pause_dec.load(Ordering::SeqCst) {
                    break;
                }
                if end_f > 0 && idx >= end_f {
                    break;
                }
                let mut buf = Vec::new();
                if !reader.read_frame(&mut buf) {
                    break;
                }
                if tx.send(Some((idx, buf))).is_err() {
                    break;
                }
                idx += 1;
            }
            let _ = tx.send(None);
        });

        let mut chunk_start_f = state.next_frame_idx;
        let mut chunk_t0 = Instant::now();
        let mut last_live_emit = Instant::now();
        let mut last_metrics_emit = Instant::now();
        let mut calibrated = state.team_centroids_seeded || state.chunk_index > 0;

        while let Ok(Some((f_idx, rgb))) = rx.recv() {
            if rt.cancel_flag.load(Ordering::SeqCst) {
                break;
            }
            {
                let mut guard = self.detector.lock().expect("detector lock");
                let det = guard.as_mut().expect("detector loaded");
                if !calibrated {
                    state.calibrate_reference_frame(&rgb, det);
                    calibrated = true;
                }
                state.process_step(&rgb, f_idx, det);
            }

            if last_live_emit.elapsed().as_millis() >= 250 {
                if !state.live_overlays.is_empty() || !state.live_positions.is_empty() || !state.live_ball.is_empty() {
                    let total_span = if state.end_frame_limit > state.start_frame {
                        (state.end_frame_limit - state.start_frame).max(1)
                    } else {
                        1
                    };
                    let done_span = f_idx.saturating_sub(state.start_frame);
                    let pct = ((done_span as f64 / total_span as f64) * 100.0).min(100.0);
                    rt.publish(
                        "frame_batch",
                        json!({
                            "job_id": job_id,
                            "horizon_frame": f_idx,
                            "horizon_s": ((f_idx as f64 / state.fps) * 100.0).round() / 100.0,
                            "progress_pct": (pct * 10.0).round() / 10.0,
                            "processing_fps": ((state.frames_decoded_total as f64 / (state.total_compute_s + chunk_t0.elapsed().as_secs_f64()).max(0.01)) * 10.0).round() / 10.0,
                            "delta_overlays": std::mem::take(&mut state.live_overlays),
                            "delta_time_positions": std::mem::take(&mut state.live_positions),
                            "delta_ball": std::mem::take(&mut state.live_ball),
                        }),
                    );
                }
                last_live_emit = Instant::now();
            }

            if last_metrics_emit.elapsed().as_secs_f64() >= 1.0 {
                let players = state.build_players_summary(f_idx + 1);
                let total_span = if state.end_frame_limit > state.start_frame {
                    (state.end_frame_limit - state.start_frame).max(1)
                } else {
                    1
                };
                let done_span = (f_idx + 1).saturating_sub(state.start_frame);
                rt.publish(
                    "metrics_update",
                    json!({
                        "job_id": job_id,
                        "horizon_s": (((f_idx + 1) as f64 / state.fps) * 100.0).round() / 100.0,
                        "progress_pct": (((done_span as f64 / total_span as f64) * 100.0).min(100.0) * 10.0).round() / 10.0,
                        "processing_fps": ((state.frames_decoded_total as f64 / (state.total_compute_s + chunk_t0.elapsed().as_secs_f64()).max(0.01)) * 10.0).round() / 10.0,
                        "total_players_tracked": players.len(),
                        "players": players,
                    }),
                );
                last_metrics_emit = Instant::now();
            }

            let reached_chunk = state.next_frame_idx.saturating_sub(chunk_start_f) >= state.chunk_frame_span;
            if reached_chunk || rt.pause_flag.load(Ordering::SeqCst) {
                let payload = state.finalize_chunk_payload(chunk_start_f, state.next_frame_idx, chunk_t0.elapsed().as_secs_f64());
                let c_idx = payload["chunk_index"].as_u64().unwrap_or(0);
                let cpath = self.chunks_dir(job_id).join(format!("chunk_{c_idx:04}.json"));
                let _ = atomic_write_json(&cpath, &payload);
                let _ = self.save_checkpoint(job_id, state);
                self.update_manifest_progress(job_id, &payload, "running", "Streaming live analysis...");
                rt.publish("chunk_completed", payload);
                chunk_start_f = state.next_frame_idx;
                chunk_t0 = Instant::now();
                if rt.pause_flag.load(Ordering::SeqCst) {
                    break;
                }
            }
        }
        let _ = dec_handle.join();

        if rt.cancel_flag.load(Ordering::SeqCst) {
            if let Some(mut m) = self.read_manifest(job_id) {
                m["status"] = json!("cancelled");
                m["status_detail"] = json!("Job cancelled by user.");
                let _ = atomic_write_json(&self.manifest_path(job_id), &m);
                rt.publish("job_cancelled", json!({ "job_id": job_id, "manifest": m }));
            }
            return;
        }

        if state.next_frame_idx > chunk_start_f && (!state.chunk_delta_overlays.is_empty() || !state.players.is_empty()) {
            let payload = state.finalize_chunk_payload(chunk_start_f, state.next_frame_idx, chunk_t0.elapsed().as_secs_f64());
            let c_idx = payload["chunk_index"].as_u64().unwrap_or(0);
            let cpath = self.chunks_dir(job_id).join(format!("chunk_{c_idx:04}.json"));
            let _ = atomic_write_json(&cpath, &payload);
            let _ = self.save_checkpoint(job_id, state);
            rt.publish("chunk_completed", payload);
        }

        if rt.pause_flag.load(Ordering::SeqCst) {
            if let Some(mut m) = self.read_manifest(job_id) {
                m["status"] = json!("paused");
                m["status_detail"] = json!(format!("Paused safely at frame {}", state.next_frame_idx));
                let _ = atomic_write_json(&self.manifest_path(job_id), &m);
                rt.publish("job_paused", json!({ "job_id": job_id, "manifest": m }));
            }
        } else if let Some(mut m) = self.read_manifest(job_id) {
            m["status"] = json!("completed");
            m["progress_pct"] = json!(100.0);
            m["status_detail"] = json!("Full continuous Rust analysis complete!");
            let _ = atomic_write_json(&self.manifest_path(job_id), &m);
            rt.publish("job_completed", json!({ "job_id": job_id, "manifest": m }));
        }
    }

    fn update_manifest_progress(&self, job_id: &str, payload: &Value, status: &str, detail: &str) {
        if let Some(mut m) = self.read_manifest(job_id) {
            m["status"] = json!(status);
            m["status_detail"] = json!(detail);
            m["last_completed_chunk"] = payload["chunk_index"].clone();
            m["next_frame_idx"] = payload["chunk_end_frame"].clone();
            m["horizon_s"] = payload["horizon_s"].clone();
            m["progress_pct"] = payload["progress_pct"].clone();
            m["processing_fps"] = payload["processing_fps"].clone();
            let _ = atomic_write_json(&self.manifest_path(job_id), &m);
        }
    }

    fn mark_error(&self, job_id: &str, rt: &JobRuntime, err: &str) {
        if let Some(mut m) = self.read_manifest(job_id) {
            m["status"] = json!("error");
            m["status_detail"] = json!(err);
            let _ = atomic_write_json(&self.manifest_path(job_id), &m);
            rt.publish("job_error", json!({ "job_id": job_id, "error": err, "manifest": m }));
        }
    }

    pub fn pause_job(&self, job_id: &str) -> Option<Value> {
        let mut m = self.read_manifest(job_id)?;
        let rt = self.get_or_create_runtime(job_id);
        rt.pause_flag.store(true, Ordering::SeqCst);
        if m["status"].as_str() == Some("running") {
            m["status_detail"] = json!("Pausing cleanly and saving checkpoint...");
            let _ = atomic_write_json(&self.manifest_path(job_id), &m);
        }
        Some(m)
    }

    pub fn cancel_job(&self, job_id: &str) -> Option<Value> {
        let mut m = self.read_manifest(job_id)?;
        let rt = self.get_or_create_runtime(job_id);
        rt.cancel_flag.store(true, Ordering::SeqCst);
        if matches!(m["status"].as_str(), Some("paused" | "running")) {
            m["status"] = json!("cancelled");
            m["status_detail"] = json!("Job cancelled by user.");
            let _ = atomic_write_json(&self.manifest_path(job_id), &m);
            rt.publish("job_cancelled", json!({ "job_id": job_id, "manifest": m }));
        }
        Some(m)
    }

    pub fn resume_job(self: &Arc<Self>, job_id: &str) -> Result<Option<Value>, String> {
        let Some(mut m) = self.read_manifest(job_id) else {
            return Ok(None);
        };
        if matches!(m["status"].as_str(), Some("running" | "completed")) {
            return Ok(Some(m));
        }
        let sp = PathBuf::from(m["source_video_path"].as_str().unwrap_or(""));
        if !sp.is_file() {
            return Err(format!("Source video no longer exists on disk ({}). Cannot resume this job.", sp.display()));
        }
        let Some(state) = self.load_checkpoint(job_id) else {
            return Err("Checkpoint missing for job; cannot resume.".into());
        };
        m["status"] = json!("running");
        m["status_detail"] = json!(format!("Resuming from frame {}...", state.next_frame_idx));
        atomic_write_json(&self.manifest_path(job_id), &m)?;
        self.start_worker(job_id.to_string(), state);
        Ok(Some(m))
    }

    pub fn merge_players(&self, job_id: &str, source_id: i64, target_id: i64) -> Result<Option<Value>, String> {
        if self.read_manifest(job_id).is_none() {
            return Ok(None);
        }
        if source_id == target_id {
            return Err("Source and target player IDs must be different.".into());
        }
        let cdir = self.chunks_dir(job_id);
        let mut files: Vec<PathBuf> = fs::read_dir(&cdir)
            .map_err(|_| "No saved chunks found for this job.".to_string())?
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("chunk_") && n.ends_with(".json")))
            .collect();
        files.sort();

        let src_key = source_id.to_string();
        let dst_key = target_id.to_string();
        let mut updated_chunks = Vec::new();

        for cf in files {
            let mut ch: Value = serde_json::from_str(&fs::read_to_string(&cf).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;
            if let Some(ovs) = ch["delta_overlays"].as_array_mut() {
                for ov in ovs {
                    if let Some(boxes) = ov[1].as_array_mut() {
                        for b in boxes {
                            if b[0].as_i64() == Some(source_id) {
                                b[0] = json!(target_id);
                            }
                        }
                    }
                }
            }
            if let Some(dpos) = ch["delta_time_positions"].as_object_mut()
                && let Some(src_pts) = dpos.remove(&src_key)
                && let Some(arr) = src_pts.as_array()
            {
                let mut merged = dpos
                    .get(&dst_key)
                    .and_then(|v| v.as_array())
                    .cloned()
                    .unwrap_or_default();
                merged.extend(arr.iter().cloned());
                merged.sort_by(|a, b| {
                    a[0].as_f64()
                        .unwrap_or(0.0)
                        .partial_cmp(&b[0].as_f64().unwrap_or(0.0))
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                dpos.insert(dst_key.clone(), Value::Array(merged));
            }
            if let Some(players) = ch["players"].as_array_mut() {
                let src_idx = players.iter().position(|p| p["id"].as_i64() == Some(source_id));
                let dst_idx = players.iter().position(|p| p["id"].as_i64() == Some(target_id));
                match (src_idx, dst_idx) {
                    (Some(si), Some(di)) => {
                        let src_e = players.remove(si);
                        let adj_di = if si < di { di - 1 } else { di };
                        let dst_e = &mut players[adj_di];
                        let f_src = src_e["frames_active"].as_u64().unwrap_or(1).max(1) as f64;
                        let f_dst = dst_e["frames_active"].as_u64().unwrap_or(1).max(1) as f64;
                        let f_tot = f_src + f_dst;
                        dst_e["frames_active"] = json!((f_tot) as u64);
                        let d_sum = dst_e["distance_m"].as_f64().unwrap_or(0.0) + src_e["distance_m"].as_f64().unwrap_or(0.0);
                        dst_e["distance_m"] = json!((d_sum * 10.0).round() / 10.0);
                        let top = dst_e["top_speed_kmh"].as_f64().unwrap_or(0.0).max(src_e["top_speed_kmh"].as_f64().unwrap_or(0.0));
                        dst_e["top_speed_kmh"] = json!((top * 10.0).round() / 10.0);
                        let avg = (dst_e["avg_speed_kmh"].as_f64().unwrap_or(0.0) * f_dst
                            + src_e["avg_speed_kmh"].as_f64().unwrap_or(0.0) * f_src)
                            / f_tot;
                        dst_e["avg_speed_kmh"] = json!((avg * 10.0).round() / 10.0);
                    }
                    (Some(si), None) => {
                        players[si]["id"] = json!(target_id);
                    }
                    _ => {}
                }
                ch["total_players_tracked"] = json!(players.len());
            }
            atomic_write_json(&cf, &ch)?;
            updated_chunks.push(ch);
        }

        if let Some(mut state) = self.load_checkpoint(job_id)
            && state.merge_player_ids(source_id, target_id)
        {
            let _ = self.save_checkpoint(job_id, &state);
        }

        Ok(Some(json!({
            "status": "ok",
            "job_id": job_id,
            "source_id": source_id,
            "target_id": target_id,
            "chunks": updated_chunks,
        })))
    }

    pub fn delete_job(&self, job_id: &str) -> Option<Value> {
        let manifest = self.read_manifest(job_id)?;
        if let Ok(map) = self.runtimes.lock()
            && let Some(rt) = map.get(job_id)
        {
            rt.cancel_flag.store(true, Ordering::SeqCst);
        }
        let freed = self.remove_job_artifacts(job_id, Some(&manifest));
        if let Ok(mut map) = self.runtimes.lock() {
            map.remove(job_id);
        }
        Some(json!({
            "status": "deleted",
            "job_id": job_id,
            "freed_bytes": freed,
            "storage": self.get_storage_stats(),
        }))
    }

    fn dir_size_bytes(dir: &Path) -> (u64, usize) {
        let mut total = 0u64;
        let mut count = 0usize;
        let Ok(entries) = fs::read_dir(dir) else {
            return (0, 0);
        };
        for e in entries.flatten() {
            let p = e.path();
            if p.is_dir() {
                let (b, c) = Self::dir_size_bytes(&p);
                total += b;
                count += c;
            } else if let Ok(meta) = p.metadata() {
                total += meta.len();
                count += 1;
            }
        }
        (total, count)
    }

    fn referenced_upload_paths(&self) -> HashSet<PathBuf> {
        let mut refs = HashSet::new();
        let uploads_root = fs::canonicalize(&self.uploads_dir).unwrap_or_else(|_| self.uploads_dir.clone());
        if let Ok(entries) = fs::read_dir(&self.jobs_dir) {
            for e in entries.flatten() {
                let mf = e.path().join("manifest.json");
                if let Ok(raw) = fs::read_to_string(mf)
                    && let Ok(v) = serde_json::from_str::<Value>(&raw)
                    && !v["is_local_reference"].as_bool().unwrap_or(false)
                    && let Some(sp) = v["source_video_path"].as_str()
                    && let Ok(canon) = fs::canonicalize(sp)
                    && canon.starts_with(&uploads_root)
                {
                    refs.insert(canon);
                }
            }
        }
        refs
    }

    fn remove_job_artifacts(&self, job_id: &str, manifest: Option<&Value>) -> u64 {
        let mut freed = 0u64;
        let jdir = self.job_dir(job_id);
        if jdir.exists() {
            freed += Self::dir_size_bytes(&jdir).0;
            let _ = fs::remove_dir_all(&jdir);
        }
        if let Ok(entries) = fs::read_dir(&self.outputs_dir) {
            let prefix = format!("{job_id}_");
            for e in entries.flatten() {
                let p = e.path();
                if p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with(&prefix))
                    && let Ok(m) = p.metadata()
                {
                    freed += m.len();
                    let _ = fs::remove_file(p);
                }
            }
        }
        if let Some(m) = manifest
            && !m["is_local_reference"].as_bool().unwrap_or(false)
            && let Some(sp) = m["source_video_path"].as_str()
            && let Ok(canon) = fs::canonicalize(sp)
        {
            let uploads_root = fs::canonicalize(&self.uploads_dir).unwrap_or_else(|_| self.uploads_dir.clone());
            if canon.starts_with(&uploads_root) && !self.referenced_upload_paths().contains(&canon)
                && let Ok(meta) = canon.metadata()
            {
                freed += meta.len();
                let _ = fs::remove_file(canon);
            }
        }
        freed
    }

    pub fn get_storage_stats(&self) -> Value {
        let (uploads_bytes, uploads_count) = Self::dir_size_bytes(&self.uploads_dir);
        let (outputs_bytes, outputs_count) = Self::dir_size_bytes(&self.outputs_dir);
        let (jobs_bytes, _) = Self::dir_size_bytes(&self.jobs_dir);
        let jobs_count = fs::read_dir(&self.jobs_dir)
            .map(|rd| rd.flatten().filter(|e| e.path().join("manifest.json").exists()).count())
            .unwrap_or(0);
        let total_bytes = uploads_bytes + outputs_bytes + jobs_bytes;
        json!({
            "uploads_bytes": uploads_bytes,
            "uploads_mb": ((uploads_bytes as f64 / 1048576.0) * 100.0).round() / 100.0,
            "uploads_count": uploads_count,
            "outputs_bytes": outputs_bytes,
            "outputs_mb": ((outputs_bytes as f64 / 1048576.0) * 100.0).round() / 100.0,
            "outputs_count": outputs_count,
            "jobs_bytes": jobs_bytes,
            "jobs_mb": ((jobs_bytes as f64 / 1048576.0) * 100.0).round() / 100.0,
            "jobs_count": jobs_count,
            "total_bytes": total_bytes,
            "total_mb": ((total_bytes as f64 / 1048576.0) * 100.0).round() / 100.0,
        })
    }

    pub fn cleanup_storage(&self, max_jobs: usize, temp_ttl_hours: f64, clear_finished: bool) -> Value {
        let mut freed_bytes = 0u64;
        let mut deleted_jobs = 0usize;
        let mut deleted_files = 0usize;
        let ttl_secs = (temp_ttl_hours.max(0.0)) * 3600.0;
        let now = SystemTime::now();

        let manifests = self.list_jobs(10_000);
        let mut kept_finished = 0usize;
        for m in manifests {
            let status = m["status"].as_str().unwrap_or("");
            if matches!(status, "completed" | "cancelled" | "error") {
                if clear_finished || kept_finished >= max_jobs {
                    if let Some(jid) = m["job_id"].as_str() {
                        freed_bytes += self.remove_job_artifacts(jid, Some(&m));
                        deleted_jobs += 1;
                    }
                } else {
                    kept_finished += 1;
                }
            }
        }

        let referenced = self.referenced_upload_paths();
        if let Ok(entries) = fs::read_dir(&self.uploads_dir) {
            for e in entries.flatten() {
                let p = e.path();
                if p.is_file()
                    && let Ok(canon) = fs::canonicalize(&p)
                    && !referenced.contains(&canon)
                    && let Ok(meta) = p.metadata()
                {
                    let age = meta.modified().ok().and_then(|t| now.duration_since(t).ok()).map(|d| d.as_secs_f64()).unwrap_or(0.0);
                    if clear_finished || age >= ttl_secs {
                        freed_bytes += meta.len();
                        if fs::remove_file(&p).is_ok() {
                            deleted_files += 1;
                        }
                    }
                }
            }
        }
        if let Ok(entries) = fs::read_dir(&self.outputs_dir) {
            for e in entries.flatten() {
                let p = e.path();
                if p.is_file()
                    && let Ok(meta) = p.metadata()
                {
                    let age = meta.modified().ok().and_then(|t| now.duration_since(t).ok()).map(|d| d.as_secs_f64()).unwrap_or(0.0);
                    if clear_finished || age >= ttl_secs {
                        freed_bytes += meta.len();
                        if fs::remove_file(&p).is_ok() {
                            deleted_files += 1;
                        }
                    }
                }
            }
        }

        json!({
            "deleted_jobs": deleted_jobs,
            "deleted_files": deleted_files,
            "freed_bytes": freed_bytes,
            "storage": self.get_storage_stats(),
        })
    }

    pub fn export_annotated_video(&self, job_id: &str) -> Result<String, String> {
        let mut manifest = self.read_manifest(job_id).ok_or_else(|| format!("Unknown job_id: {job_id}"))?;
        let chunks = self.load_completed_chunks(job_id);
        if chunks.is_empty() {
            return Err("No completed chunks available to export yet.".into());
        }

        let source_path = manifest["source_video_path"].as_str().unwrap_or("");
        let fps = manifest["fps"].as_f64().unwrap_or(25.0);
        let width = manifest["width"].as_u64().unwrap_or(1280) as usize;
        let height = manifest["height"].as_u64().unwrap_or(720) as usize;
        let start_f = manifest["start_frame"].as_u64().unwrap_or(0) as usize;
        let end_f = manifest["next_frame_idx"].as_u64().unwrap_or(start_f as u64) as usize;

        let final_name = format!("{job_id}_annotated.mp4");
        let final_path = self.outputs_dir.join(&final_name);

        let mut reader = FramePipeReader::spawn(Path::new(source_path), start_f, fps, width, height)?;
        let mut enc = Command::new("ffmpeg")
            .args([
                "-y", "-v", "error",
                "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-s", &format!("{width}x{height}"),
                "-r", &format!("{fps:.3}"),
                "-i", "pipe:0",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                final_path.to_str().ok_or("Invalid export path")?,
            ])
            .stdin(Stdio::piped())
            .spawn()
            .map_err(|e| format!("Failed to spawn ffmpeg encoder: {e}"))?;

        let mut stdin = enc.stdin.take().ok_or("No ffmpeg stdin")?;
        let mut overlays: Vec<(f64, Vec<Value>, Option<[f64; 2]>)> = Vec::new();
        for ch in &chunks {
            if let Some(arr) = ch["delta_overlays"].as_array() {
                for item in arr {
                    let ts = item[0].as_f64().unwrap_or(0.0);
                    let boxes = item[1].as_array().cloned().unwrap_or_default();
                    let ball = item[2].as_array().and_then(|b| {
                        Some([b.first()?.as_f64()?, b.get(1)?.as_f64()?])
                    });
                    overlays.push((ts, boxes, ball));
                }
            }
        }
        overlays.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

        let mut buf = Vec::new();
        let mut ov_idx = 0usize;
        for f_idx in start_f..end_f {
            if !reader.read_frame(&mut buf) {
                break;
            }
            let cur_t = f_idx as f64 / fps.max(1.0);
            while ov_idx + 1 < overlays.len()
                && (overlays[ov_idx + 1].0 - cur_t).abs() <= (overlays[ov_idx].0 - cur_t).abs()
            {
                ov_idx += 1;
            }
            if let Some((_, boxes, ball)) = overlays.get(ov_idx) {
                for b in boxes {
                    let is_w = b[1].as_i64().unwrap_or(0) == 1;
                    let color = if is_w { [255u8, 255, 255] } else { [0, 210, 255] };
                    let x1 = (b[2].as_f64().unwrap_or(0.0) * width as f64) as usize;
                    let y1 = (b[3].as_f64().unwrap_or(0.0) * height as f64) as usize;
                    let x2 = (b[4].as_f64().unwrap_or(0.0) * width as f64) as usize;
                    let y2 = (b[5].as_f64().unwrap_or(0.0) * height as f64) as usize;
                    draw_rect_rgb(&mut buf, width, height, x1, y1, x2, y2, color);
                }
                if let Some([bx, by]) = ball {
                    let px = (*bx * width as f64) as usize;
                    let py = (*by * height as f64) as usize;
                    draw_rect_rgb(&mut buf, width, height, px.saturating_sub(5), py.saturating_sub(5), px + 5, py + 5, [255, 215, 0]);
                }
            }
            if stdin.write_all(&buf).is_err() {
                break;
            }
        }
        drop(stdin);
        let _ = enc.wait();

        let export_url = format!("/outputs/{final_name}");
        manifest["export_video_url"] = json!(export_url);
        let _ = atomic_write_json(&self.manifest_path(job_id), &manifest);
        Ok(export_url)
    }
}

fn draw_rect_rgb(buf: &mut [u8], width: usize, height: usize, x1: usize, y1: usize, x2: usize, y2: usize, color: [u8; 3]) {
    let x1 = x1.min(width.saturating_sub(1));
    let x2 = x2.min(width.saturating_sub(1));
    let y1 = y1.min(height.saturating_sub(1));
    let y2 = y2.min(height.saturating_sub(1));
    if x2 <= x1 || y2 <= y1 {
        return;
    }
    for t in 0..2 {
        let yt = (y1 + t).min(height - 1);
        let yb = y2.saturating_sub(t);
        for x in x1..=x2 {
            let pt = (yt * width + x) * 3;
            buf[pt..pt + 3].copy_from_slice(&color);
            let pb = (yb * width + x) * 3;
            buf[pb..pb + 3].copy_from_slice(&color);
        }
        let xl = (x1 + t).min(width - 1);
        let xr = x2.saturating_sub(t);
        for y in y1..=y2 {
            let pl = (y * width + xl) * 3;
            buf[pl..pl + 3].copy_from_slice(&color);
            let pr = (y * width + xr) * 3;
            buf[pr..pr + 3].copy_from_slice(&color);
        }
    }
}
