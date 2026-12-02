
//! Embedded Axum HTTP + SSE + Range Video Server (100% API-compatible with `backend/app_server.py`).

use std::convert::Infallible;
use std::fs;
use std::io::Write;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::extract::{DefaultBodyLimit, Multipart, Path as AxumPath, Query, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::middleware::{self, Next};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Json, Response};
use axum::routing::{delete, get, post};
use axum::Router;
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokio::net::TcpListener;
use tower::ServiceExt;
use tower_http::cors::{Any, CorsLayer};
use tower_http::services::{ServeDir, ServeFile};

use crate::job_manager::{CreateJobParams, RustJobManager, detect_hardware};
use crate::video_io::extract_preview_frame_b64;

const ALLOWED_EXTENSIONS: &[&str] = &["mp4", "mkv", "mov", "avi", "webm", "m4v"];

#[derive(Clone)]
pub struct ServerState {
    pub manager: Arc<RustJobManager>,
    pub samples_dir: PathBuf,
    pub uploads_dir: PathBuf,
    pub outputs_dir: PathBuf,
    pub static_dir: PathBuf,
}

fn resolve_sample_video(samples_dir: &Path) -> PathBuf {
    let p = samples_dir.join("sample_match.mp4");
    if p.exists() {
        p
    } else {
        samples_dir.join("people_walking.mp4")
    }
}

fn validate_local_video_path(raw: &str) -> Result<PathBuf, (StatusCode, Json<Value>)> {
    let cleaned = raw.trim();
    if cleaned.is_empty() {
        return Err((StatusCode::BAD_REQUEST, Json(json!({"detail": "Local video path is empty"}))));
    }
    let resolved = fs::canonicalize(cleaned)
        .map_err(|e| (StatusCode::NOT_FOUND, Json(json!({"detail": format!("Local video file not found: {e}")}))))?;
    if !resolved.is_file() {
        return Err((StatusCode::NOT_FOUND, Json(json!({"detail": format!("Local video file not found: {cleaned}")}))));
    }
    let ext = resolved.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase();
    if !ALLOWED_EXTENSIONS.contains(&ext.as_str()) {
        return Err((StatusCode::BAD_REQUEST, Json(json!({"detail": format!("Unsupported video format '.{ext}'")}))) );
    }
    Ok(resolved)
}

fn save_dedup_bytes(uploads_dir: &Path, filename: &str, bytes: &[u8]) -> Result<(PathBuf, String), String> {
    let ext = Path::new(filename)
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_lowercase())
        .filter(|e| ALLOWED_EXTENSIONS.contains(&e.as_str()))
        .unwrap_or_else(|| "mp4".into());

    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let hex = format!("{:x}", hasher.finalize());
    let saved_name = format!("media_{}.{ext}", &hex[..16]);
    let target = uploads_dir.join(&saved_name);

    if !target.exists() {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
        let tmp = uploads_dir.join(format!("tmp_{nanos}.{ext}"));
        {
            let mut f = fs::File::create(&tmp).map_err(|e| e.to_string())?;
            f.write_all(bytes).map_err(|e| e.to_string())?;
            f.sync_all().map_err(|e| e.to_string())?;
        }
        fs::rename(&tmp, &target).map_err(|e| e.to_string())?;
    }
    Ok((target, saved_name))
}

async fn api_status() -> Json<Value> {
    let hw = detect_hardware();
    Json(json!({
        "status": "online",
        "engine": "rust-ort-trackforge",
        "version": "2.7.0",
        "available_trackers": ["botsort", "bytetrack"],
        "hardware": hw,
    }))
}

async fn api_hardware() -> Json<Value> {
    Json(serde_json::to_value(detect_hardware()).unwrap_or_default())
}

async fn api_preview_frame(
    State(st): State<ServerState>,
    mut multipart: Multipart,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let mut use_sample = false;
    let mut uploaded_filename: Option<String> = None;
    let mut local_video_path: Option<String> = None;
    let mut frame_idx: usize = 0;
    let mut file_bytes: Option<(String, Vec<u8>)> = None;

    while let Ok(Some(field)) = multipart.next_field().await {
        let name = field.name().unwrap_or("").to_string();
        match name.as_str() {
            "use_sample" => use_sample = field.text().await.unwrap_or_default() == "true",
            "uploaded_filename" => {
                let t = field.text().await.unwrap_or_default();
                if !t.is_empty() { uploaded_filename = Some(t); }
            }
            "local_video_path" => {
                let t = field.text().await.unwrap_or_default();
                if !t.is_empty() { local_video_path = Some(t); }
            }
            "frame_idx" => frame_idx = field.text().await.unwrap_or_default().parse().unwrap_or(0),
            "file" => {
                let fname = field.file_name().unwrap_or("match.mp4").to_string();
                let data = field.bytes().await.map_err(|e| (StatusCode::BAD_REQUEST, Json(json!({"detail": e.to_string()}))))?;
                file_bytes = Some((fname, data.to_vec()));
            }
            _ => {}
        }
    }

    let (video_path, saved_filename, source_url, resolved_local) = if let Some(lp) = local_video_path {
        let p = validate_local_video_path(&lp)?;
        let fname = p.file_name().and_then(|n| n.to_str()).unwrap_or("video.mp4").to_string();
        let p_str = p.to_string_lossy().into_owned();
        (p, Some(fname), String::new(), Some(p_str))
    } else if use_sample || (file_bytes.is_none() && uploaded_filename.is_none()) {
        let p = resolve_sample_video(&st.samples_dir);
        let fname = p.file_name().and_then(|n| n.to_str()).unwrap_or("sample_match.mp4").to_string();
        (p, Some(fname.clone()), format!("/samples/{fname}"), None)
    } else if let Some(uf) = uploaded_filename {
        let safe = Path::new(&uf).file_name().and_then(|n| n.to_str()).unwrap_or(&uf).to_string();
        let p = st.uploads_dir.join(&safe);
        if !p.exists() {
            return Err((StatusCode::NOT_FOUND, Json(json!({"detail": "Uploaded video not found"}))));
        }
        (p, Some(safe.clone()), format!("/uploads/{safe}"), None)
    } else if let Some((fname, bytes)) = file_bytes {
        let (p, saved) = save_dedup_bytes(&st.uploads_dir, &fname, &bytes)
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"detail": e}))))?;
        (p, Some(saved.clone()), format!("/uploads/{saved}"), None)
    } else {
        return Err((StatusCode::BAD_REQUEST, Json(json!({"detail": "Missing video input"}))));
    };

    let (meta, target_idx, ts, data_url) = extract_preview_frame_b64(&video_path, frame_idx)
        .map_err(|e| (StatusCode::BAD_REQUEST, Json(json!({"detail": e}))))?;

    Ok(Json(json!({
        "status": "ok",
        "uploaded_filename": saved_filename,
        "local_video_path": resolved_local,
        "source_video_url": source_url,
        "frame_idx": target_idx,
        "timestamp_s": ts,
        "fps": (meta.fps * 1000.0).round() / 1000.0,
        "total_frames": meta.total_frames,
        "duration_s": (meta.duration_s * 100.0).round() / 100.0,
        "width": meta.width,
        "height": meta.height,
        "preview_data_url": data_url,
    })))
}

async fn api_create_job(
    State(st): State<ServerState>,
    mut multipart: Multipart,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let mut use_sample = false;
    let mut uploaded_filename: Option<String> = None;
    let mut local_video_path: Option<String> = None;
    let mut tracker_type = "botsort".to_string();
    let mut chunk_seconds = 5usize;
    let mut sampling_stride = 1usize;
    let mut adaptive_detection = true;
    let mut start_frame = 0usize;
    let mut max_frames = 0usize;
    let mut target_player_id: Option<i64> = None;
    let mut file_bytes: Option<(String, Vec<u8>)> = None;

    while let Ok(Some(field)) = multipart.next_field().await {
        let name = field.name().unwrap_or("").to_string();
        match name.as_str() {
            "use_sample" => use_sample = field.text().await.unwrap_or_default() == "true",
            "uploaded_filename" => {
                let t = field.text().await.unwrap_or_default();
                if !t.is_empty() { uploaded_filename = Some(t); }
            }
            "local_video_path" => {
                let t = field.text().await.unwrap_or_default();
                if !t.is_empty() { local_video_path = Some(t); }
            }
            "tracker_type" => tracker_type = field.text().await.unwrap_or_else(|_| "botsort".into()),
            "chunk_seconds" => chunk_seconds = field.text().await.unwrap_or_default().parse().unwrap_or(5),
            "sampling_stride" => sampling_stride = field.text().await.unwrap_or_default().parse().unwrap_or(1),
            "adaptive_detection" => adaptive_detection = field.text().await.unwrap_or_default() != "false",
            "start_frame" => start_frame = field.text().await.unwrap_or_default().parse().unwrap_or(0),
            "max_frames" => max_frames = field.text().await.unwrap_or_default().parse().unwrap_or(0),
            "target_player_id" => target_player_id = field.text().await.unwrap_or_default().parse().ok(),
            "file" => {
                let fname = field.file_name().unwrap_or("match.mp4").to_string();
                let data = field.bytes().await.map_err(|e| (StatusCode::BAD_REQUEST, Json(json!({"detail": e.to_string()}))))?;
                file_bytes = Some((fname, data.to_vec()));
            }
            _ => {}
        }
    }

    let (video_path, source_url, source_name, is_local_ref) = if let Some(lp) = local_video_path {
        let p = validate_local_video_path(&lp)?;
        let fname = p.file_name().and_then(|n| n.to_str()).unwrap_or("video.mp4").to_string();
        (p, "__LOCAL_JOB_STREAM__".to_string(), fname, true)
    } else if use_sample || (file_bytes.is_none() && uploaded_filename.is_none()) {
        let p = resolve_sample_video(&st.samples_dir);
        let fname = p.file_name().and_then(|n| n.to_str()).unwrap_or("sample_match.mp4").to_string();
        (p, format!("/samples/{fname}"), fname, false)
    } else if let Some(uf) = uploaded_filename {
        let safe = Path::new(&uf).file_name().and_then(|n| n.to_str()).unwrap_or(&uf).to_string();
        let p = st.uploads_dir.join(&safe);
        if !p.exists() {
            return Err((StatusCode::NOT_FOUND, Json(json!({"detail": "Uploaded video not found"}))));
        }
        (p, format!("/uploads/{safe}"), safe, false)
    } else if let Some((fname, bytes)) = file_bytes {
        let (p, saved) = save_dedup_bytes(&st.uploads_dir, &fname, &bytes)
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"detail": e}))))?;
        (p, format!("/uploads/{saved}"), fname, false)
    } else {
        return Err((StatusCode::BAD_REQUEST, Json(json!({"detail": "Missing video"}))));
    };

    let manifest = st
        .manager
        .create_job(CreateJobParams {
            source_video_path: video_path.to_string_lossy().into_owned(),
            source_video_url: source_url,
            source_filename: source_name,
            is_local_reference: is_local_ref,
            tracker_type,
            chunk_seconds,
            sampling_stride,
            adaptive_detection,
            start_frame,
            max_frames,
            target_player_id,
        })
        .map_err(|e| (StatusCode::BAD_REQUEST, Json(json!({"detail": e}))))?;

    Ok(Json(json!({ "status": "started", "job": manifest })))
}

async fn api_list_jobs(State(st): State<ServerState>) -> Json<Value> {
    Json(json!({ "jobs": st.manager.list_jobs(12) }))
}

async fn api_get_job(
    State(st): State<ServerState>,
    AxumPath(job_id): AxumPath<String>,
) -> Result<Json<Value>, StatusCode> {
    let manifest = st.manager.read_manifest(&job_id).ok_or(StatusCode::NOT_FOUND)?;
    let chunks = st.manager.load_completed_chunks(&job_id);
    Ok(Json(json!({ "manifest": manifest, "chunks": chunks })))
}

#[derive(Deserialize)]
struct WindowQuery {
    t0: Option<f64>,
    t1: Option<f64>,
}

async fn api_job_window(
    State(st): State<ServerState>,
    AxumPath(job_id): AxumPath<String>,
    Query(q): Query<WindowQuery>,
) -> Result<Json<Value>, StatusCode> {
    if st.manager.read_manifest(&job_id).is_none() {
        return Err(StatusCode::NOT_FOUND);
    }
    Ok(Json(st.manager.load_window_overlays(&job_id, q.t0.unwrap_or(0.0), q.t1.unwrap_or(120.0))))
}

async fn api_pause_job(
    State(st): State<ServerState>,
    AxumPath(job_id): AxumPath<String>,
) -> Result<Json<Value>, StatusCode> {
    let m = st.manager.pause_job(&job_id).ok_or(StatusCode::NOT_FOUND)?;
    Ok(Json(json!({ "status": "ok", "job": m })))
}

async fn api_resume_job(
    State(st): State<ServerState>,
    AxumPath(job_id): AxumPath<String>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    match st.manager.resume_job(&job_id) {
        Ok(Some(m)) => Ok(Json(json!({ "status": "ok", "job": m }))),
        Ok(None) => Err((StatusCode::NOT_FOUND, Json(json!({"detail": "Job not found"})))),
        Err(e) => Err((StatusCode::BAD_REQUEST, Json(json!({"detail": e})))),
    }
}

async fn api_cancel_job(
    State(st): State<ServerState>,
    AxumPath(job_id): AxumPath<String>,
) -> Result<Json<Value>, StatusCode> {
    let m = st.manager.cancel_job(&job_id).ok_or(StatusCode::NOT_FOUND)?;
    Ok(Json(json!({ "status": "ok", "job": m })))
}

async fn api_delete_job(
    State(st): State<ServerState>,
    AxumPath(job_id): AxumPath<String>,
) -> Result<Json<Value>, StatusCode> {
    let res = st.manager.delete_job(&job_id).ok_or(StatusCode::NOT_FOUND)?;
    Ok(Json(res))
}

async fn api_export_video(
    State(st): State<ServerState>,
    AxumPath(job_id): AxumPath<String>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let mgr = Arc::clone(&st.manager);
    let url = tokio::task::spawn_blocking(move || mgr.export_annotated_video(&job_id))
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"detail": e.to_string()}))))?
        .map_err(|e| (StatusCode::BAD_REQUEST, Json(json!({"detail": e}))))?;
    Ok(Json(json!({ "status": "ok", "export_video_url": url })))
}

async fn api_merge_players(
    State(st): State<ServerState>,
    AxumPath(job_id): AxumPath<String>,
    mut multipart: Multipart,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let mut source_id: Option<i64> = None;
    let mut target_id: Option<i64> = None;
    while let Ok(Some(field)) = multipart.next_field().await {
        match field.name().unwrap_or("") {
            "source_id" => source_id = field.text().await.unwrap_or_default().parse().ok(),
            "target_id" => target_id = field.text().await.unwrap_or_default().parse().ok(),
            _ => {}
        }
    }
    let (Some(src), Some(dst)) = (source_id, target_id) else {
        return Err((StatusCode::BAD_REQUEST, Json(json!({"detail": "Missing source_id or target_id"}))));
    };
    match st.manager.merge_players(&job_id, src, dst) {
        Ok(Some(res)) => Ok(Json(res)),
        Ok(None) => Err((StatusCode::NOT_FOUND, Json(json!({"detail": "Job not found"})))),
        Err(e) => Err((StatusCode::BAD_REQUEST, Json(json!({"detail": e})))),
    }
}

async fn api_source_video(
    State(st): State<ServerState>,
    AxumPath(job_id): AxumPath<String>,
    headers: HeaderMap,
) -> Result<Response, StatusCode> {
    let m = st.manager.read_manifest(&job_id).ok_or(StatusCode::NOT_FOUND)?;
    let path = PathBuf::from(m["source_video_path"].as_str().unwrap_or(""));
    if !path.is_file() {
        return Err(StatusCode::NOT_FOUND);
    }
    let mut req = axum::http::Request::builder().uri("/video").body(axum::body::Body::empty()).unwrap();
    *req.headers_mut() = headers;
    ServeFile::new(path)
        .oneshot(req)
        .await
        .map(IntoResponse::into_response)
        .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)
}

async fn api_storage(State(st): State<ServerState>) -> Json<Value> {
    Json(st.manager.get_storage_stats())
}

async fn api_storage_cleanup(State(st): State<ServerState>, mut multipart: Multipart) -> Json<Value> {
    let mut clear_finished = false;
    while let Ok(Some(field)) = multipart.next_field().await {
        if field.name() == Some("clear_finished") {
            clear_finished = field.text().await.unwrap_or_default() == "true";
        }
    }
    Json(st.manager.cleanup_storage(15, 24.0, clear_finished))
}

#[derive(Deserialize)]
struct EventsQuery {
    after_chunk: Option<i64>,
}

async fn api_job_events(
    State(st): State<ServerState>,
    AxumPath(job_id): AxumPath<String>,
    Query(q): Query<EventsQuery>,
) -> Result<Sse<impl futures_util::Stream<Item = Result<Event, Infallible>>>, StatusCode> {
    let manifest = st.manager.read_manifest(&job_id).ok_or(StatusCode::NOT_FOUND)?;
    let ( _rt, rx ) = st.manager.subscribe_stream(&job_id);
    let mut last_sent = q.after_chunk.unwrap_or(-1);
    let existing = st.manager.load_completed_chunks(&job_id);
    let curr_manifest = st.manager.read_manifest(&job_id).unwrap_or(manifest);

    let stream = async_stream::stream! {
        for ch in existing {
            let idx = ch["chunk_index"].as_i64().unwrap_or(-1);
            if idx > last_sent {
                last_sent = idx;
                yield Ok(Event::default().event("chunk_completed").data(serde_json::to_string(&ch).unwrap_or_default()));
            }
        }
        match curr_manifest["status"].as_str().unwrap_or("") {
            "completed" => {
                yield Ok(Event::default().event("job_completed").data(json!({"job_id": job_id, "manifest": curr_manifest}).to_string()));
                return;
            }
            "paused" => {
                yield Ok(Event::default().event("job_paused").data(json!({"job_id": job_id, "manifest": curr_manifest}).to_string()));
                return;
            }
            "cancelled" => {
                yield Ok(Event::default().event("job_cancelled").data(json!({"job_id": job_id, "manifest": curr_manifest}).to_string()));
                return;
            }
            "error" => {
                yield Ok(Event::default().event("job_error").data(json!({"job_id": job_id, "error": curr_manifest["status_detail"], "manifest": curr_manifest}).to_string()));
                return;
            }
            _ => {}
        }

        loop {
            let rx_clone = rx.clone();
            let recv_res = tokio::task::spawn_blocking(move || rx_clone.recv_timeout(Duration::from_secs(15))).await;
            match recv_res {
                Ok(Ok(msg)) => {
                    if msg.event == "chunk_completed" {
                        let idx = msg.data["chunk_index"].as_i64().unwrap_or(-1);
                        if idx <= last_sent {
                            continue;
                        }
                        last_sent = idx;
                    }
                    let ev_name = msg.event.clone();
                    yield Ok(Event::default().event(&ev_name).data(serde_json::to_string(&msg.data).unwrap_or_default()));
                    if matches!(ev_name.as_str(), "job_completed" | "job_paused" | "job_cancelled" | "job_error") {
                        break;
                    }
                }
                Ok(Err(crossbeam_channel::RecvTimeoutError::Timeout)) => continue,
                _ => break,
            }
        }
    };

    Ok(Sse::new(stream).keep_alive(KeepAlive::default()))
}

async fn no_cache_static_middleware(req: axum::extract::Request, next: Next) -> Response {
    let path = req.uri().path().to_string();
    let mut res = next.run(req).await;
    if path == "/" || path.ends_with(".html") || path.ends_with(".js") || path.ends_with(".css") {
        let headers = res.headers_mut();
        headers.insert("Cache-Control", HeaderValue::from_static("no-cache, no-store, must-revalidate"));
        headers.insert("Pragma", HeaderValue::from_static("no-cache"));
        headers.insert("Expires", HeaderValue::from_static("0"));
    }
    res
}

pub fn build_router(state: ServerState) -> Router {
    let cors = CorsLayer::new().allow_origin(Any).allow_methods(Any).allow_headers(Any);
    Router::new()
        .route("/api/status", get(api_status))
        .route("/api/hardware", get(api_hardware))
        .route("/api/preview-frame", post(api_preview_frame))
        .route("/api/jobs", post(api_create_job).get(api_list_jobs))
        .route("/api/jobs/{job_id}", get(api_get_job))
        .route("/api/jobs/{job_id}", delete(api_delete_job))
        .route("/api/jobs/{job_id}/window", get(api_job_window))
        .route("/api/jobs/{job_id}/pause", post(api_pause_job))
        .route("/api/jobs/{job_id}/resume", post(api_resume_job))
        .route("/api/jobs/{job_id}/cancel", post(api_cancel_job))
        .route("/api/jobs/{job_id}/export-video", post(api_export_video))
        .route("/api/jobs/{job_id}/merge-players", post(api_merge_players))
        .route("/api/jobs/{job_id}/source-video", get(api_source_video))
        .route("/api/jobs/{job_id}/events", get(api_job_events))
        .route("/api/storage", get(api_storage))
        .route("/api/storage/cleanup", post(api_storage_cleanup))
        .nest_service("/samples", ServeDir::new(&state.samples_dir))
        .nest_service("/uploads", ServeDir::new(&state.uploads_dir))
        .nest_service("/outputs", ServeDir::new(&state.outputs_dir))
        .fallback_service(ServeDir::new(&state.static_dir))
        .layer(middleware::from_fn(no_cache_static_middleware))
        .layer(DefaultBodyLimit::max(1024 * 1024 * 1024 * 8)) // 8 GB browser upload limit
        .layer(cors)
        .with_state(state)
}

pub async fn run_server(addr: SocketAddr, state: ServerState) -> Result<(), String> {
    let listener = TcpListener::bind(addr).await.map_err(|e| e.to_string())?;
    axum::serve(listener, build_router(state))
        .await
        .map_err(|e| e.to_string())
}
