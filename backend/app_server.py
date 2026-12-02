"""FastAPI Backend Server for Sports Tracking & Video Analytics.

Serves an interactive web frontend and provides REST endpoints for video analysis.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import mimetypes
import os
import queue
import shutil
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import supervision as sv
from fastapi import FastAPI, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

try:
    from backend.pipeline.hardware import detect_hardware, get_detector as pipeline_get_detector
    from backend.pipeline.job_manager import JobManager, convert_to_h264
except ImportError:
    from pipeline.hardware import detect_hardware, get_detector as pipeline_get_detector
    from pipeline.job_manager import JobManager, convert_to_h264

from trackers import BoTSORTTracker, ByteTrackTracker, MotionAwareTraceAnnotator

app = FastAPI(title="Sports Tracker Studio API")

# Prevent browser from serving stale cached JS/CSS files
@app.middleware("http")
async def add_no_cache_headers(request: Request, call_next):
    response = await call_next(request)
    path = request.url.path
    if path.endswith((".js", ".css", ".html")) or path == "/":
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    return response

# Enable CORS for Tauri and mobile web clients
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs"
STATIC_DIR = BASE_DIR / "static"
SAMPLES_DIR = BASE_DIR / "samples"
JOBS_DIR = BASE_DIR / "jobs"

UPLOAD_DIR.mkdir(exist_ok=True, parents=True)
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)
STATIC_DIR.mkdir(exist_ok=True, parents=True)
SAMPLES_DIR.mkdir(exist_ok=True, parents=True)
JOBS_DIR.mkdir(exist_ok=True, parents=True)

job_manager = JobManager(JOBS_DIR, OUTPUT_DIR, UPLOAD_DIR)

ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v"}


def _validate_local_video_path(raw_path: str) -> Path:
    """Validate an existing local OS video path for zero-copy desktop processing."""
    cleaned = raw_path.strip()
    if not cleaned:
        raise HTTPException(status_code=400, detail="Local video path is empty")
    try:
        resolved = Path(cleaned).expanduser().resolve()
    except OSError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid local video path: {exc}") from exc
    if not resolved.is_file():
        raise HTTPException(status_code=404, detail=f"Local video file not found: {cleaned}")
    if resolved.suffix.lower() not in ALLOWED_VIDEO_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported video format '{resolved.suffix}'. Allowed: {sorted(ALLOWED_VIDEO_EXTENSIONS)}",
        )
    return resolved


def _save_dedup_upload(upload_file: UploadFile) -> tuple[Path, str]:
    """Stream browser upload to a content-hashed filename so identical retries don't duplicate gigabytes."""
    orig_suffix = Path(upload_file.filename or "match.mp4").suffix.lower()
    ext = orig_suffix if orig_suffix in ALLOWED_VIDEO_EXTENSIONS else ".mp4"
    tmp_path = UPLOAD_DIR / f"tmp_upload_{time.time_ns()}_{os.getpid()}{ext}"
    hasher = hashlib.sha256()
    try:
        with open(tmp_path, "wb") as buffer:
            while True:
                chunk = upload_file.file.read(4 * 1024 * 1024)
                if not chunk:
                    break
                hasher.update(chunk)
                buffer.write(chunk)
        saved_name = f"media_{hasher.hexdigest()[:16]}{ext}"
        target_path = UPLOAD_DIR / saved_name
        if target_path.exists():
            tmp_path.unlink(missing_ok=True)
        else:
            os.replace(tmp_path, target_path)
        return target_path, saved_name
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def get_detector():
    """Return adaptive RF-DETR Nano detector (CUDA/MPS/CPU)."""
    return pipeline_get_detector()


@app.get("/api/status")
def get_status() -> dict[str, Any]:
    """Health check endpoint for Tauri and frontend."""
    hw = detect_hardware()
    return {
        "status": "online",
        "engine": "roboflow-trackers",
        "version": "2.7.0",
        "available_trackers": ["botsort", "bytetrack"],
        "hardware": hw.to_dict(),
    }


@app.get("/api/hardware")
def get_hardware() -> dict[str, Any]:
    """Return detected compute profile and adaptive chunking recommendations."""
    return detect_hardware().to_dict()


def _resolve_sample_video() -> Path:
    sample_file = SAMPLES_DIR / "sample_match.mp4"
    if not sample_file.exists():
        sample_file = SAMPLES_DIR / "people_walking.mp4"
    return sample_file


@app.post("/api/preview-frame")
async def preview_reference_frame(
    file: UploadFile | None = None,
    use_sample: bool = Form(False),
    uploaded_filename: str | None = Form(None),
    local_video_path: str | None = Form(None),
    frame_idx: int = Form(0),
) -> dict[str, Any]:
    """Inspect video metadata and extract a reference frame JPEG thumbnail."""
    source_url = ""
    saved_filename = uploaded_filename
    resolved_local_path: str | None = None

    if local_video_path:
        video_path = _validate_local_video_path(local_video_path)
        saved_filename = video_path.name
        resolved_local_path = str(video_path)
    elif use_sample or (file is None and not uploaded_filename):
        video_path = _resolve_sample_video()
        saved_filename = video_path.name
        source_url = f"/samples/{video_path.name}"
    elif uploaded_filename:
        safe_name = Path(uploaded_filename).name
        video_path = UPLOAD_DIR / safe_name
        if not video_path.exists():
            raise HTTPException(status_code=404, detail="Uploaded video not found")
        source_url = f"/uploads/{safe_name}"
    else:
        if file is None:
            raise HTTPException(status_code=400, detail="Missing video file or local_video_path")
        video_path, saved_filename = _save_dedup_upload(file)
        source_url = f"/uploads/{saved_filename}"

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise HTTPException(status_code=400, detail="Unable to open video file")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    target_idx = max(0, min(frame_idx, max(0, total_frames - 1))) if total_frames > 0 else max(0, frame_idx)
    cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
    ret, frame = cap.read()
    cap.release()

    if not ret:
        raise HTTPException(status_code=400, detail="Unable to decode frame at requested index")

    preview_w = 480
    preview_h = max(1, int(height * (preview_w / max(width, 1))))
    thumb = cv2.resize(frame, (preview_w, preview_h), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", thumb, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    if not ok:
        raise HTTPException(status_code=500, detail="Failed to encode preview frame")

    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return {
        "status": "ok",
        "uploaded_filename": saved_filename,
        "local_video_path": resolved_local_path,
        "source_video_url": source_url,
        "frame_idx": target_idx,
        "timestamp_s": round(target_idx / max(fps, 1.0), 2),
        "fps": round(fps, 3),
        "total_frames": total_frames,
        "duration_s": round(total_frames / max(fps, 1.0), 2),
        "width": width,
        "height": height,
        "preview_data_url": f"data:image/jpeg;base64,{b64}",
    }


@app.post("/api/jobs")
async def create_tracking_job(
    file: UploadFile | None = None,
    use_sample: bool = Form(False),
    uploaded_filename: str | None = Form(None),
    local_video_path: str | None = Form(None),
    tracker_type: str = Form("botsort"),
    chunk_seconds: int = Form(5),
    sampling_stride: int = Form(1),
    adaptive_detection: bool = Form(True),
    start_frame: int = Form(0),
    max_frames: int = Form(0),
    target_player_id: int | None = Form(None),
) -> dict[str, Any]:
    """Create a stateful continuous + chunk-checkpointed analysis job and return immediately."""
    is_local_ref = False
    if local_video_path:
        video_path = _validate_local_video_path(local_video_path)
        source_url = "__LOCAL_JOB_STREAM__"
        source_name = video_path.name
        is_local_ref = True
    elif use_sample or (file is None and not uploaded_filename):
        video_path = _resolve_sample_video()
        source_url = f"/samples/{video_path.name}"
        source_name = video_path.name
    elif uploaded_filename:
        safe_name = Path(uploaded_filename).name
        video_path = UPLOAD_DIR / safe_name
        if not video_path.exists():
            raise HTTPException(status_code=404, detail="Uploaded video not found")
        source_url = f"/uploads/{safe_name}"
        source_name = safe_name
    else:
        if file is None:
            raise HTTPException(status_code=400, detail="Missing video file or local_video_path")
        video_path, saved_name = _save_dedup_upload(file)
        source_url = f"/uploads/{saved_name}"
        source_name = Path(file.filename or saved_name).name

    manifest = job_manager.create_job(
        source_video_path=str(video_path),
        source_video_url=source_url,
        source_filename=source_name,
        is_local_reference=is_local_ref,
        tracker_type=tracker_type,
        chunk_seconds=chunk_seconds,
        sampling_stride=sampling_stride,
        adaptive_detection=adaptive_detection,
        start_frame=start_frame,
        max_frames=max_frames,
        target_player_id=target_player_id,
    )
    return {"status": "started", "job": manifest}


@app.get("/api/jobs")
def list_tracking_jobs() -> dict[str, Any]:
    """List saved/resumable tracking jobs."""
    return {"jobs": job_manager.list_jobs()}


@app.get("/api/jobs/{job_id}")
def get_tracking_job(job_id: str) -> dict[str, Any]:
    """Return job manifest and all completed chunks for recovery/reload."""
    manifest = job_manager.read_manifest(job_id)
    if manifest is None:
        raise HTTPException(status_code=404, detail="Job not found")
    chunks = job_manager.load_completed_chunks(job_id)
    return {"manifest": manifest, "chunks": chunks}


@app.get("/api/jobs/{job_id}/window")
def get_tracking_job_window(job_id: str, t0: float = 0.0, t1: float = 120.0) -> dict[str, Any]:
    """Hydrate saved frame overlays and ball points within [t0, t1] for 90-min scrubbing."""
    manifest = job_manager.read_manifest(job_id)
    if manifest is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job_manager.load_window_overlays(job_id, t0, t1)


@app.post("/api/jobs/{job_id}/pause")
def pause_tracking_job(job_id: str) -> dict[str, Any]:
    """Request safe checkpoint pause after current chunk finishes."""
    manifest = job_manager.pause_job(job_id)
    if manifest is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return {"status": "ok", "job": manifest}


@app.post("/api/jobs/{job_id}/resume")
def resume_tracking_job(job_id: str) -> dict[str, Any]:
    """Resume an interrupted or paused job cleanly from its last checkpoint."""
    try:
        manifest = job_manager.resume_job(job_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if manifest is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return {"status": "ok", "job": manifest}


@app.post("/api/jobs/{job_id}/cancel")
def cancel_tracking_job(job_id: str) -> dict[str, Any]:
    """Cancel an active or paused job."""
    manifest = job_manager.cancel_job(job_id)
    if manifest is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return {"status": "ok", "job": manifest}


@app.post("/api/jobs/{job_id}/export-video")
def export_job_video(job_id: str) -> dict[str, Any]:
    """Render downloadable H.264 annotated MP4 from completed chunks on demand."""
    try:
        export_url = job_manager.export_annotated_video(job_id)
        return {"status": "ok", "export_video_url": export_url}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/jobs/{job_id}/merge-players")
def merge_job_players(
    job_id: str,
    source_id: int = Form(...),
    target_id: int = Form(...),
) -> dict[str, Any]:
    """Merge two split track IDs into one player across saved chunks and checkpoint."""
    try:
        res = job_manager.merge_players(job_id, source_id, target_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if res is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return res


@app.get("/api/jobs/{job_id}/source-video")
def stream_job_source_video(job_id: str) -> FileResponse:
    """Stream a job's original source video directly from its local path via HTTP Range."""
    manifest = job_manager.read_manifest(job_id)
    if manifest is None:
        raise HTTPException(status_code=404, detail="Job not found")
    video_path = Path(str(manifest.get("source_video_path", "")))
    if not video_path.is_file():
        raise HTTPException(status_code=404, detail="Original local video file no longer exists on disk")
    media_type, _ = mimetypes.guess_type(str(video_path))
    return FileResponse(
        path=str(video_path),
        media_type=media_type or "video/mp4",
        filename=manifest.get("source_filename") or video_path.name,
    )


@app.delete("/api/jobs/{job_id}")
def delete_tracking_job(job_id: str) -> dict[str, Any]:
    """Delete a job's checkpoints, exported clips, and any orphaned temp upload copy."""
    res = job_manager.delete_job(job_id)
    if res is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return res


@app.get("/api/storage")
def get_storage_usage() -> dict[str, Any]:
    """Return disk space used by temp uploads, exported videos, and job checkpoints."""
    return job_manager.get_storage_stats()


@app.post("/api/storage/cleanup")
def cleanup_storage(clear_finished: bool = Form(False)) -> dict[str, Any]:
    """Purge stale temp files or all finished jobs while keeping running/paused jobs intact."""
    return job_manager.cleanup_storage(clear_finished=clear_finished)


@app.get("/api/jobs/{job_id}/events")
async def stream_job_events(job_id: str, after_chunk: int = -1):
    """Server-Sent Events (SSE) stream delivering incremental chunks in real time."""
    manifest = job_manager.read_manifest(job_id)
    if manifest is None:
        raise HTTPException(status_code=404, detail="Job not found")

    async def event_generator():
        rt, q = job_manager.subscribe_stream(job_id)
        last_sent_chunk = int(after_chunk)

        def _format_sse(event_name: str, data_obj: dict[str, Any]) -> str:
            return f"event: {event_name}\ndata: {json.dumps(data_obj, separators=(',', ':'))}\n\n"

        try:
            # 1. Catch up cleanly on any chunks already persisted before stream connected
            existing_chunks = job_manager.load_completed_chunks(job_id)
            for ch in existing_chunks:
                c_idx = int(ch.get("chunk_index", -1))
                if c_idx > last_sent_chunk:
                    last_sent_chunk = c_idx
                    yield _format_sse("chunk_completed", ch)

            curr_manifest = job_manager.read_manifest(job_id) or manifest
            status = curr_manifest.get("status")
            if status == "completed":
                yield _format_sse("job_completed", {"job_id": job_id, "manifest": curr_manifest})
                return
            if status == "paused":
                yield _format_sse("job_paused", {"job_id": job_id, "manifest": curr_manifest})
                return
            if status == "cancelled":
                yield _format_sse("job_cancelled", {"job_id": job_id, "manifest": curr_manifest})
                return
            if status == "error":
                yield _format_sse(
                    "job_error",
                    {"job_id": job_id, "error": curr_manifest.get("status_detail", "Error"), "manifest": curr_manifest},
                )
                return

            # 2. Stream continuous frame batches, throttled metrics, and chunk commits
            while True:
                try:
                    msg = await asyncio.to_thread(q.get, True, 15.0)
                except queue.Empty:
                    yield ": keepalive\n\n"
                    continue

                ev = msg["event"]
                data = msg["data"]
                if ev == "chunk_completed":
                    c_idx = int(data.get("chunk_index", -1))
                    if c_idx <= last_sent_chunk:
                        continue
                    last_sent_chunk = c_idx
                yield _format_sse(ev, data)
                if ev in ("job_completed", "job_paused", "job_cancelled", "job_error"):
                    break
        finally:
            rt.unsubscribe(q)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/analyze")
async def analyze_video(
    file: UploadFile | None = None,
    use_sample: bool = Form(False),
    tracker_type: str = Form("bytetrack"),
    max_frames: int = Form(60),
    target_player_id: int | None = Form(None),
):
    """Analyze an uploaded video or the built-in sample clip."""
    start_time = time.time()
    detector = get_detector()

    # Determine input video path
    if use_sample or file is None:
        sample_file = SAMPLES_DIR / "sample_match.mp4"
        if not sample_file.exists():
            sample_file = SAMPLES_DIR / "people_walking.mp4"
        input_video_path = str(sample_file)
    else:
        temp_input = UPLOAD_DIR / f"upload_{int(time.time())}_{file.filename}"
        with open(temp_input, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        input_video_path = str(temp_input)

    cap = cv2.VideoCapture(input_video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Initialize tracker with sports-tuned thresholds for distant/small players
    if tracker_type.lower() == "botsort":
        tracker = BoTSORTTracker(
            lost_track_buffer=60,
            frame_rate=fps,
            enable_cmc=True,
            cmc_method="sparseOptFlow",
            track_activation_threshold=0.30,
            high_conf_det_threshold=0.25,
        )
    else:
        tracker = ByteTrackTracker(
            lost_track_buffer=60,
            frame_rate=fps,
            track_activation_threshold=0.30,
            high_conf_det_threshold=0.25,
        )

    # Setup annotators
    box_annotator = sv.BoxAnnotator(thickness=2)
    label_annotator = sv.LabelAnnotator(text_scale=0.5, text_thickness=1)
    trace_annotator = MotionAwareTraceAnnotator(trace_length=45, thickness=2)

    job_id = f"job_{int(time.time())}"
    raw_output_path = str(OUTPUT_DIR / f"{job_id}_raw.mp4")
    web_output_path = str(OUTPUT_DIR / f"{job_id}.mp4")

    out = cv2.VideoWriter(
        raw_output_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    frame_idx = 0
    player_stats: dict[int, dict[str, Any]] = {}
    unique_ids_set = set()
    ball_detections: list[list[float]] = []
    action_centers: list[list[float]] = []

    while cap.isOpened() and (max_frames <= 0 or frame_idx < max_frames):
        ret, frame = cap.read()
        if not ret:
            break

        current_time_sec = round(frame_idx / fps, 2)

        # 1. Detection
        predictions = detector(frame)
        ball_xy = None
        if not predictions:
            detections = sv.Detections.empty()
        else:
            raw_detections = predictions[0].to_supervision()
            if len(raw_detections) > 0 and raw_detections.class_id is not None:
                # Detect sports ball (COCO class 32 or 37)
                ball_mask = np.isin(raw_detections.class_id, [32, 36, 37]) & (raw_detections.confidence > 0.10)
                if np.any(ball_mask):
                    ball_dets = raw_detections[ball_mask]
                    best_ball_idx = int(np.argmax(ball_dets.confidence))
                    bbox = ball_dets.xyxy[best_ball_idx]
                    bx = float((bbox[0] + bbox[2]) / 2)
                    by = float((bbox[1] + bbox[3]) / 2)
                    ball_xy = (bx, by)
                    ball_detections.append([current_time_sec, round(bx / width, 4), round(by / height, 4)])

                # Filter for people (class_id 1 in RF-DETR, 0 in standard COCO)
                detections = raw_detections[np.isin(raw_detections.class_id, [0, 1])]

                # Pitch grass line detection: discard people in stands, security guards, and bench staff
                # Bounding box bottom (feet) must be on the active pitch grass
                if len(detections) > 0:
                    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                    green_mask = cv2.inRange(hsv, (30, 35, 35), (90, 255, 255))
                    row_green = np.mean(green_mask > 0, axis=1)
                    pitch_y_start = int(np.argmax(row_green > 0.40)) if np.any(row_green > 0.40) else int(height * 0.15)
                    if pitch_y_start > 0:
                        on_pitch = detections.xyxy[:, 3] > pitch_y_start
                        detections = detections[on_pitch]
            else:
                detections = sv.Detections.empty()

        # 2. Tracking
        tracked = tracker.update(detections, frame=frame)

        # Track action center (centroid of players on pitch for tactical focal point)
        if len(tracked) > 0:
            cx_mean = float(np.mean((tracked.xyxy[:, 0] + tracked.xyxy[:, 2]) / 2))
            cy_mean = float(np.mean((tracked.xyxy[:, 1] + tracked.xyxy[:, 3]) / 2))
            action_centers.append([current_time_sec, round(cx_mean / width, 4), round(cy_mean / height, 4)])

        # 3. Stats accumulation
        for box, tid in zip(tracked.xyxy, tracked.tracker_id):
            if tid == -1:
                continue
            tid_int = int(tid)
            unique_ids_set.add(tid_int)
            center_x = (box[0] + box[2]) / 2
            center_y = (box[1] + box[3]) / 2
            box_height = float(box[3] - box[1])

            # Sample jersey color from torso (upper-middle of bounding box)
            try:
                torso_y1 = int(box[1] + box_height * 0.2)
                torso_y2 = int(box[1] + box_height * 0.5)
                torso_x1 = int(box[0] + (box[2] - box[0]) * 0.3)
                torso_x2 = int(box[0] + (box[2] - box[0]) * 0.7)
                torso_crop = frame[max(0, torso_y1) : min(height, torso_y2), max(0, torso_x1) : min(width, torso_x2)]
                if torso_crop.size > 0:
                    avg_color = torso_crop.mean(axis=(0, 1))  # BGR
                    jersey_brightness = float(0.299 * avg_color[2] + 0.587 * avg_color[1] + 0.114 * avg_color[0])
                else:
                    jersey_brightness = 128.0
            except Exception:
                jersey_brightness = 128.0

            if tid_int not in player_stats:
                player_stats[tid_int] = {
                    "id": tid_int,
                    "first_seen": frame_idx,
                    "last_seen": frame_idx,
                    "positions": [(float(center_x), float(center_y))],
                    "heights": [box_height],
                    "jersey_brightness": [jersey_brightness],
                    "frame_timestamps": [current_time_sec],
                    "instant_speeds_kmh": [0.0],
                }
            else:
                player_stats[tid_int]["positions"].append((float(center_x), float(center_y)))
                player_stats[tid_int]["heights"].append(box_height)
                player_stats[tid_int]["jersey_brightness"].append(jersey_brightness)
                player_stats[tid_int]["frame_timestamps"].append(current_time_sec)
                player_stats[tid_int]["last_seen"] = frame_idx

                # Compute calibrated physical movement
                # Average player height ~1.78 meters
                player_median_h = float(np.median(player_stats[tid_int]["heights"]))
                m_per_px = 1.78 / max(player_median_h, 20.0)

                last_pos = player_stats[tid_int]["positions"][-2]
                dist_px = float(np.hypot(center_x - last_pos[0], center_y - last_pos[1]))
                dist_m = dist_px * m_per_px
                speed_kmh = (dist_m * fps) * 3.6

                # Physical speed sanity clamp: elite soccer sprint cap is ~38 km/h (Mbappé).
                # Clamps tracking ID swaps and camera whip pan spikes from corrupting metrics.
                if speed_kmh > 38.0:
                    valid_prev = [s for s in player_stats[tid_int]["instant_speeds_kmh"] if s <= 38.0]
                    speed_kmh = float(valid_prev[-1]) if valid_prev else 0.0

                player_stats[tid_int]["instant_speeds_kmh"].append(speed_kmh)

        # 4. Optional target player filter
        if target_player_id is not None:
            mask = tracked.tracker_id == target_player_id
            tracked = tracked[mask]
            labels = [f"LOCKED: #{tid}" for tid in tracked.tracker_id]
        else:
            labels = [f"#{tid}" for tid in tracked.tracker_id]

        # 5. Annotation
        annotated = frame.copy()
        annotated = trace_annotator.annotate(scene=annotated, detections=tracked)
        annotated = box_annotator.annotate(scene=annotated, detections=tracked)
        annotated = label_annotator.annotate(scene=annotated, detections=tracked, labels=labels)

        # Draw detected ball on video
        if ball_xy is not None:
            bx_i, by_i = int(ball_xy[0]), int(ball_xy[1])
            cv2.circle(annotated, (bx_i, by_i), 7, (0, 215, 255), -1)
            cv2.circle(annotated, (bx_i, by_i), 3, (255, 255, 255), -1)

        out.write(annotated)
        frame_idx += 1

    cap.release()
    out.release()

    # Convert to web-compatible H.264
    convert_to_h264(raw_output_path, web_output_path)
    if os.path.exists(raw_output_path):
        os.remove(raw_output_path)

    elapsed_time = round(time.time() - start_time, 2)
    processed_fps = round(frame_idx / elapsed_time, 1) if elapsed_time > 0 else 0

    # Format output player list with professional athletic & tactical metrics
    players_list = []
    all_brightness = [float(np.mean(d["jersey_brightness"])) for d in player_stats.values() if d["jersey_brightness"]]
    median_team_split = float(np.median(all_brightness)) if all_brightness else 128.0

    # Calculate dynamic duration-scaled filtering thresholds:
    # In a 24-second match (600 frames), real players run 15-40m and are active for seconds.
    # Fragmented tracklets (2-4m) and stationary sideline guards (<2m) are filtered out.
    clip_duration_s = max(1.0, frame_idx / max(fps, 1.0))
    min_required_frames = max(15, min(75, int(fps * 1.5)))
    min_required_dist_m = max(2.5, min(8.0, clip_duration_s * 0.32))

    for tid, data in player_stats.items():
        # 1. Lifespan filter: Must be active for meaningful time (filters transient ghost tracks)
        if len(data["positions"]) < min_required_frames:
            continue

        player_median_h = float(np.median(data["heights"]))
        m_per_px = 1.78 / max(player_median_h, 20.0)

        # Total distance in meters
        total_dist_m = 0.0
        for i in range(1, len(data["positions"])):
            p1 = data["positions"][i - 1]
            p2 = data["positions"][i]
            total_dist_m += np.hypot(p2[0] - p1[0], p2[1] - p1[1]) * m_per_px

        # 2. Movement filter: Real football players move across the pitch.
        # Filters out stationary security guards, seated ball boys, and short fragmented tracklets (<8m)
        if total_dist_m < min_required_dist_m:
            continue

        # Smooth speeds with a 3-point rolling average
        raw_speeds = np.array(data["instant_speeds_kmh"], dtype=float)
        if len(raw_speeds) >= 3:
            smoothed_speeds = np.convolve(raw_speeds, np.ones(3) / 3, mode="same")
        else:
            smoothed_speeds = raw_speeds

        # Total distance in meters
        total_dist_m = 0.0
        for i in range(1, len(data["positions"])):
            p1 = data["positions"][i - 1]
            p2 = data["positions"][i]
            total_dist_m += np.hypot(p2[0] - p1[0], p2[1] - p1[1]) * m_per_px

        top_speed_kmh = float(np.max(smoothed_speeds)) if len(smoothed_speeds) > 0 else 0.0
        avg_speed_kmh = float(np.mean(smoothed_speeds)) if len(smoothed_speeds) > 0 else 0.0

        # Speed zones breakdown (FIFA standards)
        walk_frames = int(np.sum(smoothed_speeds < 7.2))
        jog_frames = int(np.sum((smoothed_speeds >= 7.2) & (smoothed_speeds < 14.4)))
        run_frames = int(np.sum((smoothed_speeds >= 14.4) & (smoothed_speeds < 21.0)))
        sprint_frames = int(np.sum(smoothed_speeds >= 21.0))
        total_f = max(len(smoothed_speeds), 1)

        # Detect discrete sprint events (>21 km/h)
        sprint_events = []
        is_sprinting = False
        for idx, (spd, ts) in enumerate(zip(smoothed_speeds, data["frame_timestamps"])):
            if spd >= 21.0 and not is_sprinting:
                sprint_events.append({"time_s": ts, "speed_kmh": round(float(spd), 1)})
                is_sprinting = True
            elif spd < 18.0:
                is_sprinting = False

        # Team classification
        player_avg_bright = float(np.mean(data["jersey_brightness"]))
        team_label = "Team White" if player_avg_bright >= median_team_split else "Team Dark"

        # Time-indexed coordinates for 60 FPS synchronized video playback: [time_sec, x_norm, y_norm]
        time_positions = [
            [round(ts, 2), round(pos[0] / width, 4), round(pos[1] / height, 4)]
            for ts, pos in zip(data["frame_timestamps"], data["positions"])
        ]

        # Downsampled normalized coordinates for full trajectory paths
        step = max(1, len(data["positions"]) // 40)
        norm_positions = [
            [round(pos[0] / width, 3), round(pos[1] / height, 3)] for pos in data["positions"][::step]
        ]

        players_list.append(
            {
                "id": tid,
                "team": team_label,
                "frames_active": len(data["positions"]),
                "distance_m": round(total_dist_m, 1),
                "top_speed_kmh": round(top_speed_kmh, 1),
                "avg_speed_kmh": round(avg_speed_kmh, 1),
                "sprint_count": len(sprint_events),
                "sprint_events": sprint_events,
                "speed_zones": {
                    "walk_pct": round((walk_frames / total_f) * 100, 1),
                    "jog_pct": round((jog_frames / total_f) * 100, 1),
                    "run_pct": round((run_frames / total_f) * 100, 1),
                    "sprint_pct": round((sprint_frames / total_f) * 100, 1),
                },
                "positions_norm": norm_positions,
                "time_positions": time_positions,
            }
        )

    # Official FIFA match constraint: at most 22 outfield players + 1 referee = 23 people on pitch
    # Sort primarily by real physical distance and sprints, and cap at 23 real match players
    players_list.sort(key=lambda x: (x["distance_m"], x["sprint_count"]), reverse=True)
    if len(players_list) > 23:
        players_list = players_list[:23]

    # Build smooth ball trajectory across match video
    if len(ball_detections) >= max(3, int(frame_idx * 0.08)):
        ball_trajectory = sorted(ball_detections, key=lambda x: x[0])
    elif len(action_centers) > 0:
        # Fallback to dynamic player epicenter/attack focus point
        ball_trajectory = action_centers
    else:
        ball_trajectory = []

    return {
        "status": "success",
        "job_id": job_id,
        "video_url": f"/outputs/{job_id}.mp4",
        "frames_processed": frame_idx,
        "processing_time_seconds": elapsed_time,
        "processing_fps": processed_fps,
        "tracker_used": tracker_type.upper(),
        "total_players_tracked": len(players_list),
        "ball_trajectory": ball_trajectory,
        "players": players_list,
    }


# Serve sample, uploaded, and exported video files
app.mount("/samples", StaticFiles(directory=str(SAMPLES_DIR)), name="samples")
app.mount("/uploads", StaticFiles(directory=str(UPLOAD_DIR)), name="uploads")
app.mount("/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")

# Serve frontend static files
app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
