"""Job lifecycle manager, bounded decode queue, atomic checkpointing, and SSE hub."""

from __future__ import annotations

import gc
import json
import os
import pickle
import queue
import shutil
import threading
import time
from pathlib import Path
from typing import Any

import av
import cv2
import torch

from .chunk_processor import MatchAnalyticsState
from .hardware import detect_hardware, get_detector


def _atomic_write_bytes(target_path: Path, data: bytes) -> None:
    """Write bytes atomically via temporary file + os.replace."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f"{target_path.name}.tmp")
    with open(tmp_path, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, target_path)


def _atomic_write_json(target_path: Path, payload: dict[str, Any]) -> None:
    """Serialize JSON atomically to disk."""
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    _atomic_write_bytes(target_path, raw)


def convert_to_h264(input_path: str, output_path: str) -> None:
    """Convert raw OpenCV video to browser-compatible H.264 MP4."""
    input_container = av.open(input_path)
    output_container = av.open(output_path, mode="w")

    in_stream = input_container.streams.video[0]
    out_stream = output_container.add_stream("h264", rate=in_stream.base_rate)
    out_stream.width = in_stream.width
    out_stream.height = in_stream.height
    out_stream.pix_fmt = "yuv420p"

    for packet in input_container.demux(in_stream):
        for frame in packet.decode():
            for out_packet in out_stream.encode(frame):
                output_container.mux(out_packet)

    for out_packet in out_stream.encode():
        output_container.mux(out_packet)

    input_container.close()
    output_container.close()


class _JobRuntime:
    """In-memory runtime synchronization for an active background job."""

    def __init__(self, job_id: str) -> None:
        self.job_id = job_id
        self.pause_event = threading.Event()
        self.cancel_event = threading.Event()
        self.lock = threading.Lock()
        self.subscribers: list[queue.Queue[dict[str, Any]]] = []
        self.thread: threading.Thread | None = None

    def subscribe(self) -> queue.Queue[dict[str, Any]]:
        q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=512)
        with self.lock:
            self.subscribers.append(q)
        return q

    def unsubscribe(self, q: queue.Queue[dict[str, Any]]) -> None:
        with self.lock:
            if q in self.subscribers:
                self.subscribers.remove(q)

    def publish(self, event_name: str, data: dict[str, Any]) -> None:
        msg = {"event": event_name, "data": data}
        with self.lock:
            for q in list(self.subscribers):
                try:
                    q.put_nowait(msg)
                except queue.Full:
                    try:
                        q.get_nowait()
                        q.put_nowait(msg)
                    except queue.Empty:
                        pass



class JobManager:
    """Manages hybrid continuous frame-by-frame & chunked tracking jobs."""

    def __init__(self, jobs_dir: Path, outputs_dir: Path, uploads_dir: Path | None = None) -> None:
        self.jobs_dir = jobs_dir
        self.outputs_dir = outputs_dir
        self.uploads_dir = uploads_dir or (jobs_dir.parent / "uploads")
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.outputs_dir.mkdir(parents=True, exist_ok=True)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self._runtimes: dict[str, _JobRuntime] = {}
        self._lock = threading.Lock()
        self._recover_interrupted_manifests()
        self.cleanup_storage(max_jobs=15, temp_ttl_hours=24.0)

    def _job_dir(self, job_id: str) -> Path:
        return self.jobs_dir / job_id

    def _manifest_path(self, job_id: str) -> Path:
        return self._job_dir(job_id) / "manifest.json"

    def _checkpoint_path(self, job_id: str) -> Path:
        return self._job_dir(job_id) / "checkpoint.pkl"

    def _chunks_dir(self, job_id: str) -> Path:
        return self._job_dir(job_id) / "chunks"

    def _recover_interrupted_manifests(self) -> None:
        """Mark any jobs left in 'running' state after an unclean shutdown as resumable."""
        for manifest_file in self.jobs_dir.glob("*/manifest.json"):
            try:
                manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
                if manifest.get("status") == "running":
                    manifest["status"] = "paused"
                    manifest["status_detail"] = "Interrupted by server restart — ready to resume from checkpoint"
                    _atomic_write_json(manifest_file, manifest)
            except Exception:
                continue

    def _get_or_create_runtime(self, job_id: str) -> _JobRuntime:
        with self._lock:
            rt = self._runtimes.get(job_id)
            if rt is None:
                rt = _JobRuntime(job_id)
                self._runtimes[job_id] = rt
            return rt

    def read_manifest(self, job_id: str) -> dict[str, Any] | None:
        p = self._manifest_path(job_id)
        if not p.exists():
            return None
        return json.loads(p.read_text(encoding="utf-8"))

    def list_jobs(self, limit: int = 12) -> list[dict[str, Any]]:
        """List recent jobs sorted by creation time descending."""
        manifests: list[dict[str, Any]] = []
        for mf in self.jobs_dir.glob("*/manifest.json"):
            try:
                manifests.append(json.loads(mf.read_text(encoding="utf-8")))
            except Exception:
                continue
        manifests.sort(key=lambda m: m.get("created_at", 0), reverse=True)
        return manifests[:limit]

    def load_completed_chunks(self, job_id: str) -> list[dict[str, Any]]:
        """Load saved chunk payloads in sequential order for replay/recovery."""
        cdir = self._chunks_dir(job_id)
        if not cdir.exists():
            return []
        chunks: list[dict[str, Any]] = []
        for cf in sorted(cdir.glob("chunk_*.json")):
            try:
                chunks.append(json.loads(cf.read_text(encoding="utf-8")))
            except Exception:
                continue
        return chunks

    def load_window_overlays(self, job_id: str, t0: float, t1: float) -> dict[str, Any]:
        """Load persisted overlays and ball coordinates within [t0, t1] for long-match scrubbing."""
        chunks = self.load_completed_chunks(job_id)
        overlays: list[Any] = []
        ball: list[list[float]] = []
        for ch in chunks:
            cs = float(ch.get("chunk_start_s", 0.0))
            ce = float(ch.get("chunk_end_s", 0.0))
            if ce < t0 or cs > t1:
                continue
            for item in ch.get("delta_overlays", []):
                if t0 <= float(item[0]) <= t1:
                    overlays.append(item)
            for pt in ch.get("delta_ball", []):
                if t0 <= float(pt[0]) <= t1:
                    ball.append(pt)
        return {"job_id": job_id, "t0": t0, "t1": t1, "overlays": overlays, "ball": ball}

    def create_job(
        self,
        *,
        source_video_path: str,
        source_video_url: str,
        source_filename: str,
        is_local_reference: bool = False,
        tracker_type: str = "botsort",
        chunk_seconds: int = 5,
        sampling_stride: int = 1,
        adaptive_detection: bool = True,
        start_frame: int = 0,
        max_frames: int = 0,
        target_player_id: int | None = None,
    ) -> dict[str, Any]:
        """Initialize a new hybrid streaming tracking job and start background worker."""
        cap = cv2.VideoCapture(source_video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {source_video_path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()

        job_id = f"job_{int(time.time() * 1000)}"
        resolved_video_url = (
            f"/api/jobs/{job_id}/source-video"
            if source_video_url == "__LOCAL_JOB_STREAM__"
            else source_video_url
        )
        state = MatchAnalyticsState(
            job_id=job_id,
            source_video_path=source_video_path,
            tracker_type=tracker_type,
            fps=fps,
            width=width,
            height=height,
            total_video_frames=total_video_frames,
            start_frame=start_frame,
            max_frames=max_frames,
            chunk_seconds=chunk_seconds,
            sampling_stride=sampling_stride,
            adaptive_detection=adaptive_detection,
            target_player_id=target_player_id,
        )

        hw = detect_hardware()
        manifest: dict[str, Any] = {
            "job_id": job_id,
            "created_at": time.time(),
            "status": "running",
            "status_detail": "Starting continuous hybrid AI pipeline...",
            "source_video_path": source_video_path,
            "source_video_url": resolved_video_url,
            "source_filename": source_filename,
            "is_local_reference": bool(is_local_reference),
            "tracker_type": state.tracker_type,
            "device": hw.device,
            "fps": round(fps, 3),
            "width": width,
            "height": height,
            "total_video_frames": total_video_frames,
            "duration_s": round(total_video_frames / max(fps, 1.0), 2),
            "start_frame": state.start_frame,
            "end_frame_limit": state.end_frame_limit,
            "max_frames": state.max_frames,
            "chunk_seconds": state.chunk_seconds,
            "sampling_stride": state.sampling_stride,
            "adaptive_detection": state.adaptive_detection,
            "target_player_id": target_player_id,
            "last_completed_chunk": -1,
            "next_frame_idx": state.next_frame_idx,
            "horizon_s": round(state.start_frame / max(fps, 1.0), 2),
            "progress_pct": 0.0,
            "processing_fps": 0.0,
            "export_video_url": None,
        }

        self._chunks_dir(job_id).mkdir(parents=True, exist_ok=True)
        _atomic_write_json(self._manifest_path(job_id), manifest)
        self._save_checkpoint(job_id, state)
        self._start_worker(job_id, state)
        return manifest

    def _save_checkpoint(self, job_id: str, state: MatchAnalyticsState) -> None:
        """Persist tracker + analytics state atomically."""
        data = pickle.dumps(state, protocol=pickle.HIGHEST_PROTOCOL)
        _atomic_write_bytes(self._checkpoint_path(job_id), data)

    def _load_checkpoint(self, job_id: str) -> MatchAnalyticsState | None:
        cp = self._checkpoint_path(job_id)
        if not cp.exists():
            return None
        with open(cp, "rb") as f:
            return pickle.load(f)

    def _start_worker(self, job_id: str, state: MatchAnalyticsState) -> None:
        rt = self._get_or_create_runtime(job_id)
        rt.pause_event.clear()
        rt.cancel_event.clear()
        t = threading.Thread(target=self._run_job_loop, args=(job_id, state, rt), daemon=True)
        rt.thread = t
        t.start()

    def pause_job(self, job_id: str) -> dict[str, Any] | None:
        manifest = self.read_manifest(job_id)
        if manifest is None:
            return None
        rt = self._get_or_create_runtime(job_id)
        rt.pause_event.set()
        if manifest.get("status") == "running":
            manifest["status_detail"] = "Pausing cleanly and saving checkpoint..."
            _atomic_write_json(self._manifest_path(job_id), manifest)
        return manifest

    def cancel_job(self, job_id: str) -> dict[str, Any] | None:
        manifest = self.read_manifest(job_id)
        if manifest is None:
            return None
        rt = self._get_or_create_runtime(job_id)
        rt.cancel_event.set()
        if manifest.get("status") in ("paused", "running"):
            manifest["status"] = "cancelled"
            manifest["status_detail"] = "Job cancelled by user."
            _atomic_write_json(self._manifest_path(job_id), manifest)
            rt.publish("job_cancelled", {"job_id": job_id, "manifest": manifest})
        return manifest

    def resume_job(self, job_id: str) -> dict[str, Any] | None:
        manifest = self.read_manifest(job_id)
        if manifest is None:
            return None
        if manifest.get("status") in ("running", "completed"):
            return manifest

        source_path = Path(str(manifest.get("source_video_path", "")))
        if not source_path.is_file():
            raise ValueError(
                f"Source video no longer exists on disk ({source_path}). Cannot resume this job."
            )

        state = self._load_checkpoint(job_id)
        if state is None:
            raise ValueError("Checkpoint missing for job; cannot resume.")

        manifest["status"] = "running"
        manifest["status_detail"] = f"Resuming from frame {state.next_frame_idx}..."
        _atomic_write_json(self._manifest_path(job_id), manifest)
        self._start_worker(job_id, state)
        return manifest

    def _dir_size_bytes(self, target_dir: Path) -> tuple[int, int]:
        """Return total byte size and regular file count inside target_dir."""
        total = 0
        count = 0
        if not target_dir.exists():
            return 0, 0
        for p in target_dir.rglob("*"):
            if p.is_file():
                try:
                    total += p.stat().st_size
                    count += 1
                except OSError:
                    continue
        return total, count

    def _referenced_upload_paths(self, exclude_job_id: str | None = None) -> set[Path]:
        """Collect resolved upload paths still referenced by remaining job manifests."""
        refs: set[Path] = set()
        try:
            uploads_root = self.uploads_dir.resolve()
        except OSError:
            uploads_root = self.uploads_dir

        for mf in self.jobs_dir.glob("*/manifest.json"):
            try:
                m = json.loads(mf.read_text(encoding="utf-8"))
                jid = m.get("job_id") or mf.parent.name
                if exclude_job_id and jid == exclude_job_id:
                    continue
                if m.get("is_local_reference"):
                    continue
                sp = Path(str(m.get("source_video_path", ""))).resolve()
                if uploads_root in sp.parents:
                    refs.add(sp)
            except Exception:
                continue
        return refs

    def _remove_job_artifacts(self, job_id: str, manifest: dict[str, Any] | None) -> int:
        """Delete job folder, exported MP4s, and orphaned upload copy; return freed bytes."""
        freed = 0
        jdir = self._job_dir(job_id)
        if jdir.exists():
            j_bytes, _ = self._dir_size_bytes(jdir)
            freed += j_bytes
            shutil.rmtree(jdir, ignore_errors=True)

        for exp in self.outputs_dir.glob(f"{job_id}_*"):
            if exp.is_file():
                try:
                    freed += exp.stat().st_size
                    exp.unlink()
                except OSError:
                    pass

        if manifest and not manifest.get("is_local_reference", False):
            try:
                uploads_root = self.uploads_dir.resolve()
                sp = Path(str(manifest.get("source_video_path", ""))).resolve()
                if uploads_root in sp.parents and sp.is_file() and sp not in self._referenced_upload_paths():
                    freed += sp.stat().st_size
                    sp.unlink()
            except OSError:
                pass
        return freed

    def delete_job(self, job_id: str) -> dict[str, Any] | None:
        """Stop any running worker and delete a job's chunks, checkpoint, and orphaned temp files."""
        manifest = self.read_manifest(job_id)
        if manifest is None:
            return None

        with self._lock:
            rt = self._runtimes.get(job_id)
        if rt is not None:
            rt.cancel_event.set()
            if rt.thread is not None and rt.thread.is_alive():
                rt.thread.join(timeout=2.0)

        freed = self._remove_job_artifacts(job_id, manifest)
        with self._lock:
            self._runtimes.pop(job_id, None)

        return {
            "status": "deleted",
            "job_id": job_id,
            "freed_bytes": freed,
            "storage": self.get_storage_stats(),
        }

    def get_storage_stats(self) -> dict[str, Any]:
        """Compute disk usage breakdown across temp uploads, exported videos, and job checkpoints."""
        uploads_bytes, uploads_count = self._dir_size_bytes(self.uploads_dir)
        outputs_bytes, outputs_count = self._dir_size_bytes(self.outputs_dir)
        jobs_bytes, _ = self._dir_size_bytes(self.jobs_dir)
        jobs_count = len(list(self.jobs_dir.glob("*/manifest.json")))
        total_bytes = uploads_bytes + outputs_bytes + jobs_bytes
        return {
            "uploads_bytes": uploads_bytes,
            "uploads_mb": round(uploads_bytes / (1024 * 1024), 2),
            "uploads_count": uploads_count,
            "outputs_bytes": outputs_bytes,
            "outputs_mb": round(outputs_bytes / (1024 * 1024), 2),
            "outputs_count": outputs_count,
            "jobs_bytes": jobs_bytes,
            "jobs_mb": round(jobs_bytes / (1024 * 1024), 2),
            "jobs_count": jobs_count,
            "total_bytes": total_bytes,
            "total_mb": round(total_bytes / (1024 * 1024), 2),
        }

    def cleanup_storage(
        self,
        *,
        max_jobs: int = 15,
        temp_ttl_hours: float = 24.0,
        clear_finished: bool = False,
    ) -> dict[str, Any]:
        """Reclaim stale temp uploads/exports and prune excess finished job directories."""
        freed_bytes = 0
        deleted_jobs = 0
        deleted_files = 0
        now = time.time()
        ttl_seconds = max(0.0, float(temp_ttl_hours) * 3600.0)

        manifests: list[dict[str, Any]] = []
        for mf in self.jobs_dir.glob("*/manifest.json"):
            try:
                m = json.loads(mf.read_text(encoding="utf-8"))
                m.setdefault("job_id", mf.parent.name)
                manifests.append(m)
            except Exception:
                continue

        manifests.sort(key=lambda m: float(m.get("created_at", 0.0)), reverse=True)
        finished_statuses = {"completed", "cancelled", "error"}
        kept_finished = 0

        for m in manifests:
            jid = str(m["job_id"])
            status = str(m.get("status", ""))
            if status in finished_statuses:
                if clear_finished or kept_finished >= max_jobs:
                    freed_bytes += self._remove_job_artifacts(jid, m)
                    deleted_jobs += 1
                else:
                    kept_finished += 1

        referenced = self._referenced_upload_paths()
        for f in list(self.uploads_dir.iterdir()):
            if not f.is_file():
                continue
            try:
                rf = f.resolve()
                age = now - f.stat().st_mtime
                if rf not in referenced and (clear_finished or age >= ttl_seconds):
                    freed_bytes += f.stat().st_size
                    f.unlink()
                    deleted_files += 1
            except OSError:
                continue

        for f in list(self.outputs_dir.iterdir()):
            if not f.is_file():
                continue
            try:
                age = now - f.stat().st_mtime
                if clear_finished or age >= ttl_seconds:
                    freed_bytes += f.stat().st_size
                    f.unlink()
                    deleted_files += 1
            except OSError:
                continue

        return {
            "deleted_jobs": deleted_jobs,
            "deleted_files": deleted_files,
            "freed_bytes": freed_bytes,
            "storage": self.get_storage_stats(),
        }

    def _run_job_loop(self, job_id: str, state: MatchAnalyticsState, rt: _JobRuntime) -> None:
        """Execute overlapping bounded decode + continuous hybrid frame-by-frame SSE streaming."""
        decode_stop = threading.Event()
        hw = detect_hardware()
        frame_queue: queue.Queue[tuple[int, Any] | None] = queue.Queue(maxsize=hw.max_queue_frames)
        decoder_thread: threading.Thread | None = None

        try:
            detector = get_detector()
            manifest = self.read_manifest(job_id) or {}
            rt.publish("job_started", {"job_id": job_id, "manifest": manifest})

            cap = cv2.VideoCapture(state.source_video_path)
            if not cap.isOpened():
                raise RuntimeError(f"Failed to open source video: {state.source_video_path}")

            # Calibrate reference frame once before frame processing begins
            if state.chunk_index == 0 and not state.team_centroids_seeded:
                if state.start_frame > 0:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, state.start_frame)
                ret_ref, ref_frame = cap.read()
                if ret_ref:
                    cal = state.calibrate_reference_frame(ref_frame, detector)
                    manifest["reference_calibration"] = cal
                    _atomic_write_json(self._manifest_path(job_id), manifest)
                    rt.publish("reference_calibrated", {"job_id": job_id, "calibration": cal})
                cap.set(cv2.CAP_PROP_POS_FRAMES, state.start_frame)
            elif state.next_frame_idx > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, state.next_frame_idx)

            start_pos = state.next_frame_idx
            end_limit = state.end_frame_limit

            def _decode_worker() -> None:
                f_idx = start_pos
                try:
                    while not decode_stop.is_set() and not rt.cancel_event.is_set() and not rt.pause_event.is_set():
                        if end_limit > 0 and f_idx >= end_limit:
                            break
                        ret, frm = cap.read()
                        if not ret:
                            break
                        while not decode_stop.is_set() and not rt.cancel_event.is_set() and not rt.pause_event.is_set():
                            try:
                                frame_queue.put((f_idx, frm), timeout=0.1)
                                break
                            except queue.Full:
                                continue
                        f_idx += 1
                finally:
                    try:
                        frame_queue.put(None, timeout=0.5)
                    except queue.Full:
                        pass

            decoder_thread = threading.Thread(target=_decode_worker, daemon=True)
            decoder_thread.start()

            frame_idx = state.next_frame_idx
            chunk_start = frame_idx
            target_chunk_end = chunk_start + state.chunk_frame_span
            if state.end_frame_limit > 0:
                target_chunk_end = min(target_chunk_end, state.end_frame_limit)

            chunk_t0 = time.time()
            last_batch_emit = time.time()
            last_metrics_emit = time.time()
            frames_since_batch = 0
            frames_in_current_chunk = 0
            eof_reached = False

            while not rt.cancel_event.is_set() and not rt.pause_event.is_set():
                try:
                    item = frame_queue.get(timeout=0.5)
                except queue.Empty:
                    if decoder_thread is not None and not decoder_thread.is_alive():
                        eof_reached = True
                        break
                    continue

                if item is None:
                    eof_reached = True
                    break

                decoded_idx, frame = item
                frame_idx = decoded_idx
                state.process_step(frame, frame_idx, detector)
                del frame

                state.frames_decoded_total += 1
                frames_in_current_chunk += 1
                frames_since_batch += 1
                next_idx = frame_idx + 1
                state.next_frame_idx = next_idx

                now = time.time()
                # Stream micro-batched frame overlays continuously (~every 3 frames or 0.18s)
                if frames_since_batch >= 3 or (now - last_batch_emit) >= 0.18:
                    batch = state.pop_live_frame_batch(next_idx, now - chunk_t0)
                    if batch is not None:
                        rt.publish("frame_batch", batch)
                    frames_since_batch = 0
                    last_batch_emit = now

                # Throttled leaderboard/KPI metrics update (~1 Hz)
                if (now - last_metrics_emit) >= 1.0:
                    metrics = state.build_metrics_snapshot(next_idx, now - chunk_t0)
                    rt.publish("metrics_update", metrics)
                    last_metrics_emit = now

                # Internal chunk boundary commit (checkpointing + chunk JSON persistence)
                if next_idx >= target_chunk_end:
                    # Flush any remaining buffered frames before committing chunk
                    tail_batch = state.pop_live_frame_batch(next_idx, now - chunk_t0)
                    if tail_batch is not None:
                        rt.publish("frame_batch", tail_batch)
                        frames_since_batch = 0
                        last_batch_emit = now

                    chunk_elapsed = time.time() - chunk_t0
                    payload = state.finalize_chunk_payload(chunk_start, next_idx, chunk_elapsed)
                    chunk_file = self._chunks_dir(job_id) / f"chunk_{payload['chunk_index']:04d}.json"
                    _atomic_write_json(chunk_file, payload)
                    self._save_checkpoint(job_id, state)

                    manifest = self.read_manifest(job_id) or manifest
                    manifest["last_completed_chunk"] = payload["chunk_index"]
                    manifest["next_frame_idx"] = next_idx
                    manifest["horizon_s"] = payload["horizon_s"]
                    manifest["progress_pct"] = payload["progress_pct"]
                    manifest["processing_fps"] = payload["processing_fps"]
                    manifest["status_detail"] = (
                        f"Live Streaming · Saved Checkpoint #{payload['chunk_index'] + 1} "
                        f"({payload['chunk_end_s']}s)"
                    )
                    _atomic_write_json(self._manifest_path(job_id), manifest)
                    rt.publish("chunk_completed", payload)

                    if payload["chunk_index"] % 8 == 0:
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()

                    chunk_start = next_idx
                    target_chunk_end = chunk_start + state.chunk_frame_span
                    if state.end_frame_limit > 0:
                        target_chunk_end = min(target_chunk_end, state.end_frame_limit)
                    chunk_t0 = time.time()
                    frames_in_current_chunk = 0

            decode_stop.set()
            if decoder_thread is not None:
                decoder_thread.join(timeout=2.0)
            cap.release()

            # Finalize any partial trailing chunk on clean completion OR pause
            if rt.cancel_event.is_set():
                manifest = self.read_manifest(job_id) or manifest
                manifest["status"] = "cancelled"
                manifest["status_detail"] = "Cancelled by user."
                _atomic_write_json(self._manifest_path(job_id), manifest)
                rt.publish("job_cancelled", {"job_id": job_id, "manifest": manifest})
                return

            if frames_in_current_chunk > 0 or state._live_overlays:
                now = time.time()
                tail_batch = state.pop_live_frame_batch(state.next_frame_idx, now - chunk_t0)
                if tail_batch is not None:
                    rt.publish("frame_batch", tail_batch)

                chunk_elapsed = max(0.01, time.time() - chunk_t0)
                if frames_in_current_chunk > 0:
                    payload = state.finalize_chunk_payload(chunk_start, state.next_frame_idx, chunk_elapsed)
                    chunk_file = self._chunks_dir(job_id) / f"chunk_{payload['chunk_index']:04d}.json"
                    _atomic_write_json(chunk_file, payload)
                    self._save_checkpoint(job_id, state)

                    manifest = self.read_manifest(job_id) or manifest
                    manifest["last_completed_chunk"] = payload["chunk_index"]
                    manifest["next_frame_idx"] = state.next_frame_idx
                    manifest["horizon_s"] = payload["horizon_s"]
                    manifest["progress_pct"] = payload["progress_pct"]
                    manifest["processing_fps"] = payload["processing_fps"]
                    _atomic_write_json(self._manifest_path(job_id), manifest)
                    rt.publish("chunk_completed", payload)

            if rt.pause_event.is_set():
                self._save_checkpoint(job_id, state)
                manifest = self.read_manifest(job_id) or manifest
                manifest["status"] = "paused"
                manifest["next_frame_idx"] = state.next_frame_idx
                manifest["status_detail"] = f"Paused safely at frame {state.next_frame_idx}"
                _atomic_write_json(self._manifest_path(job_id), manifest)
                rt.publish("job_paused", {"job_id": job_id, "manifest": manifest})
                return

            if eof_reached or (state.end_frame_limit > 0 and state.next_frame_idx >= state.end_frame_limit):
                final_manifest = self.read_manifest(job_id) or manifest
                final_manifest["status"] = "completed"
                final_manifest["progress_pct"] = 100.0
                final_manifest["status_detail"] = "Full continuous analysis completed!"
                _atomic_write_json(self._manifest_path(job_id), final_manifest)
                rt.publish("job_completed", {"job_id": job_id, "manifest": final_manifest})

        except Exception as exc:
            decode_stop.set()
            manifest = self.read_manifest(job_id) or {"job_id": job_id}
            manifest["status"] = "error"
            manifest["status_detail"] = str(exc)
            _atomic_write_json(self._manifest_path(job_id), manifest)
            rt.publish("job_error", {"job_id": job_id, "error": str(exc), "manifest": manifest})

    def subscribe_stream(self, job_id: str) -> tuple[_JobRuntime, queue.Queue[dict[str, Any]]]:
        """Subscribe to live job events."""
        rt = self._get_or_create_runtime(job_id)
        q = rt.subscribe()
        return rt, q

    def merge_players(self, job_id: str, source_id: int, target_id: int) -> dict[str, Any] | None:
        """Merge a split player ID into target_id across saved chunks and checkpoint."""
        manifest = self.read_manifest(job_id)
        if manifest is None:
            return None
        if source_id == target_id:
            raise ValueError("Source and target player IDs must be different.")

        cdir = self._chunks_dir(job_id)
        if not cdir.exists():
            raise ValueError("No saved chunks found for this job.")

        src_key = str(source_id)
        dst_key = str(target_id)
        updated_chunks: list[dict[str, Any]] = []

        for cf in sorted(cdir.glob("chunk_*.json")):
            ch = json.loads(cf.read_text(encoding="utf-8"))
            for ov in ch.get("delta_overlays", []):
                for box in ov[1]:
                    if int(box[0]) == source_id:
                        box[0] = target_id

            dpos = ch.get("delta_time_positions", {})
            if src_key in dpos:
                src_pts = dpos.pop(src_key)
                merged_pts = dpos.get(dst_key, []) + src_pts
                merged_pts.sort(key=lambda p: float(p[0]))
                dpos[dst_key] = merged_pts
                ch["delta_time_positions"] = dpos

            if isinstance(ch.get("players"), list):
                players_list: list[dict[str, Any]] = ch["players"]
                src_entry = next((p for p in players_list if int(p.get("id", -1)) == source_id), None)
                dst_entry = next((p for p in players_list if int(p.get("id", -1)) == target_id), None)
                if src_entry is not None and dst_entry is not None:
                    f_src = max(1, int(src_entry.get("frames_active", 1)))
                    f_dst = max(1, int(dst_entry.get("frames_active", 1)))
                    f_tot = f_src + f_dst
                    dst_entry["frames_active"] = f_tot
                    dst_entry["distance_m"] = round(
                        float(dst_entry.get("distance_m", 0.0)) + float(src_entry.get("distance_m", 0.0)), 1
                    )
                    dst_entry["top_speed_kmh"] = round(
                        max(float(dst_entry.get("top_speed_kmh", 0.0)), float(src_entry.get("top_speed_kmh", 0.0))), 1
                    )
                    dst_entry["avg_speed_kmh"] = round(
                        (
                            float(dst_entry.get("avg_speed_kmh", 0.0)) * f_dst
                            + float(src_entry.get("avg_speed_kmh", 0.0)) * f_src
                        )
                        / f_tot,
                        1,
                    )
                    ev_merged = sorted(
                        list(dst_entry.get("sprint_events", [])) + list(src_entry.get("sprint_events", [])),
                        key=lambda e: float(e.get("time_s", 0.0)),
                    )
                    dst_entry["sprint_events"] = ev_merged[-25:]
                    dst_entry["sprint_count"] = len(ev_merged)
                    z_src = src_entry.get("speed_zones", {})
                    z_dst = dst_entry.get("speed_zones", {})
                    dst_entry["speed_zones"] = {
                        k: round((float(z_dst.get(k, 0.0)) * f_dst + float(z_src.get(k, 0.0)) * f_src) / f_tot, 1)
                        for k in ("walk_pct", "jog_pct", "run_pct", "sprint_pct")
                    }
                    players_list = [p for p in players_list if int(p.get("id", -1)) != source_id]
                elif src_entry is not None:
                    src_entry["id"] = target_id
                players_list.sort(key=lambda x: (x.get("distance_m", 0.0), x.get("sprint_count", 0)), reverse=True)
                ch["players"] = players_list
                ch["total_players_tracked"] = len(players_list)

            _atomic_write_json(cf, ch)
            updated_chunks.append(ch)

        state = self._load_checkpoint(job_id)
        if state is not None and state.merge_player_ids(source_id, target_id):
            self._save_checkpoint(job_id, state)

        return {
            "status": "ok",
            "job_id": job_id,
            "source_id": source_id,
            "target_id": target_id,
            "chunks": updated_chunks,
        }

    def export_annotated_video(self, job_id: str) -> str:
        """Render downloadable H.264 annotated MP4 from stored chunk overlays."""
        manifest = self.read_manifest(job_id)
        if manifest is None:
            raise ValueError(f"Unknown job_id: {job_id}")

        chunks = self.load_completed_chunks(job_id)
        if not chunks:
            raise ValueError("No completed chunks available to export yet.")

        overlay_by_time: list[tuple[float, list[Any], list[float] | None]] = []
        for ch in chunks:
            for item in ch.get("delta_overlays", []):
                overlay_by_time.append((float(item[0]), item[1], item[2]))
        overlay_by_time.sort(key=lambda x: x[0])

        cap = cv2.VideoCapture(manifest["source_video_path"])
        fps = float(manifest["fps"])
        width = int(manifest["width"])
        height = int(manifest["height"])
        start_f = int(manifest.get("start_frame", 0))
        end_f = int(manifest.get("next_frame_idx", start_f))

        raw_path = str(self.outputs_dir / f"{job_id}_export_raw.mp4")
        final_filename = f"{job_id}_annotated.mp4"
        final_path = str(self.outputs_dir / final_filename)

        out = cv2.VideoWriter(raw_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        if start_f > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)

        ov_idx = 0
        n_ov = len(overlay_by_time)
        f_idx = start_f
        while cap.isOpened() and f_idx < end_f:
            ret, frame = cap.read()
            if not ret:
                break
            cur_t = f_idx / fps
            while ov_idx + 1 < n_ov and abs(overlay_by_time[ov_idx + 1][0] - cur_t) <= abs(
                overlay_by_time[ov_idx][0] - cur_t
            ):
                ov_idx += 1

            if n_ov > 0:
                _, boxes, ball_norm = overlay_by_time[ov_idx]
                for b in boxes:
                    tid, is_white, x1, y1, x2, y2 = b[:6]
                    px1, py1 = int(x1 * width), int(y1 * height)
                    px2, py2 = int(x2 * width), int(y2 * height)
                    color = (255, 255, 255) if is_white else (255, 210, 0)
                    cv2.rectangle(frame, (px1, py1), (px2, py2), color, 2)
                    cv2.putText(
                        frame,
                        f"#{tid}",
                        (px1, max(16, py1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        color,
                        2,
                    )
                if ball_norm is not None:
                    bx, by = int(ball_norm[0] * width), int(ball_norm[1] * height)
                    cv2.circle(frame, (bx, by), 7, (0, 215, 255), -1)
                    cv2.circle(frame, (bx, by), 3, (255, 255, 255), -1)

            out.write(frame)
            f_idx += 1

        cap.release()
        out.release()
        convert_to_h264(raw_path, final_path)
        if os.path.exists(raw_path):
            os.remove(raw_path)

        export_url = f"/outputs/{final_filename}"
        manifest["export_video_url"] = export_url
        _atomic_write_json(self._manifest_path(job_id), manifest)
        return export_url
