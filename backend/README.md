# Backend AI Tracking Service

This directory contains the Python FastAPI backend service that integrates the `trackers` repository with deep learning object detection (RF-DETR) for football and cricket video analytics.

## Folder Contents

- **`app_server.py`**: The main FastAPI application serving tracking REST endpoints and streaming H.264 video.
- **`samples/`**: Sample test match clips (`sample_match.mp4`, `people_walking.mp4`) for 1-click testing.
- **`uploads/`**: Incoming user video uploads (automatically created).
- **`outputs/`**: Generated web-compatible H.264 annotated video files with player tracking bounding boxes and traces.
- **`static/`**: Fallback standalone web dashboard for direct browser access without running Tauri.

## How to Run

From the project root:
```bash
source .venv/bin/activate
python backend/app_server.py
```

API will be live at:
- Web Dashboard: `http://localhost:8000`
- Health Check: `http://localhost:8000/api/status`
- Analyze Video: `POST http://localhost:8000/api/analyze`
