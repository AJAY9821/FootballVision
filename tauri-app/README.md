# Sports Tracker Studio - Tauri App (Rust + Web)

This directory contains the desktop/mobile application built with **Tauri v2**.

## Architecture

- **`src-tauri/`**: The Rust backend core
  - `src/lib.rs`: Rust commands (`check_tracker_backend`, `log_tracking_event`) invoked by the frontend via Tauri IPC.
  - `Cargo.toml`: Rust crate dependencies (`tauri`, `serde`, `serde_json`).
  - `tauri.conf.json`: Tauri window settings, product title, and permissions.
- **`src/`**: The frontend user interface
  - `index.html`: Responsive dark-mode dashboard with video upload, HTML5 player, speed metrics, and player leaderboard.
  - Connects to the Python tracking backend (`http://localhost:8000/api/analyze`) and Rust IPC.

## How to Run

On any computer with Node.js and Rust installed:

```bash
cd tauri-app
npm install
npm run tauri dev
```
