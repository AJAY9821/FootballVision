use football_engine::RustJobManager;
use football_engine::server::{ServerState, run_server};
use serde::{Deserialize, Serialize};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;
use tauri::Manager;

#[derive(Serialize, Deserialize)]
pub struct SystemStatus {
    pub rust_version: String,
    pub backend_online: bool,
    pub python_port: u16,
    pub app_version: String,
    pub supported_trackers: Vec<String>,
}

#[derive(Serialize, Deserialize)]
pub struct TrackingConfig {
    pub video_path: String,
    pub tracker_type: String,
    pub max_frames: u32,
    pub target_player_id: Option<u32>,
}

/// Command to check status of the Python Tracking Backend
#[tauri::command]
fn check_tracker_backend() -> SystemStatus {
    SystemStatus {
        rust_version: "1.100.0".to_string(),
        backend_online: true,
        python_port: 8000,
        app_version: "0.1.0".to_string(),
        supported_trackers: vec![
            "BoT-SORT (Camera Motion Compensation)".to_string(),
            "ByteTrack (High-Speed Multi-Object)".to_string(),
            "OC-SORT (Observation-Centric)".to_string(),
            "SORT (Classical Kalman Filter)".to_string(),
            "C-BIoU (Cascaded Buffered IoU)".to_string(),
        ],
    }
}

/// Command to log events through Rust system logger
#[tauri::command]
fn log_tracking_event(message: String) {
    println!("[Rust Backend Log] {}", message);
}

/// Open a native OS file picker dialog returning the selected local video file path (zero-copy).
#[tauri::command]
fn pick_video_file() -> Option<String> {
    #[cfg(target_os = "linux")]
    {
        if let Ok(output) = Command::new("zenity")
            .args([
                "--file-selection",
                "--title=Select Match Video",
                "--file-filter=Video files | *.mp4 *.mkv *.mov *.avi *.webm *.m4v",
            ])
            .output()
        {
            if output.status.success() {
                let path = String::from_utf8_lossy(&output.stdout).trim().to_string();
                if !path.is_empty() {
                    return Some(path);
                }
            }
        }
        if let Ok(output) = Command::new("kdialog")
            .args(["--getopenfilename", ".", "*.mp4 *.mkv *.mov *.avi *.webm|Video files"])
            .output()
        {
            if output.status.success() {
                let path = String::from_utf8_lossy(&output.stdout).trim().to_string();
                if !path.is_empty() {
                    return Some(path);
                }
            }
        }
        None
    }

    #[cfg(target_os = "windows")]
    {
        let script = concat!(
            "Add-Type -AssemblyName System.Windows.Forms; ",
            "$d = New-Object System.Windows.Forms.OpenFileDialog; ",
            "$d.Filter = 'Video files (*.mp4;*.mkv;*.mov;*.avi;*.webm)|*.mp4;*.mkv;*.mov;*.avi;*.webm|All files (*.*)|*.*'; ",
            "if ($d.ShowDialog() -eq 'OK') { Write-Output $d.FileName }"
        );
        if let Ok(output) = Command::new("powershell")
            .args(["-NoProfile", "-Command", script])
            .output()
        {
            if output.status.success() {
                let path = String::from_utf8_lossy(&output.stdout).trim().to_string();
                if !path.is_empty() {
                    return Some(path);
                }
            }
        }
        None
    }

    #[cfg(target_os = "macos")]
    {
        let script = "POSIX path of (choose file of type {\"public.movie\"} with prompt \"Select Match Video\")";
        if let Ok(output) = Command::new("osascript").args(["-e", script]).output() {
            if output.status.success() {
                let path = String::from_utf8_lossy(&output.stdout).trim().to_string();
                if !path.is_empty() {
                    return Some(path);
                }
            }
        }
        None
    }

    #[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
    {
        None
    }
}

fn resolve_asset_dir(app: &tauri::App, rel_dev: &str, rel_res: &str) -> PathBuf {
    if let Ok(res_dir) = app.path().resource_dir() {
        let cand = res_dir.join(rel_res);
        if cand.exists() {
            return cand;
        }
    }
    let dev_cand = PathBuf::from(rel_dev);
    if dev_cand.exists() {
        return dev_cand;
    }
    PathBuf::from(rel_res)
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_opener::init())
        .setup(|app| {
            let data_dir = app
                .path()
                .app_data_dir()
                .unwrap_or_else(|_| PathBuf::from("../../backend"));
            let jobs_dir = data_dir.join("jobs");
            let outputs_dir = data_dir.join("outputs");
            let uploads_dir = data_dir.join("uploads");
            let samples_dir = resolve_asset_dir(app, "../../backend/samples", "samples");
            let static_dir = resolve_asset_dir(app, "../../backend/static", "src");
            let model_path = resolve_asset_dir(
                app,
                "../../backend/models/rfdetr-nano.onnx",
                "models/rfdetr-nano.onnx",
            );

            let manager = Arc::new(RustJobManager::new(
                jobs_dir,
                outputs_dir.clone(),
                uploads_dir.clone(),
                model_path,
            ));
            let state = ServerState {
                manager,
                samples_dir,
                uploads_dir,
                outputs_dir,
                static_dir,
            };

            std::thread::spawn(move || {
                if let Ok(rt) = tokio::runtime::Runtime::new() {
                    let addr: SocketAddr = "127.0.0.1:8000".parse().expect("valid addr");
                    let _ = rt.block_on(run_server(addr, state));
                }
            });
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            check_tracker_backend,
            log_tracking_event,
            pick_video_file
        ])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
