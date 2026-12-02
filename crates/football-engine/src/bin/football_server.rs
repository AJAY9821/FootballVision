//! Standalone Rust backend binary replacing `backend/app_server.py`.

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use football_engine::RustJobManager;
use football_engine::server::{ServerState, run_server};

#[tokio::main]
async fn main() {
    let base_dir = PathBuf::from(
        std::env::var("FOOTBALL_BASE_DIR").unwrap_or_else(|_| "backend".to_string()),
    );
    let jobs_dir = base_dir.join("jobs");
    let outputs_dir = base_dir.join("outputs");
    let uploads_dir = base_dir.join("uploads");
    let samples_dir = base_dir.join("samples");
    let static_dir = base_dir.join("static");
    let model_path = base_dir.join("models/rfdetr-nano.onnx");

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

    let addr: SocketAddr = "0.0.0.0:8000".parse().expect("valid addr");
    println!("Rust Sports Tracker Studio API listening on http://{addr}");
    if let Err(e) = run_server(addr, state).await {
        eprintln!("Server error: {e}");
        std::process::exit(1);
    }
}
