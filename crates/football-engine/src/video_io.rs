//! FFmpeg & FFprobe video metadata, thumbnail preview, frame streaming, and H.264 export.

use std::io::Read;
use std::path::Path;
use std::process::{Child, Command, Stdio};

use base64::Engine;
use image::{ImageFormat, RgbImage, imageops::FilterType};
use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct VideoMetadata {
    pub fps: f64,
    pub width: usize,
    pub height: usize,
    pub total_frames: usize,
    pub duration_s: f64,
}

pub fn probe_video_metadata(video_path: &Path) -> Result<VideoMetadata, String> {
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate,nb_frames,duration",
            "-of",
            "json",
            video_path.to_str().ok_or("Invalid UTF-8 video path")?,
        ])
        .output()
        .map_err(|e| format!("Failed to launch ffprobe: {e}"))?;

    if !out.status.success() {
        return Err(format!("ffprobe failed on {}", video_path.display()));
    }

    let v: serde_json::Value =
        serde_json::from_slice(&out.stdout).map_err(|e| format!("Invalid ffprobe JSON: {e}"))?;
    let stream = v["streams"]
        .as_array()
        .and_then(|a| a.first())
        .ok_or("No video stream found")?;

    let width = stream["width"].as_u64().unwrap_or(0) as usize;
    let height = stream["height"].as_u64().unwrap_or(0) as usize;
    if width == 0 || height == 0 {
        return Err("Invalid video dimensions".into());
    }

    let fps = parse_fps(stream["r_frame_rate"].as_str().unwrap_or("25/1"));
    let duration_s = stream["duration"]
        .as_str()
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(0.0);
    let total_frames = stream["nb_frames"]
        .as_str()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or_else(|| (duration_s * fps).round() as usize);

    Ok(VideoMetadata {
        fps,
        width,
        height,
        total_frames,
        duration_s: if duration_s > 0.0 {
            duration_s
        } else {
            total_frames as f64 / fps.max(1.0)
        },
    })
}

fn parse_fps(rate: &str) -> f64 {
    if let Some((num, den)) = rate.split_once('/') {
        let n = num.trim().parse::<f64>().unwrap_or(25.0);
        let d = den.trim().parse::<f64>().unwrap_or(1.0);
        if d > 0.0 && n > 0.0 { n / d } else { 25.0 }
    } else {
        rate.trim().parse::<f64>().unwrap_or(25.0).max(1.0)
    }
}

pub fn extract_preview_frame_b64(
    video_path: &Path,
    frame_idx: usize,
) -> Result<(VideoMetadata, usize, f64, String), String> {
    let meta = probe_video_metadata(video_path)?;
    let target_idx = if meta.total_frames > 0 {
        frame_idx.min(meta.total_frames - 1)
    } else {
        frame_idx
    };
    let timestamp_s = target_idx as f64 / meta.fps.max(1.0);

    let out = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-ss",
            &format!("{timestamp_s:.3}"),
            "-i",
            video_path.to_str().ok_or("Invalid path")?,
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ])
        .output()
        .map_err(|e| format!("Failed to run ffmpeg preview: {e}"))?;

    let expected = meta.width * meta.height * 3;
    if out.stdout.len() < expected {
        return Err("Unable to decode preview frame at requested index".into());
    }

    let img = RgbImage::from_raw(meta.width as u32, meta.height as u32, out.stdout[..expected].to_vec())
        .ok_or("Invalid RGB buffer")?;
    let preview_w = 480u32;
    let preview_h = ((meta.height as f32 * (preview_w as f32 / meta.width.max(1) as f32)) as u32).max(1);
    let thumb = image::imageops::resize(&img, preview_w, preview_h, FilterType::Triangle);

    let mut jpg_bytes = std::io::Cursor::new(Vec::new());
    thumb
        .write_to(&mut jpg_bytes, ImageFormat::Jpeg)
        .map_err(|e| format!("JPEG encode failed: {e}"))?;
    let b64 = base64::engine::general_purpose::STANDARD.encode(jpg_bytes.into_inner());
    Ok((meta, target_idx, (timestamp_s * 100.0).round() / 100.0, format!("data:image/jpeg;base64,{b64}")))
}

pub struct FramePipeReader {
    child: Child,
    frame_bytes: usize,
}

impl FramePipeReader {
    pub fn spawn(video_path: &Path, start_frame: usize, fps: f64, width: usize, height: usize) -> Result<Self, String> {
        let mut cmd = Command::new("ffmpeg");
        cmd.arg("-v").arg("error");
        if start_frame > 0 {
            let ss = start_frame as f64 / fps.max(1.0);
            cmd.args(["-ss", &format!("{ss:.4}")]);
        }
        cmd.args([
            "-i",
            video_path.to_str().ok_or("Invalid path")?,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::null());

        let child = cmd.spawn().map_err(|e| format!("Failed to spawn ffmpeg decoder: {e}"))?;
        Ok(Self {
            child,
            frame_bytes: width * height * 3,
        })
    }

    pub fn read_frame(&mut self, buf: &mut Vec<u8>) -> bool {
        buf.resize(self.frame_bytes, 0);
        if let Some(stdout) = self.child.stdout.as_mut() {
            stdout.read_exact(buf).is_ok()
        } else {
            false
        }
    }
}

impl Drop for FramePipeReader {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
