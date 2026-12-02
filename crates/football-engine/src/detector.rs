//! RF-DETR Nano ONNX Runtime inference (`ort`) matching Python pre/post-processing.

use std::path::Path;
use std::sync::OnceLock;

use fast_image_resize as fir;
use ndarray::Array4;
use ort::environment::Environment;
use ort::session::{Session, builder::GraphOptimizationLevel};
use ort::value::TensorRef;

static ORT_ENV: OnceLock<Environment> = OnceLock::new();

const INPUT_SIZE: u32 = 384;
const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];

#[derive(Debug, Clone)]
pub struct Detection {
    pub xyxy: [f32; 4],
    pub confidence: f32,
    pub class_id: i64,
}

pub struct RfDetrDetector {
    session: Session,
}

impl RfDetrDetector {
    /// Load `rfdetr-nano.onnx` with hardware-tuned CPU threads (and GPU EPs when enabled).
    pub fn load(onnx_path: &Path, intra_threads: usize) -> Result<Self, Box<dyn std::error::Error>> {
        if ORT_ENV.get().is_none() {
            let built = ort::init().with_name("football-engine").build()?;
            let _ = ORT_ENV.set(built);
        }
        let env = ORT_ENV.get().expect("ORT environment initialized");
        let session = Session::builder(env)?
            .with_optimization_level(GraphOptimizationLevel::Level3)?
            .with_intra_threads(intra_threads.max(1))?
            .commit_from_file(onnx_path)?;
        Ok(Self { session })
    }

    /// Preprocess an RGB24 frame (`width x height`) into `[1, 3, 384, 384]` ImageNet-normalized tensor
    /// and run RF-DETR inference returning pixel-space `xyxy` detections above `min_conf`.
    pub fn detect_rgb24(
        &mut self,
        rgb_bytes: &[u8],
        width: u32,
        height: u32,
        min_conf: f32,
    ) -> Result<Vec<Detection>, Box<dyn std::error::Error>> {
        self.run_crop_inference(rgb_bytes, width, height, 0.0, 0.0, width as f32, height as f32, min_conf)
    }

    /// Run zoomed `384x384` RF-DETR inference on a cropped ROI (`[x1, y1, x2, y2]` in full-frame pixels),
    /// mapping returned detections back into full-frame pixel coordinates.
    pub fn detect_rgb24_roi(
        &mut self,
        rgb_bytes: &[u8],
        width: u32,
        height: u32,
        roi_xyxy: [f32; 4],
        min_conf: f32,
    ) -> Result<Vec<Detection>, Box<dyn std::error::Error>> {
        let x1 = (roi_xyxy[0].floor().max(0.0) as u32).min(width.saturating_sub(2));
        let y1 = (roi_xyxy[1].floor().max(0.0) as u32).min(height.saturating_sub(2));
        let x2 = (roi_xyxy[2].ceil().min(width as f32) as u32).max(x1 + 2);
        let y2 = (roi_xyxy[3].ceil().min(height as f32) as u32).max(y1 + 2);
        let cw = x2 - x1;
        let ch = y2 - y1;

        let mut crop_buf = Vec::with_capacity((cw * ch * 3) as usize);
        let row_stride = (width * 3) as usize;
        let x_off = (x1 * 3) as usize;
        let copy_len = (cw * 3) as usize;
        for row in y1..y2 {
            let start = (row as usize) * row_stride + x_off;
            crop_buf.extend_from_slice(&rgb_bytes[start..start + copy_len]);
        }
        self.run_crop_inference(&crop_buf, cw, ch, x1 as f32, y1 as f32, cw as f32, ch as f32, min_conf)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_crop_inference(
        &mut self,
        crop_rgb: &[u8],
        crop_w: u32,
        crop_h: u32,
        offset_x: f32,
        offset_y: f32,
        scale_w: f32,
        scale_h: f32,
        min_conf: f32,
    ) -> Result<Vec<Detection>, Box<dyn std::error::Error>> {
        let src_img = fir::images::Image::from_vec_u8(
            crop_w,
            crop_h,
            crop_rgb.to_vec(),
            fir::PixelType::U8x3,
        )?;
        let mut dst_img = fir::images::Image::new(INPUT_SIZE, INPUT_SIZE, fir::PixelType::U8x3);
        let mut resizer = fir::Resizer::new();
        resizer.resize(&src_img, &mut dst_img, None)?;

        let resized = dst_img.buffer();
        let hw = (INPUT_SIZE * INPUT_SIZE) as usize;
        let mut tensor = Array4::<f32>::zeros((1, 3, INPUT_SIZE as usize, INPUT_SIZE as usize));
        let slice = tensor.as_slice_mut().expect("contiguous NCHW array");

        for i in 0..hw {
            let base = i * 3;
            slice[i] = (resized[base] as f32 / 255.0 - MEAN[0]) / STD[0];
            slice[hw + i] = (resized[base + 1] as f32 / 255.0 - MEAN[1]) / STD[1];
            slice[2 * hw + i] = (resized[base + 2] as f32 / 255.0 - MEAN[2]) / STD[2];
        }

        let input_ref = TensorRef::from_array_view(tensor.view())?;
        let outputs = self.session.run(ort::inputs!["images" => input_ref])?;

        let boxes_view = outputs["pred_boxes"].try_extract_array::<f32>()?;
        let logits_view = outputs["pred_logits"].try_extract_array::<f32>()?;

        let boxes_s = boxes_view.as_slice().ok_or("non-contiguous pred_boxes")?;
        let logits_s = logits_view.as_slice().ok_or("non-contiguous pred_logits")?;

        let num_queries = boxes_view.shape()[1];
        let num_classes = logits_view.shape()[2];

        let mut dets = Vec::new();
        for q in 0..num_queries {
            let l_off = q * num_classes;
            let mut best_cls = 0usize;
            let mut best_prob = 0.0_f32;
            for c in 0..num_classes {
                let logit = logits_s[l_off + c];
                let prob = 1.0 / (1.0 + (-logit).exp());
                if prob > best_prob {
                    best_prob = prob;
                    best_cls = c;
                }
            }
            if best_prob < min_conf {
                continue;
            }
            let b_off = q * 4;
            let cx = offset_x + boxes_s[b_off] * scale_w;
            let cy = offset_y + boxes_s[b_off + 1] * scale_h;
            let bw = boxes_s[b_off + 2] * scale_w;
            let bh = boxes_s[b_off + 3] * scale_h;
            let x1 = (cx - 0.5 * bw).max(0.0);
            let y1 = (cy - 0.5 * bh).max(0.0);
            let x2 = cx + 0.5 * bw;
            let y2 = cy + 0.5 * bh;
            dets.push(Detection {
                xyxy: [x1, y1, x2, y2],
                confidence: best_prob,
                class_id: best_cls as i64,
            });
        }
        Ok(dets)
    }
}
