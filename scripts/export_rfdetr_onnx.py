"""Export RF-DETR Nano to static ONNX and capture golden Python reference fixtures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnx
import torch
from inference_models import AutoModel

from backend.pipeline.chunk_processor import MatchAnalyticsState


def _register_bicubic_aa_symbolic() -> None:
    """Map bicubic_aa to standard ONNX cubic Resize for opset 17 compatibility."""

    @torch.onnx.symbolic_helper.parse_args("v", "is", "b", "fs")
    def _upsample_bicubic2d_aa(g, input_t, output_size, align_corners, scales=None):
        return torch.onnx.symbolic_opset11.upsample_bicubic2d(g, input_t, output_size, align_corners, scales)

    torch.onnx.register_custom_op_symbolic("aten::_upsample_bicubic2d_aa", _upsample_bicubic2d_aa, 17)


def export_rfdetr_nano(output_dir: Path) -> tuple[Any, Path]:
    """Export rfdetr-nano to ONNX + metadata JSON and return (model, onnx_path)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = output_dir / "rfdetr-nano.onnx"
    meta_path = output_dir / "rfdetr-nano.meta.json"

    model = AutoModel.from_pretrained("rfdetr-nano", device="cpu")
    model.optimize_for_inference(compile=False)
    exp_mod = model._inference_model.eval()
    _register_bicubic_aa_symbolic()

    dummy_input = torch.randn(1, 3, 384, 384, dtype=torch.float32)
    torch.onnx.export(
        exp_mod,
        (dummy_input,),
        str(onnx_path),
        input_names=["images"],
        output_names=["pred_boxes", "pred_logits"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(onnx_path)))

    meta = {
        "model_id": "rfdetr-nano",
        "input_name": "images",
        "input_shape": [1, 3, 384, 384],
        "input_color_order": "RGB",
        "normalization_mean": [0.485, 0.456, 0.406],
        "normalization_std": [0.229, 0.224, 0.225],
        "outputs": {
            "pred_boxes": {"shape": [1, 300, 4], "format": "cxcywh_norm"},
            "pred_logits": {"shape": [1, 300, 91], "activation": "sigmoid"},
        },
        "person_class_ids": [0, 1],
        "ball_class_ids": [32, 36, 37],
        "class_names": list(getattr(model, "class_names", [])),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return model, onnx_path


def capture_golden_baseline(model: Any, sample_video: Path, output_json: Path, max_frames: int = 30) -> None:
    """Capture frame-0 detections and 30-frame MatchAnalyticsState chunk output."""
    cap = cv2.VideoCapture(str(sample_video))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open sample video: {sample_video}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    state = MatchAnalyticsState(
        job_id="golden_baseline",
        source_video_path=str(sample_video),
        tracker_type="botsort",
        fps=fps,
        width=width,
        height=height,
        total_video_frames=total_frames,
        start_frame=0,
        max_frames=max_frames,
        chunk_seconds=5,
        sampling_stride=3,
        adaptive_detection=True,
    )

    frame0_dets: list[dict[str, Any]] = []
    for f_idx in range(max_frames):
        ret, frame = cap.read()
        if not ret:
            break
        if f_idx == 0:
            state.calibrate_reference_frame(frame, model)
            with torch.inference_mode():
                preds = model(frame)
            if preds:
                sv_dets = preds[0].to_supervision()
                for xyxy, conf, cid in zip(sv_dets.xyxy, sv_dets.confidence, sv_dets.class_id):
                    if float(conf) >= 0.25:
                        frame0_dets.append(
                            {
                                "xyxy": [round(float(v), 2) for v in xyxy],
                                "confidence": round(float(conf), 4),
                                "class_id": int(cid),
                            }
                        )
        state.process_step(frame, f_idx, model)
    cap.release()

    chunk_payload = state.finalize_chunk_payload(0, max_frames, 0.1)
    baseline = {
        "sample_video": str(sample_video),
        "fps": fps,
        "width": width,
        "height": height,
        "max_frames": max_frames,
        "frame0_detections": frame0_dets,
        "players_summary": chunk_payload["players"],
        "stitched_tracks_total": state.stitched_tracks_total,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(baseline, indent=2), encoding="utf-8")


if __name__ == "__main__":
    m, onnx_file = export_rfdetr_nano(Path("backend/models"))
    capture_golden_baseline(
        m,
        Path("backend/samples/sample_match.mp4"),
        Path("tests/golden/sample_match_baseline.json"),
    )
    print(f"Saved {onnx_file} and tests/golden/sample_match_baseline.json")
