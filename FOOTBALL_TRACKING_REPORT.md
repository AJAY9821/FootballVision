# Football Tracker — Ball Tracking & Re-ID Analysis

As of 2026-12-02

## Summary

Both problems come mostly from how the Rust engine feeds the trackers, not from BoT-SORT or ByteTrack themselves. Tuning thresholds will not fix them; four structural changes will.

- **Ball:** a generic COCO model at 384x384 cannot see a 10–20 px football in a 1080p frame, the ball is only searched on every 2nd or 3rd frame, and three fallbacks (snap to player, extrapolation, "action center") draw a ball where none was detected.
- **New IDs on re-entry:** BoT-SORT runs with no appearance embeddings and no camera-motion compensation, so it behaves like plain IoU tracking. Empty updates on in-between frames mark every track lost. The custom stitching layer can only tell teams apart by shirt brightness, so it cannot tell teammates apart.
- **Direction:** (1) feed the tracker correctly, (2) give the ball its own detector and Kalman tracker, (3) add a long-term ReID gallery on top of the short-term tracker, (4) map positions to pitch coordinates so camera pans stop breaking the spatial rules.

Scope: the Rust path (`crates/football-engine`, used by the Tauri app on port 8000). The Python backend has the same design and already has a partial fix (`predict_and_compensate`) that the Rust engine lacks.

## How the system works today

The Tauri app starts the Rust engine (`crates/football-engine`) on port 8000. Each frame is decoded; every 2nd or 3rd frame runs the detector, and the rest run a prediction-only step.

```mermaid
flowchart LR
    F[Decoded frame<br/>FFmpeg, every frame] --> D{Scheduled frame?}
    D -- yes --> R[RF-DETR Nano COCO<br/>input 384x384]:::bad
    D -- no --> E[Empty tracker update<br/>marks all tracks lost]:::bad
    E --> T[BoT-SORT / ByteTrack<br/>no ReID, no camera motion]:::bad
    R -- player boxes --> T
    R -- ball boxes --> B[Ball logic<br/>EMA, snap, action center]:::bad
    T --> S[ID stitching<br/>colour hist + brightness, 0.35–12 s]:::bad
    S --> U[Display IDs + ball<br/>Tauri UI, saved chunks]
    B --> U
    classDef bad stroke:#d33,stroke-width:2px
```

Red outline = a root cause listed in this report.

The player path and the ball path are separate: players go through trackforge BoT-SORT or ByteTrack, then a custom stitching layer maps raw track IDs to display IDs. The ball never enters a tracker.

## Problem 1: Ball tracking

The ball is lost because the detector rarely sees it. When it is lost, the fallbacks invent positions. Causes, most important first:

| # | Cause | Where | Effect |
| --- | --- | --- | --- |
| B1 | Generic COCO RF-DETR Nano, input 384x384. A 1920x1080 frame is shrunk 5x wide and 2.8x tall, so a 12 px ball becomes about 2x4 px. The class is a generic "sports ball", not trained on broadcast football. | `detector.rs` (`INPUT_SIZE`), `rfdetr-nano.meta.json` | Very low recall on wide shots, the main cause of a missing ball |
| B2 | Ball is only detected on scheduled frames (every 2nd or 3rd frame). In-between frames write a null ball. | `analytics.rs` `process_tracking_frame` | Ball flickers on and off; fast passes are sampled at 8–15 Hz |
| B3 | No proper tracker for the ball: a hand-written velocity EMA, speed capped at ±1.2 frame-widths/s, and a 0.22 jump gate that needs two agreeing detections. | `analytics.rs` `ball_state`, lines ~715–750 | Long passes and shots are rejected as outliers; the trail lags |
| B4 | Snap-to-possessor: when the ball is missed, it is placed at the nearest player's feet for up to 15 detection frames. "Possessor" means any player within 5% of screen distance, using possibly stale positions. | `analytics.rs` lines ~774–788 | Ball looks glued to a player after it was kicked away |
| B5 | "Action center" fallback: the average of all player boxes is pushed as the live ball position. | `analytics.rs` lines ~1039–1058 | A fake ball drifts in the middle of the players |
| B6 | Recovery search when lost: a zoomed ROI only on every 8th detection frame, alternating left and right half. | `analytics.rs` lines ~685–712 | Takes 1–2 s to find the ball again after a long ball |
| B7 | Low threshold (0.14) with only a size and pitch-line check. | `pick_best_ball_candidate` | White socks, heads, penalty spot and line marks become "ball" |
| B8 | A chunk's ball data is dropped if hits are under 8% of detected frames. | `finalize_chunk_payload` | Whole segments lose the ball in saved results |

Also: `rfdetr-nano.meta.json` lists `ball_class_ids` 32, 36, 37, which are tie, snowboard and sports ball. The Rust code only uses 37, but anything that reads the meta file will accept ties and snowboards as balls.

## Problem 2: New IDs when a player leaves and returns

BoT-SORT and ByteTrack are short-term trackers. They keep an ID through brief misses but were never designed to recognise a player who left the frame. That job falls to your stitching layer, which lacks the information to do it. Causes:

| # | Cause | Where | Effect |
| --- | --- | --- | --- |
| P1 | BoT-SORT gets no ReID embeddings (an empty slice is passed). trackforge then uses IoU only. | `tracker.rs` `update_with_cmc`, the `&[]` argument | BoT-SORT gives no benefit over ByteTrack |
| P2 | Camera-motion compensation is always identity: `update()` passes `None`. | `tracker.rs` `update` | When the camera pans, predicted boxes miss the players and IoU drops to 0, so new raw IDs start even for players who never left |
| P3 | In-between frames call update with zero detections. In trackforge this marks every tracked player lost and returns no tracks. | `analytics.rs` `process_tracking_frame`, trackforge `byte_cascade.rs` | Overlays vanish on predicted frames; every detection frame must "re-find" all players from the lost pool, which fails more often |
| P4 | The 180-frame buffer counts calls, not time, and `frame_rate` is ignored. | `tracker.rs` `new` (`_frame_rate`) | Lost tracks expire after 6 s at 30 fps; a player off-screen longer gets a new raw ID |
| P5 | Stitching only links gaps of 0.35–12 s. | `find_stitch_candidate` | Longer absences always produce a new display ID |
| P6 | Spatial rules use screen coordinates (same edge, or within 0.18 of screen). | `find_stitch_candidate` | With a panning camera, a player can leave on the left and return on the right; the rule rejects the true match |
| P7 | Appearance is a colour histogram of the whole box; team is a 2-cluster split on torso brightness. | `compute_player_appearance_hist`, `classify_is_white` | Teammates wear the same kit, so histograms cannot tell them apart. Similar-brightness kits, goalkeepers and referees get the wrong team and are then blocked from stitching |
| P8 | Stitching is tried once, when a new raw track reaches 4 detections. A missed match is never revisited. | `process_detection_frame` | One bad decision becomes a permanent new ID |
| P9 | New raw tracks are hidden until 4 detections (about 0.4 s at stride 3). | `MIN_CONFIRM_DETECTIONS` | Players returning to frame appear late |
| P10 | Scene cuts and replays trigger extra detection but do not reset or isolate tracking. | `process_step` `is_cut` | Replays create spurious IDs or wrong merges |

The core limit is P7: without a learned ReID feature or jersey numbers, no rule can reliably say which of ten identical shirts just came back.

## Solution options

The fixes split into quick wiring fixes (days) and model work (weeks). Effort assumes one developer.

### Ball

| Option | Fixes | Effort | Trade-off |
| --- | --- | --- | --- |
| Run the ball search on every frame using a small ROI around the predicted position, keep full-frame player detection on the stride | B2, B6 | 1–2 days | One extra small inference per frame |
| Replace the hand-written ball state with a constant-velocity Kalman filter (position + velocity, high process noise), gated by Mahalanobis distance instead of the 0.22 jump rule | B3, B7 | 2–3 days | Needs tuning on your clips |
| Remove the action-center fallback; limit possessor snap to 2–3 frames and only if the player is detected in the current frame; mark interpolated points as interpolated | B4, B5 | 0.5 day | Ball shows as "unknown" more often, but never wrong |
| Tile the frame (e.g. 2x2 or 3x2 tiles of 640 px) or raise input size for ball detection | B1 | 1–2 days | 4–6x detector cost on frames that use it |
| Fine-tune a dedicated ball detector (RF-DETR or YOLO, 640–1280 input) on football data, e.g. Roboflow Universe football datasets or SoccerNet | B1, B7 | 1–2 weeks | Biggest gain; needs a labelling and training loop |
| Offline only: fill gaps afterwards with trajectory smoothing (interpolate short gaps, drop isolated outliers) | B2, B8 | 1–2 days | Not for live view |

### Player IDs

| Option | Fixes | Effort | Trade-off |
| --- | --- | --- | --- |
| Stop calling update with empty detections. Either run the Kalman predict only (port the Python `predict_and_compensate` idea) or keep the last tracked output on in-between frames | P3 | 1 day | trackforge has no predict-only call; you may need a small fork or wrapper |
| Estimate camera motion (sparse optical flow or ORB + RANSAC on non-player pixels) and pass it as `CameraMotion` | P2 | 2–4 days | Extra CPU per frame |
| Scale the track buffer by time (seconds × fps ÷ stride) | P4 | 0.5 day | None |
| Add a ReID model (e.g. OSNet x0.25 or a sports-trained ReID in ONNX), pass embeddings to BoT-SORT | P1, P7 | 3–5 days | 10–30 ms per frame on CPU for 22 crops |
| Build a long-term ID gallery: keep each display ID's averaged ReID embedding and team; when a new track confirms, match against all inactive IDs with Hungarian assignment over appearance + team + time, and re-check for several frames before committing | P5, P6, P8 | 3–5 days | Needs a confidence rule for "new player" vs "returning" |
| Team classification from embeddings (cluster ReID or SigLIP features into 2 teams + GK + referee) instead of brightness | P7 | 2–3 days | Extra model or clustering step |
| Pitch homography (keypoint model on pitch lines) so positions are in metres, not screen pixels | P6, plus speed/distance accuracy | 1–2 weeks | Needs a pitch-keypoint model |
| Jersey-number recognition (OCR on back crops) as a hard ID key | P7 | 2–3 weeks | Numbers are visible only part of the time; best accuracy long-term |
| Reset or freeze tracking across scene cuts and replays | P10 | 1 day | Must detect replays reliably |

## Recommended plan

Fix the wiring first, because it is cheap and makes every later model change measurable. Then add ReID and a ball detector.

1. **Measure first (1 day).** Label 2–3 short clips (players + ball) and extend `tests/golden` into a scorer: ball recall, ID switches, and IDs per real player. Without this, every change is a guess.
2. **Phase 1, wiring fixes (about 1 week).**
    - No empty updates on in-between frames (P3).
    - Time-based track buffer (P4).
    - Remove action-center ball; shorten possessor snap (B4, B5).
    - Ball ROI search every frame plus a Kalman ball tracker (B2, B3, B6).
    - Camera-motion estimation passed to BoT-SORT (P2).
3. **Phase 2, appearance (1–2 weeks).**
    - ONNX ReID model, embeddings into BoT-SORT (P1).
    - Long-term ID gallery replacing `find_stitch_candidate` (P5, P6, P8).
    - Embedding-based team classification (P7).
4. **Phase 3, accuracy (2–4 weeks).**
    - Fine-tuned football ball detector at higher resolution (B1).
    - Pitch homography for positions in metres.
    - Optional: jersey-number OCR.

### Decisions for you

- [ ] Live or offline? Offline analysis allows look-ahead smoothing for the ball and global ID merging after the match, which is far more accurate than live.
- [ ] Which camera footage? A single broadcast camera that pans needs camera-motion compensation and homography; a fixed tactical camera does not.
- [ ] CPU-only or GPU? A ReID model and tiled ball detection are fine on GPU, tight on CPU at full frame rate.
- [ ] Keep two engines? The Python backend and Rust engine duplicate the same logic and already drift apart. Pick one as the source of truth.
- [ ] Acceptable trade-off: is a "new ID" (safe) better or worse for you than a wrong merge of two players (looks right, corrupts stats)?
