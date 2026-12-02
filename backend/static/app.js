let selectedFile = null;
let selectedLocalPath = null;
let isSample = false;
let localObjectUrl = null;
let currentVideoFps = 25.0;
let currentVideoTotalFrames = 0;
let timerInterval = null;
let activeEventSource = null;
let currentJobId = null;
let lastAppliedChunk = -1;
let playerTimeMap = {};
let frameOverlays = [];
let playersData = [];
let selectedPlayerId = null;
let mergeSourcePlayerId = null;
let showVideoBoxes = true;
let analyzedHorizonS = 0.0;
let isJobRunning = false;
let aiLiveSync = true;
let waitingForAiHorizon = false;
let autoPlayStarted = false;
let lastOverlayTs = -1.0;
let lastBallTs = -1.0;
let lastRadarTsByTid = {};
let windowFetchInFlight = false;
const MAX_CLIENT_OVERLAYS = 4500;

const backendUrl = window.__TAURI__ ? "http://127.0.0.1:8000" : window.location.origin;

// DOM Elements
const dropZone = document.getElementById("dropZone");
const fileInput = document.getElementById("fileInput");
const selectedFileName = document.getElementById("selectedFileName");
const btnUseSample = document.getElementById("btnUseSample");
const refFrameGroup = document.getElementById("refFrameGroup");
const refFrameSlider = document.getElementById("refFrameSlider");
const lblRefFrame = document.getElementById("lblRefFrame");
const refPreviewImg = document.getElementById("refPreviewImg");
const refPreviewHint = document.getElementById("refPreviewHint");
const chunkSecondsSelect = document.getElementById("chunkSecondsSelect");
const samplingSelect = document.getElementById("samplingSelect");
const chkAdaptiveDet = document.getElementById("chkAdaptiveDet");
const hardwareHint = document.getElementById("hardwareHint");
const storageHint = document.getElementById("storageHint");
const btnCleanStorage = document.getElementById("btnCleanStorage");
const frameSlider = document.getElementById("frameSlider");
const lblFrameCount = document.getElementById("lblFrameCount");
const btnAnalyze = document.getElementById("btnAnalyze");
const progressBox = document.getElementById("progressBox");
const progressBarFill = document.getElementById("progressBarFill");
const chunkProgressText = document.getElementById("chunkProgressText");
const btnPauseJob = document.getElementById("btnPauseJob");
const btnResumeJob = document.getElementById("btnResumeJob");
const btnCancelJob = document.getElementById("btnCancelJob");
const resumableJobsBox = document.getElementById("resumableJobsBox");
const resumableJobsList = document.getElementById("resumableJobsList");
const statusMessage = document.getElementById("statusMessage");
const statusTimer = document.getElementById("statusTimer");
const videoPlayer = document.getElementById("videoPlayer");
const videoOverlayCanvas = document.getElementById("videoOverlayCanvas");
const videoOverlayCtx = videoOverlayCanvas ? videoOverlayCanvas.getContext("2d") : null;
const btnToggleVideoBoxes = document.getElementById("btnToggleVideoBoxes");
const btnExportMp4 = document.getElementById("btnExportMp4");
const playerEmptyState = document.getElementById("playerEmptyState");
const metricsCard = document.getElementById("metricsCard");
const pitchCanvas = document.getElementById("pitchCanvas");
const ctx = pitchCanvas.getContext("2d");
const videoCurrentTime = document.getElementById("videoCurrentTime");
const radarSelectedLabel = document.getElementById("radarSelectedLabel");
const transportHorizonFill = document.getElementById("transportHorizonFill");
const lblHorizonBadge = document.getElementById("lblHorizonBadge");
const btnAiLiveSync = document.getElementById("btnAiLiveSync");
const btnToggleSetup = document.getElementById("btnToggleSetup");
const mainLayout = document.getElementById("mainLayout");
const radarAheadNotice = document.getElementById("radarAheadNotice");
const qualityPresetBtns = document.querySelectorAll(".quality-pill-btn");

// Dual View Mode Elements
const workspaceContainer = document.getElementById("workspaceContainer");
const videoCard = document.getElementById("videoCard");
const btnViewFull = document.getElementById("btnViewFull");
const btnViewSplit = document.getElementById("btnViewSplit");
const btnPipToggle = document.getElementById("btnPipToggle");
const pitchCardTitle = document.getElementById("pitchCardTitle");
const tacticalTooltip = document.getElementById("tacticalTooltip");

// Tactical Overlay Toggles
const btnToggleTails = document.getElementById("btnToggleTails");
const btnToggleHull = document.getElementById("btnToggleHull");
const btnToggleOffside = document.getElementById("btnToggleOffside");
const btnToggleChannels = document.getElementById("btnToggleChannels");
const btnToggleBall = document.getElementById("btnToggleBall");

// Transport Bar Controls (Full Mode)
const btnTransportPlay = document.getElementById("btnTransportPlay");
const transportTimecode = document.getElementById("transportTimecode");
const transportSlider = document.getElementById("transportSlider");
const transportDuration = document.getElementById("transportDuration");
const btnTransportSpeed = document.getElementById("btnTransportSpeed");

// Shared State Variables
let currentViewMode = "full"; // "full" (default) or "split"
let showTails = true;
let showTeamShape = true;
let showOffsideLine = true;
let showChannels = false;
let showBall = true;
let activeHighlightId = null;
let radarAnimFrame = null;
let ballTrajectory = [];
let hoveredPlayerId = null;

// Initialize Default Mode: Full Tactical Pitch (105m x 68m scale)
pitchCanvas.width = 1050;
pitchCanvas.height = 680;

function setViewMode(mode) {
  currentViewMode = mode;
  if (mode === "full") {
    workspaceContainer.className = "workspace-mode-full";
    btnViewFull.classList.add("active");
    btnViewSplit.classList.remove("active");
    pitchCardTitle.textContent = "⚽ FULL TACTICAL PITCH RADAR (105m × 68m)";
    pitchCanvas.width = 1050;
    pitchCanvas.height = 680;
  } else {
    workspaceContainer.className = "workspace-mode-split";
    btnViewFull.classList.remove("active");
    btnViewSplit.classList.add("active");
    pitchCardTitle.textContent = "⚽ 2D TACTICAL PITCH RADAR";
    pitchCanvas.width = 640;
    pitchCanvas.height = 400;
  }
  renderRadar(videoPlayer.currentTime || 0, activeHighlightId);
}

if (btnViewFull) btnViewFull.addEventListener("click", () => setViewMode("full"));
if (btnViewSplit) btnViewSplit.addEventListener("click", () => setViewMode("split"));

// PIP Minimize/Expand Toggle
if (btnPipToggle) {
  btnPipToggle.addEventListener("click", (e) => {
    e.stopPropagation();
    videoCard.classList.toggle("pip-minimized");
    btnPipToggle.textContent = videoCard.classList.contains("pip-minimized") ? "▲" : "─";
  });
}

// Tactical Overlay Toggles
if (btnToggleTails) {
  btnToggleTails.addEventListener("click", () => {
    showTails = !showTails;
    btnToggleTails.classList.toggle("active", showTails);
    renderRadar(videoPlayer.currentTime || 0, activeHighlightId);
  });
}
if (btnToggleHull) {
  btnToggleHull.addEventListener("click", () => {
    showTeamShape = !showTeamShape;
    btnToggleHull.classList.toggle("active", showTeamShape);
    renderRadar(videoPlayer.currentTime || 0, activeHighlightId);
  });
}
if (btnToggleOffside) {
  btnToggleOffside.addEventListener("click", () => {
    showOffsideLine = !showOffsideLine;
    btnToggleOffside.classList.toggle("active", showOffsideLine);
    renderRadar(videoPlayer.currentTime || 0, activeHighlightId);
  });
}
if (btnToggleChannels) {
  btnToggleChannels.addEventListener("click", () => {
    showChannels = !showChannels;
    btnToggleChannels.classList.toggle("active", showChannels);
    renderRadar(videoPlayer.currentTime || 0, activeHighlightId);
  });
}
if (btnToggleBall) {
  btnToggleBall.addEventListener("click", () => {
    showBall = !showBall;
    btnToggleBall.classList.toggle("active", showBall);
    renderRadar(videoPlayer.currentTime || 0, activeHighlightId);
  });
}

// Dedicated Transport Bar Handlers (Full Mode)
if (btnTransportPlay) {
  btnTransportPlay.addEventListener("click", () => {
    if (videoPlayer.paused || videoPlayer.ended) {
      videoPlayer.play();
      btnTransportPlay.textContent = "⏸";
    } else {
      videoPlayer.pause();
      btnTransportPlay.textContent = "▶";
    }
  });
}

if (transportSlider) {
  transportSlider.addEventListener("input", (e) => {
    if (videoPlayer.duration) {
      videoPlayer.currentTime = (e.target.value / 100) * videoPlayer.duration;
      renderRadar(videoPlayer.currentTime, activeHighlightId);
    }
  });
}

let playbackSpeeds = [1.0, 1.25, 1.5, 0.5];
let speedIdx = 0;
if (btnTransportSpeed) {
  btnTransportSpeed.addEventListener("click", () => {
    speedIdx = (speedIdx + 1) % playbackSpeeds.length;
    const spd = playbackSpeeds[speedIdx];
    videoPlayer.playbackRate = spd;
    btnTransportSpeed.textContent = `${spd.toFixed(1)}x`;
  });
}

// 2D Monotone Chain Convex Hull algorithm for tactical team polygons
function getConvexHull(points) {
  if (points.length <= 2) return points;
  const pts = points.slice().sort((a, b) => (a[0] === b[0] ? a[1] - b[1] : a[0] - b[0]));
  const lower = [];
  for (let p of pts) {
    while (
      lower.length >= 2 &&
      (lower[lower.length - 1][0] - lower[lower.length - 2][0]) * (p[1] - lower[lower.length - 2][1]) -
        (lower[lower.length - 1][1] - lower[lower.length - 2][1]) * (p[0] - lower[lower.length - 2][0]) <=
        0
    ) {
      lower.pop();
    }
    lower.push(p);
  }
  const upper = [];
  for (let i = pts.length - 1; i >= 0; i--) {
    const p = pts[i];
    while (
      upper.length >= 2 &&
      (upper[upper.length - 1][0] - upper[upper.length - 2][0]) * (p[1] - upper[upper.length - 2][1]) -
        (upper[upper.length - 1][1] - upper[upper.length - 2][1]) * (p[0] - upper[upper.length - 2][0]) <=
        0
    ) {
      upper.pop();
    }
    upper.push(p);
  }
  upper.pop();
  lower.pop();
  return lower.concat(upper);
}

// Draw broadcast-grade FIFA 105m x 68m pitch with mowing stripes and optional channels
function drawPitch() {
  const w = pitchCanvas.width;
  const h = pitchCanvas.height;
  const scale = w / 1050; // Dynamic resolution scaling
  const pad = 24 * scale;
  const pitchW = w - pad * 2;
  const pitchH = h - pad * 2;

  // Outer run-off apron
  ctx.fillStyle = "#0e3d1f";
  ctx.fillRect(0, 0, w, h);

  // Alternating vertical lawn-mower grass stripes (10 stripes across pitch)
  const numStripes = 10;
  const stripeW = pitchW / numStripes;

  for (let i = 0; i < numStripes; i++) {
    ctx.fillStyle = i % 2 === 0 ? "#15803d" : "#166534";
    ctx.fillRect(pad + i * stripeW, pad, stripeW, pitchH);
  }

  // Tactical Channels Overlay (5 Corridors: Flank, Half-Space, Center, Half-Space, Flank)
  if (showChannels) {
    const channelRatios = [0.18, 0.36, 0.64, 0.82];
    // Shading for Left Half-Space
    ctx.fillStyle = "rgba(56, 189, 248, 0.06)";
    ctx.fillRect(pad + pitchW * 0.18, pad, pitchW * 0.18, pitchH);
    // Shading for Right Half-Space
    ctx.fillRect(pad + pitchW * 0.64, pad, pitchW * 0.18, pitchH);

    ctx.strokeStyle = "rgba(255, 255, 255, 0.18)";
    ctx.lineWidth = 1.2 * scale;
    ctx.setLineDash([6 * scale, 4 * scale]);
    channelRatios.forEach((ratio) => {
      const cx = pad + pitchW * ratio;
      ctx.beginPath();
      ctx.moveTo(cx, pad);
      ctx.lineTo(cx, h - pad);
      ctx.stroke();
    });
    ctx.setLineDash([]);
  }

  // Pitch white line markings
  ctx.strokeStyle = "rgba(255, 255, 255, 0.85)";
  ctx.lineWidth = 2.0 * scale;

  // Outer touchline & goal-line border
  ctx.strokeRect(pad, pad, pitchW, pitchH);

  // Halfway line
  ctx.beginPath();
  ctx.moveTo(w / 2, pad);
  ctx.lineTo(w / 2, h - pad);
  ctx.stroke();

  // Center circle & center kick-off spot
  ctx.beginPath();
  ctx.arc(w / 2, h / 2, 85 * scale, 0, Math.PI * 2);
  ctx.stroke();

  ctx.beginPath();
  ctx.arc(w / 2, h / 2, 4.5 * scale, 0, Math.PI * 2);
  ctx.fillStyle = "#ffffff";
  ctx.fill();

  // Penalty areas (18-yard boxes: 16.5m depth x 40.3m height)
  const penW = 165 * scale;
  const penH = 403 * scale;
  ctx.strokeRect(pad, (h - penH) / 2, penW, penH);
  ctx.strokeRect(w - pad - penW, (h - penH) / 2, penW, penH);

  // 6-yard goal areas (5.5m depth x 18.3m height)
  const goalW = 55 * scale;
  const goalH = 183 * scale;
  ctx.strokeRect(pad, (h - goalH) / 2, goalW, goalH);
  ctx.strokeRect(w - pad - goalW, (h - goalH) / 2, goalW, goalH);

  // Penalty spots (11m from goal line)
  const spotDist = 110 * scale;
  ctx.beginPath();
  ctx.arc(pad + spotDist, h / 2, 3.5 * scale, 0, Math.PI * 2);
  ctx.fill();

  ctx.beginPath();
  ctx.arc(w - pad - spotDist, h / 2, 3.5 * scale, 0, Math.PI * 2);
  ctx.fill();

  // Penalty arcs ("D" arcs)
  const arcR = 85 * scale;
  ctx.beginPath();
  ctx.arc(pad + spotDist, h / 2, arcR, -0.92, 0.92);
  ctx.stroke();

  ctx.beginPath();
  ctx.arc(w - pad - spotDist, h / 2, arcR, Math.PI - 0.92, Math.PI + 0.92);
  ctx.stroke();

  // Corner arcs (all 4 corners)
  const cornerR = 18 * scale;
  ctx.beginPath();
  ctx.arc(pad, pad, cornerR, 0, Math.PI / 2);
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(pad, h - pad, cornerR, -Math.PI / 2, 0);
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(w - pad, pad, cornerR, Math.PI / 2, Math.PI);
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(w - pad, h - pad, cornerR, Math.PI, -Math.PI / 2);
  ctx.stroke();

  // Goal nets (extensions outside the goal line)
  const netDepth = 12 * scale;
  const netH = 74 * scale;
  ctx.strokeRect(pad - netDepth, (h - netH) / 2, netDepth, netH);
  ctx.strokeRect(w - pad, (h - netH) / 2, netDepth, netH);

  // Faint team territory watermarks
  ctx.font = `bold ${Math.round(20 * scale)}px -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif`;
  ctx.textAlign = "center";
  ctx.fillStyle = "rgba(255, 255, 255, 0.35)";
  ctx.fillText("TEAM WHITE", pad + pitchW * 0.25, pad + 38 * scale);

  ctx.fillStyle = "rgba(56, 189, 248, 0.55)";
  ctx.fillText("ELECTRIC BLUE", pad + pitchW * 0.75, pad + 38 * scale);
}

// Interpolate player position at time t (returns [x, y, confirmedState])
function getPlayerPositionAt(p, t) {
  if (!p.time_positions || p.time_positions.length === 0) {
    if (p.positions_norm && p.positions_norm.length > 0) {
      const lastPt = p.positions_norm[p.positions_norm.length - 1];
      return [lastPt[0], lastPt[1], 1];
    }
    return null;
  }
  const tp = p.time_positions;
  if (t < tp[0][0]) {
    if (tp[0][0] <= 0.8 || t <= 0.1) return [tp[0][1], tp[0][2], tp[0][3] ?? 1];
    return null;
  }
  if (t > tp[tp.length - 1][0] + 0.6) return null;

  let low = 0,
    high = tp.length - 1;
  while (low <= high) {
    const mid = Math.floor((low + high) / 2);
    if (tp[mid][0] < t) low = mid + 1;
    else high = mid - 1;
  }
  const idx = Math.max(0, Math.min(tp.length - 2, low - 1));
  const p1 = tp[idx];
  const p2 = tp[idx + 1] || p1;

  if (p1[0] === p2[0]) return [p1[1], p1[2], p1[3] ?? 1];
  const ratio = Math.max(0, Math.min(1, (t - p1[0]) / (p2[0] - p1[0])));
  const isConfirmed = (p1[3] ?? 1) === 1 && (p2[3] ?? 1) === 1 && Math.abs(t - p1[0]) <= 0.25 ? 1 : 0;
  return [p1[1] + (p2[1] - p1[1]) * ratio, p1[2] + (p2[2] - p1[2]) * ratio, isConfirmed];
}

// Get recent trajectory points for 1.5s fading momentum tails
function getPlayerRecentTrail(p, t, lookback = 1.5) {
  if (!p.time_positions) return [];
  const startT = Math.max(0, t - lookback);
  return p.time_positions.filter((pt) => pt[0] >= startT && pt[0] <= t).map((pt) => [pt[1], pt[2]]);
}

// Interpolate yellow ball position at time t (hides past AI horizon like players)
function getBallPositionAt(t) {
  if (!ballTrajectory || ballTrajectory.length === 0) return null;
  const bt = ballTrajectory;
  if (t < bt[0][0]) {
    if (bt[0][0] <= 0.8 || t <= 0.1) return [bt[0][1], bt[0][2]];
    return null;
  }
  if (t > bt[bt.length - 1][0] + 0.6) return null;

  let low = 0,
    high = bt.length - 1;
  while (low <= high) {
    const mid = Math.floor((low + high) / 2);
    if (bt[mid][0] < t) low = mid + 1;
    else high = mid - 1;
  }
  const idx = Math.max(0, Math.min(bt.length - 2, low - 1));
  const p1 = bt[idx];
  const p2 = bt[idx + 1] || p1;

  if (p1[0] === p2[0]) return [p1[1], p1[2]];
  const ratio = Math.max(0, Math.min(1, (t - p1[0]) / (p2[0] - p1[0])));
  return [p1[1] + (p2[1] - p1[1]) * ratio, p1[2] + (p2[2] - p1[2]) * ratio];
}

// Render dynamic, animated 2D Tactical Pitch Radar
function renderRadar(currentTime = 0, highlightId = null) {
  drawPitch();
  if (radarAheadNotice) {
    if (analyzedHorizonS > 0 && currentTime > analyzedHorizonS + 0.6) {
      const m = Math.floor(analyzedHorizonS / 60);
      const s = Math.floor(analyzedHorizonS % 60);
      const hStr = `${m.toString().padStart(2, "0")}:${s.toString().padStart(2, "0")}`;
      radarAheadNotice.textContent = `⏳ Video is ahead of AI (${hStr} analyzed) · Scrub inside green bar`;
      radarAheadNotice.style.display = "block";
    } else {
      radarAheadNotice.style.display = "none";
    }
  }
  const w = pitchCanvas.width;
  const h = pitchCanvas.height;
  const scale = w / 1050;
  const pad = 24 * scale;
  const pitchW = w - pad * 2;
  const pitchH = h - pad * 2;

  if (!playersData || playersData.length === 0) return;

  const activePlayers = [];
  const teamWhiteCoords = [];
  const teamDarkCoords = [];

  // 1. Collect current player positions at video timestamp
  playersData.forEach((p) => {
    const pos = getPlayerPositionAt(p, currentTime);
    if (!pos) return;

    const px = pad + pos[0] * pitchW;
    const py = pad + pos[1] * pitchH;
    const isWhite = p.team.includes("White");
    const isPredicted = (pos[2] ?? 1) === 0;

    activePlayers.push({ player: p, x: px, y: py, isWhite, isPredicted });
    if (isWhite) teamWhiteCoords.push([px, py]);
    else teamDarkCoords.push([px, py]);
  });

  // 2. Tactical Overlay: Team Compactness Polygons (Convex Hull)
  if (showTeamShape) {
    // Team White Outfield Formation Block
    if (teamWhiteCoords.length >= 3) {
      const hullWhite = getConvexHull(teamWhiteCoords);
      ctx.beginPath();
      hullWhite.forEach((pt, i) => {
        if (i === 0) ctx.moveTo(pt[0], pt[1]);
        else ctx.lineTo(pt[0], pt[1]);
      });
      ctx.closePath();
      ctx.fillStyle = "rgba(255, 255, 255, 0.10)";
      ctx.fill();
      ctx.strokeStyle = "rgba(255, 255, 255, 0.70)";
      ctx.lineWidth = 1.8 * scale;
      ctx.setLineDash([5 * scale, 3 * scale]);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // Team Electric Blue Outfield Formation Block
    if (teamDarkCoords.length >= 3) {
      const hullDark = getConvexHull(teamDarkCoords);
      ctx.beginPath();
      hullDark.forEach((pt, i) => {
        if (i === 0) ctx.moveTo(pt[0], pt[1]);
        else ctx.lineTo(pt[0], pt[1]);
      });
      ctx.closePath();
      ctx.fillStyle = "rgba(0, 210, 255, 0.16)";
      ctx.fill();
      ctx.strokeStyle = "rgba(0, 210, 255, 0.85)";
      ctx.lineWidth = 1.8 * scale;
      ctx.setLineDash([5 * scale, 3 * scale]);
      ctx.stroke();
      ctx.setLineDash([]);
    }
  }

  // 3. Tactical Overlay: Defensive Offside Lines
  if (showOffsideLine) {
    if (teamWhiteCoords.length >= 3) {
      const sortedX = teamWhiteCoords.map((pt) => pt[0]).sort((a, b) => a - b);
      const defX = sortedX[Math.min(1, sortedX.length - 1)];
      ctx.beginPath();
      ctx.moveTo(defX, pad);
      ctx.lineTo(defX, h - pad);
      ctx.strokeStyle = "#facc15";
      ctx.lineWidth = 2.0 * scale;
      ctx.setLineDash([6 * scale, 4 * scale]);
      ctx.stroke();
      ctx.setLineDash([]);
    }
    if (teamDarkCoords.length >= 3) {
      const sortedX = teamDarkCoords.map((pt) => pt[0]).sort((a, b) => b - a);
      const defX = sortedX[Math.min(1, sortedX.length - 1)];
      ctx.beginPath();
      ctx.moveTo(defX, pad);
      ctx.lineTo(defX, h - pad);
      ctx.strokeStyle = "#facc15";
      ctx.lineWidth = 2.0 * scale;
      ctx.setLineDash([6 * scale, 4 * scale]);
      ctx.stroke();
      ctx.setLineDash([]);
    }
  }

  // 4. Short 1.5s Fading Momentum Tails
  if (showTails) {
    activePlayers.forEach(({ player, isWhite }) => {
      const trail = getPlayerRecentTrail(player, currentTime, 1.5);
      if (trail.length >= 2) {
        ctx.save();
        ctx.beginPath();
        trail.forEach((pt, idx) => {
          const px = pad + pt[0] * pitchW;
          const py = pad + pt[1] * pitchH;
          if (idx === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        ctx.strokeStyle = isWhite ? "rgba(255, 255, 255, 0.45)" : "rgba(0, 210, 255, 0.65)";
        ctx.lineWidth = 2.5 * scale;
        ctx.lineCap = "round";
        ctx.stroke();
        ctx.restore();
      }
    });
  }

  // 5. Full Match Run Path ONLY for the selected/locked player
  if (highlightId !== null) {
    const selPlayer = playersData.find((p) => p.id === highlightId);
    if (selPlayer && selPlayer.positions_norm && selPlayer.positions_norm.length > 1) {
      const isWhite = selPlayer.team.includes("White");
      ctx.save();
      ctx.beginPath();
      selPlayer.positions_norm.forEach((pt, idx) => {
        const px = pad + pt[0] * pitchW;
        const py = pad + pt[1] * pitchH;
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.strokeStyle = isWhite ? "#ffffff" : "#00d2ff";
      ctx.lineWidth = 3.5 * scale;
      ctx.shadowColor = isWhite ? "rgba(255, 255, 255, 0.8)" : "rgba(0, 210, 255, 0.9)";
      ctx.shadowBlur = 10 * scale;
      ctx.stroke();
      ctx.restore();
    }
  }

  // 6. Yellow Ball Marker (🟡 Ball) + Nearest-Player Possession Ring
  let possessorId = null;
  if (showBall) {
    const ballPos = getBallPositionAt(currentTime);
    if (ballPos) {
      const bx = pad + ballPos[0] * pitchW;
      const by = pad + ballPos[1] * pitchH;
      let bestDistPx = 0.055 * pitchW;
      activePlayers.forEach(({ player, x, y }) => {
        const d = Math.hypot(x - bx, y - by);
        if (d < bestDistPx) {
          bestDistPx = d;
          possessorId = player.id;
        }
      });

      ctx.save();
      // Outer radiant aura
      ctx.shadowColor = "#facc15";
      ctx.shadowBlur = 12 * scale;

      // Ball puck body
      ctx.beginPath();
      ctx.arc(bx, by, 8 * scale, 0, Math.PI * 2);
      ctx.fillStyle = "#facc15";
      ctx.fill();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 2.0 * scale;
      ctx.stroke();

      // White core
      ctx.beginPath();
      ctx.arc(bx, by, 3 * scale, 0, Math.PI * 2);
      ctx.fillStyle = "#ffffff";
      ctx.fill();
      ctx.restore();
    }
  }

  // 7. Numbered Player Pucks with Drop Shadow (Solid = Det, Dashed halo = Predicted)
  activePlayers.forEach(({ player, x, y, isWhite, isPredicted }) => {
    const isSelected = highlightId === player.id;
    const isHovered = hoveredPlayerId === player.id;
    const hasBall = possessorId === player.id;
    const puckRadius = (isSelected || isHovered ? 15 : 12) * scale;

    if (hasBall && !isSelected) {
      ctx.beginPath();
      ctx.arc(x, y, puckRadius + 4 * scale, 0, Math.PI * 2);
      ctx.strokeStyle = "#facc15";
      ctx.lineWidth = 2.2 * scale;
      ctx.stroke();
    }

    // Glowing selection ring
    if (isSelected || isHovered) {
      ctx.beginPath();
      ctx.arc(x, y, puckRadius + 6 * scale, 0, Math.PI * 2);
      ctx.strokeStyle = "#facc15";
      ctx.lineWidth = 3 * scale;
      ctx.stroke();
    } else if (isPredicted) {
      ctx.save();
      ctx.setLineDash([3 * scale, 2.5 * scale]);
      ctx.beginPath();
      ctx.arc(x, y, puckRadius + 3 * scale, 0, Math.PI * 2);
      ctx.strokeStyle = isWhite ? "rgba(255,255,255,0.65)" : "rgba(0,210,255,0.7)";
      ctx.lineWidth = 1.4 * scale;
      ctx.stroke();
      ctx.restore();
    }

    // Drop shadow
    ctx.save();
    ctx.shadowColor = "rgba(0, 0, 0, 0.65)";
    ctx.shadowBlur = 6 * scale;
    ctx.shadowOffsetY = 2.5 * scale;

    // Puck Body
    ctx.beginPath();
    ctx.arc(x, y, puckRadius, 0, Math.PI * 2);
    ctx.fillStyle = isWhite ? "#ffffff" : "#00d2ff";
    ctx.fill();
    ctx.restore();

    // Puck Border
    ctx.strokeStyle = isWhite ? "#0f172a" : "#ffffff";
    ctx.lineWidth = 2.2 * scale;
    ctx.stroke();

    // AI Tracker ID Number centered
    ctx.fillStyle = isWhite ? "#0f172a" : "#ffffff";
    ctx.font = `bold ${Math.round((isSelected ? 13 : 11) * scale)}px -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(`${player.id}`, x, y + 0.5 * scale);
  });
}

// Toggle Live AI Boxes Overlay on Video
if (btnToggleVideoBoxes) {
  btnToggleVideoBoxes.addEventListener("click", () => {
    showVideoBoxes = !showVideoBoxes;
    btnToggleVideoBoxes.classList.toggle("active", showVideoBoxes);
    renderVideoOverlay(videoPlayer.currentTime || 0);
  });
}

// Find closest processed frame overlay at video timestamp t
function getOverlayAt(t) {
  if (!frameOverlays || frameOverlays.length === 0) return null;
  let low = 0;
  let high = frameOverlays.length - 1;
  while (low <= high) {
    const mid = Math.floor((low + high) / 2);
    if (frameOverlays[mid][0] < t) low = mid + 1;
    else high = mid - 1;
  }
  const candA = frameOverlays[Math.max(0, Math.min(frameOverlays.length - 1, low))];
  const candB = frameOverlays[Math.max(0, Math.min(frameOverlays.length - 1, low - 1))];
  const best = Math.abs(candA[0] - t) <= Math.abs(candB[0] - t) ? candA : candB;
  if (Math.abs(best[0] - t) > 0.65) return null;
  return best;
}

// Render live AI bounding boxes & ball marker cleanly over HTML5 video
function renderVideoOverlay(currentTime = 0) {
  if (!videoOverlayCanvas || !videoOverlayCtx) return;
  const cw = videoPlayer.clientWidth || 0;
  const ch = videoPlayer.clientHeight || 0;
  if (cw === 0 || ch === 0) return;

  if (videoOverlayCanvas.width !== cw || videoOverlayCanvas.height !== ch) {
    videoOverlayCanvas.width = cw;
    videoOverlayCanvas.height = ch;
  }
  videoOverlayCtx.clearRect(0, 0, cw, ch);

  if (!showVideoBoxes) return;
  const ov = getOverlayAt(currentTime);
  if (!ov) return;

  // Account for object-fit: contain letterboxing
  const vw = videoPlayer.videoWidth || cw;
  const vh = videoPlayer.videoHeight || ch;
  const videoRatio = vw / vh;
  const boxRatio = cw / ch;
  let drawW = cw;
  let drawH = ch;
  let offX = 0;
  let offY = 0;
  if (videoRatio > boxRatio) {
    drawH = cw / videoRatio;
    offY = (ch - drawH) / 2;
  } else {
    drawW = ch * videoRatio;
    offX = (cw - drawW) / 2;
  }

  const boxes = ov[1] || [];
  const ballNorm = ov[2];

  boxes.forEach((b) => {
    const [tid, isWhite, x1, y1, x2, y2, detState = 1] = b;
    const isLocked = activeHighlightId === tid;
    const isPredicted = detState === 0;
    const px1 = offX + x1 * drawW;
    const py1 = offY + y1 * drawH;
    const bw = (x2 - x1) * drawW;
    const bh = (y2 - y1) * drawH;

    const strokeColor = isLocked ? "#facc15" : isWhite ? "#ffffff" : "#00d2ff";
    videoOverlayCtx.save();
    videoOverlayCtx.globalAlpha = isPredicted && !isLocked ? 0.82 : 1.0;
    if (isPredicted) videoOverlayCtx.setLineDash([5, 3]);
    videoOverlayCtx.strokeStyle = strokeColor;
    videoOverlayCtx.lineWidth = isLocked ? 3 : isPredicted ? 1.5 : 1.85;
    videoOverlayCtx.strokeRect(px1, py1, bw, bh);
    videoOverlayCtx.restore();

    // Compact ID pill (distinguishes confirmed vs ~predicted)
    const idPrefix = isPredicted ? "~#" : "#";
    const label = isLocked ? `🎯 ${idPrefix}${tid}` : `${idPrefix}${tid}`;
    videoOverlayCtx.font = "bold 10px -apple-system, BlinkMacSystemFont, sans-serif";
    const textW = videoOverlayCtx.measureText(label).width + 8;
    const tagY = Math.max(0, py1 - 15);
    videoOverlayCtx.fillStyle = isLocked ? "#facc15" : isWhite ? "rgba(255,255,255,0.9)" : "rgba(0,168,232,0.9)";
    videoOverlayCtx.fillRect(px1, tagY, textW, 14);
    videoOverlayCtx.fillStyle = isLocked || isWhite ? "#0f172a" : "#ffffff";
    videoOverlayCtx.fillText(label, px1 + 4, tagY + 11);
  });

  if (ballNorm) {
    const bx = offX + ballNorm[0] * drawW;
    const by = offY + ballNorm[1] * drawH;
    videoOverlayCtx.beginPath();
    videoOverlayCtx.arc(bx, by, 5, 0, Math.PI * 2);
    videoOverlayCtx.fillStyle = "#facc15";
    videoOverlayCtx.fill();
    videoOverlayCtx.strokeStyle = "#ffffff";
    videoOverlayCtx.lineWidth = 1.5;
    videoOverlayCtx.stroke();
  }
}

// Synchronized 60 FPS Radar + Video Box Overlay Loop
function startRadarPlayback() {
  if (radarAnimFrame) cancelAnimationFrame(radarAnimFrame);
  function loop() {
    if (!videoPlayer.paused && !videoPlayer.ended) {
      const cur = videoPlayer.currentTime;
      renderRadar(cur, activeHighlightId);
      renderVideoOverlay(cur);
      radarAnimFrame = requestAnimationFrame(loop);
    }
  }
  radarAnimFrame = requestAnimationFrame(loop);
}

if (btnAiLiveSync) {
  btnAiLiveSync.addEventListener("click", () => {
    aiLiveSync = !aiLiveSync;
    btnAiLiveSync.classList.toggle("active-sync", aiLiveSync);
    if (!aiLiveSync && waitingForAiHorizon) {
      waitingForAiHorizon = false;
      videoPlayer.play();
    }
  });
}

function updateHorizonBar() {
  const dur = videoPlayer.duration || (currentVideoTotalFrames / Math.max(currentVideoFps, 1.0)) || 0;
  if (lblHorizonBadge) {
    lblHorizonBadge.style.display = analyzedHorizonS > 0 || isJobRunning ? "inline-block" : "none";
    lblHorizonBadge.textContent = `AI: ${analyzedHorizonS.toFixed(1)}s`;
  }
  if (transportHorizonFill && dur > 0) {
    const pct = Math.min(100, Math.max(0, (analyzedHorizonS / dur) * 100));
    transportHorizonFill.style.width = `${pct.toFixed(1)}%`;
  }
}

async function hydrateOverlayWindow(targetTime) {
  if (!currentJobId || windowFetchInFlight || analyzedHorizonS <= 0) return;
  if (targetTime > analyzedHorizonS + 0.5) return;
  windowFetchInFlight = true;
  try {
    const t0 = Math.max(0, targetTime - 25);
    const t1 = targetTime + 60;
    const res = await fetch(`${backendUrl}/api/jobs/${currentJobId}/window?t0=${t0}&t1=${t1}`);
    if (!res.ok) return;
    const data = await res.json();
    if (data.overlays && data.overlays.length > 0) {
      frameOverlays = data.overlays;
      const cur = videoPlayer.currentTime || 0;
      renderVideoOverlay(cur);
    }
  } catch (_) {
  } finally {
    windowFetchInFlight = false;
  }
}

// Initial pitch render
drawPitch();

// Real-time video timecode display & radar animation sync
videoPlayer.addEventListener("timeupdate", () => {
  const cur = videoPlayer.currentTime;
  const dur = videoPlayer.duration || 0;
  const m = Math.floor(cur / 60);
  const s = Math.floor(cur % 60);
  const ms = Math.floor((cur % 1) * 10);
  const formattedTime = `${m.toString().padStart(2, "0")}:${s.toString().padStart(2, "0")}.${ms}`;

  videoCurrentTime.textContent = formattedTime;
  if (transportTimecode) transportTimecode.textContent = formattedTime;

  if (dur > 0 && transportSlider && !transportSlider.matches(":active")) {
    transportSlider.value = (cur / dur) * 100;
    const dm = Math.floor(dur / 60);
    const ds = Math.floor(dur % 60);
    if (transportDuration) transportDuration.textContent = `${dm.toString().padStart(2, "0")}:${ds.toString().padStart(2, "0")}`;
  }
  updateHorizonBar();

  // Keep playback smoothly paced within AI-analyzed frontier when AI Sync is active
  if (aiLiveSync && isJobRunning && analyzedHorizonS > 0 && cur >= analyzedHorizonS - 0.12 && !videoPlayer.paused) {
    waitingForAiHorizon = true;
    videoPlayer.pause();
    if (statusMessage) {
      statusMessage.textContent = `AI Live Sync · Tracking @ ${analyzedHorizonS.toFixed(1)}s...`;
    }
  }

  if (videoPlayer.paused) {
    renderRadar(cur, activeHighlightId);
    renderVideoOverlay(cur);
  }
});

videoPlayer.addEventListener("play", () => {
  if (btnTransportPlay) btnTransportPlay.textContent = "⏸";
  waitingForAiHorizon = false;
  startRadarPlayback();
});
videoPlayer.addEventListener("pause", () => {
  if (btnTransportPlay) btnTransportPlay.textContent = "▶";
  if (radarAnimFrame) cancelAnimationFrame(radarAnimFrame);
  const cur = videoPlayer.currentTime || 0;
  renderRadar(cur, activeHighlightId);
  renderVideoOverlay(cur);
});
videoPlayer.addEventListener("seeked", () => {
  const cur = videoPlayer.currentTime;
  if (frameOverlays.length > 0 && (cur < frameOverlays[0][0] - 0.5 || cur > frameOverlays[frameOverlays.length - 1][0] + 0.5)) {
    hydrateOverlayWindow(cur);
  }
  renderRadar(cur, activeHighlightId);
  renderVideoOverlay(cur);
});

// Helper: format seconds as mm:ss.d or mm:ss
function formatMatchClock(sec, showTenths = false) {
  const safe = Math.max(0, Number(sec) || 0);
  const m = Math.floor(safe / 60);
  const s = Math.floor(safe % 60);
  if (showTenths) {
    const d = Math.floor((safe % 1) * 10);
    return `${m.toString().padStart(2, "0")}:${s.toString().padStart(2, "0")}.${d}`;
  }
  return `${m.toString().padStart(2, "0")}:${s.toString().padStart(2, "0")}`;
}

// Collapsible Match Setup Sidebar Toggle
if (btnToggleSetup && mainLayout) {
  btnToggleSetup.addEventListener("click", () => {
    const collapsed = mainLayout.classList.toggle("sidebar-collapsed");
    btnToggleSetup.textContent = collapsed ? "⚙ Match Setup" : "◀ Hide Setup";
    renderRadar(videoPlayer.currentTime || 0, activeHighlightId);
    renderVideoOverlay(videoPlayer.currentTime || 0);
  });
}

// Coach Quality Presets mapped cleanly to underlying AI settings
function applyQualityPreset(mode) {
  qualityPresetBtns.forEach((b) => b.classList.toggle("active", b.getAttribute("data-quality") === mode));
  const trackerSel = document.getElementById("trackerSelect");
  if (trackerSel) trackerSel.value = "botsort";
  if (chunkSecondsSelect) chunkSecondsSelect.value = "5";

  if (mode === "pro") {
    if (samplingSelect) samplingSelect.value = "1";
    if (chkAdaptiveDet) chkAdaptiveDet.checked = false;
  } else if (mode === "balanced") {
    if (samplingSelect) samplingSelect.value = "2";
    if (chkAdaptiveDet) chkAdaptiveDet.checked = true;
  } else {
    if (samplingSelect) samplingSelect.value = "3";
    if (chkAdaptiveDet) chkAdaptiveDet.checked = true;
  }
}

qualityPresetBtns.forEach((btn) => {
  btn.addEventListener("click", () => {
    applyQualityPreset(btn.getAttribute("data-quality") || "fast");
  });
});

// Frame count / duration slider sync (coach-friendly seconds & minutes)
let isFullVideo = false;

function updateFrameLabel(val) {
  const notice = document.getElementById("wholeVideoNotice");
  const frames = parseInt(val, 10) || 0;
  if (frames === 0) {
    isFullVideo = true;
    lblFrameCount.textContent = "Full Match";
    if (notice) notice.style.display = "block";
  } else {
    isFullVideo = false;
    const approxSec = frames / Math.max(currentVideoFps, 1.0);
    if (approxSec >= 60) {
      lblFrameCount.textContent = `${formatMatchClock(approxSec)} Clip`;
    } else {
      lblFrameCount.textContent = `${Math.round(approxSec)}s Clip`;
    }
    if (notice) notice.style.display = "none";
  }
}

updateFrameLabel(frameSlider.value);

frameSlider.addEventListener("input", (e) => {
  updateFrameLabel(e.target.value);
});

// Time-based Preset Duration Buttons (10s, 30s, 1m, 2m, Full Match)
document.querySelectorAll(".preset-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const secAttr = btn.getAttribute("data-seconds");
    if (secAttr !== null) {
      const sec = parseInt(secAttr, 10) || 0;
      if (sec === 0) {
        updateFrameLabel(0);
      } else {
        let frames = Math.round(sec * Math.max(currentVideoFps, 25.0));
        if (currentVideoTotalFrames > 0) {
          frames = Math.min(frames, currentVideoTotalFrames);
        }
        if (parseInt(frameSlider.max, 10) < frames) {
          frameSlider.max = String(frames);
        }
        frameSlider.value = String(frames);
        updateFrameLabel(frames);
      }
      return;
    }
    const f = btn.getAttribute("data-frames");
    if (f !== "0") frameSlider.value = f;
    updateFrameLabel(f);
  });
});

// Probe compute hardware & resumable jobs on startup
async function initHardwareAndJobs() {
  try {
    const res = await fetch(`${backendUrl}/api/hardware`);
    if (res.ok) {
      const hw = await res.json();
      if (hw.has_cuda) {
        applyQualityPreset("pro");
      } else if (hw.has_mps || (hw.recommended_stride && hw.recommended_stride <= 2)) {
        applyQualityPreset("balanced");
      } else {
        applyQualityPreset("fast");
      }
      if (chunkSecondsSelect) chunkSecondsSelect.value = String(hw.recommended_chunk_seconds || 5);
      if (hardwareHint) {
        hardwareHint.textContent = `Compute: ${hw.device_name} · Base Stride: ${hw.recommended_stride}× + Adaptive Triggers`;
      }
    }
  } catch (_) {
    if (hardwareHint) hardwareHint.textContent = "Backend offline — start app_server.py";
  }
  await refreshResumableJobs();
  await refreshStorageStats();
}

async function refreshStorageStats() {
  if (!storageHint) return;
  try {
    const res = await fetch(`${backendUrl}/api/storage`);
    if (!res.ok) return;
    const s = await res.json();
    storageHint.textContent = `Disk: ${s.total_mb} MB (${s.jobs_count} jobs · ${s.uploads_mb} MB temp)`;
  } catch (_) {}
}

if (btnCleanStorage) {
  btnCleanStorage.addEventListener("click", async () => {
    btnCleanStorage.disabled = true;
    try {
      const fd = new FormData();
      fd.append("clear_finished", "true");
      const res = await fetch(`${backendUrl}/api/storage/cleanup`, { method: "POST", body: fd });
      if (res.ok) {
        const data = await res.json();
        const freedMb = ((data.freed_bytes || 0) / (1024 * 1024)).toFixed(1);
        if (storageHint && data.storage) {
          storageHint.textContent = `Cleaned ${freedMb} MB · Disk: ${data.storage.total_mb} MB`;
        }
        await refreshResumableJobs();
      }
    } catch (_) {
    } finally {
      btnCleanStorage.disabled = false;
    }
  });
}

window.deleteSavedJob = async function (jobId) {
  try {
    const res = await fetch(`${backendUrl}/api/jobs/${jobId}`, { method: "DELETE" });
    if (res.ok) {
      if (currentJobId === jobId) {
        currentJobId = null;
        resetIncrementalUIState();
        if (progressBox) progressBox.style.display = "none";
      }
      await refreshResumableJobs();
      await refreshStorageStats();
    }
  } catch (err) {
    alert("Failed to delete job: " + err.message);
  }
};

async function refreshResumableJobs() {
  if (!resumableJobsBox || !resumableJobsList) return;
  try {
    const res = await fetch(`${backendUrl}/api/jobs`);
    if (!res.ok) return;
    const data = await res.json();
    const resumable = (data.jobs || []).filter((j) => j.status === "paused" || j.status === "running");
    if (resumable.length === 0) {
      resumableJobsBox.style.display = "none";
      resumableJobsList.innerHTML = "";
      return;
    }
    resumableJobsBox.style.display = "block";
    resumableJobsList.innerHTML = resumable
      .slice(0, 4)
      .map(
        (j) => `
      <div class="resumable-job-item">
        <span title="${j.source_video_path || ""}">${j.source_filename || j.job_id} (${j.progress_pct || 0}%)</span>
        <div class="resumable-job-actions">
          <button type="button" class="btn-job-ctrl" onclick="resumeSavedJob('${j.job_id}')">▶ Resume</button>
          <button type="button" class="btn-job-ctrl danger" title="Delete saved job" onclick="deleteSavedJob('${j.job_id}')">🗑</button>
        </div>
      </div>`
      )
      .join("");
  } catch (_) {}
}

initHardwareAndJobs();

// Reference / Start Frame preview helpers
const refProbeVideo = document.createElement("video");
refProbeVideo.muted = true;
refProbeVideo.playsInline = true;
const refCanvas = document.createElement("canvas");

async function updateReferenceFramePreview(frameIdx) {
  const secNum = frameIdx / Math.max(currentVideoFps, 1.0);
  if (lblRefFrame) lblRefFrame.textContent = formatMatchClock(secNum, true);

  if (selectedFile && localObjectUrl) {
    refProbeVideo.currentTime = Math.min(secNum, Math.max(0, (refProbeVideo.duration || 0) - 0.05));
    return;
  }

  if (selectedLocalPath || isSample) {
    try {
      const fd = new FormData();
      if (selectedLocalPath) {
        fd.append("local_video_path", selectedLocalPath);
      } else {
        fd.append("use_sample", "true");
      }
      fd.append("frame_idx", String(frameIdx));
      const res = await fetch(`${backendUrl}/api/preview-frame`, { method: "POST", body: fd });
      if (!res.ok) return;
      const data = await res.json();
      currentVideoFps = data.fps || 25.0;
      currentVideoTotalFrames = data.total_frames || 0;
      if (refFrameSlider && currentVideoTotalFrames > 0) {
        refFrameSlider.max = String(Math.max(0, currentVideoTotalFrames - 1));
      }
      if (frameSlider && currentVideoTotalFrames > 0 && frameIdx === 0) {
        frameSlider.max = String(Math.max(300, currentVideoTotalFrames));
        if (parseInt(frameSlider.value, 10) > currentVideoTotalFrames) {
          frameSlider.value = String(currentVideoTotalFrames);
          updateFrameLabel(currentVideoTotalFrames);
        }
      }
      if (refPreviewImg && data.preview_data_url) {
        refPreviewImg.src = data.preview_data_url;
        refPreviewImg.style.display = "block";
      }
      if (refPreviewHint) {
        refPreviewHint.textContent = `Start @ ${formatMatchClock(data.timestamp_s, true)} of ${formatMatchClock(data.duration_s)}`;
      }
    } catch (_) {}
  }
}

refProbeVideo.addEventListener("loadedmetadata", () => {
  currentVideoFps = 25.0;
  const estFrames = Math.max(1, Math.floor((refProbeVideo.duration || 0) * currentVideoFps));
  currentVideoTotalFrames = estFrames;
  if (refFrameGroup) refFrameGroup.style.display = "block";
  if (refFrameSlider) {
    refFrameSlider.max = String(Math.max(0, estFrames - 1));
    refFrameSlider.value = "0";
  }
  if (frameSlider) {
    frameSlider.max = String(Math.max(300, estFrames));
    if (parseInt(frameSlider.value, 10) > estFrames) {
      frameSlider.value = String(estFrames);
      updateFrameLabel(estFrames);
    }
  }
  updateReferenceFramePreview(0);
});

refProbeVideo.addEventListener("seeked", () => {
  if (!refPreviewImg || !refProbeVideo.videoWidth) return;
  const pw = 400;
  const ph = Math.max(1, Math.round(refProbeVideo.videoHeight * (pw / refProbeVideo.videoWidth)));
  refCanvas.width = pw;
  refCanvas.height = ph;
  refCanvas.getContext("2d").drawImage(refProbeVideo, 0, 0, pw, ph);
  refPreviewImg.src = refCanvas.toDataURL("image/jpeg", 0.8);
  refPreviewImg.style.display = "block";
  if (refPreviewHint) {
    refPreviewHint.textContent = `Match Start & Team Color Reference: ${formatMatchClock(refProbeVideo.currentTime, true)}`;
  }
});

if (refFrameSlider) {
  refFrameSlider.addEventListener("input", (e) => {
    updateReferenceFramePreview(parseInt(e.target.value, 10) || 0);
  });
}

function handleLocalFileSelected(file) {
  selectedFile = file;
  selectedLocalPath = null;
  isSample = false;
  selectedFileName.textContent = `Selected: ${selectedFile.name}`;
  if (localObjectUrl) URL.revokeObjectURL(localObjectUrl);
  localObjectUrl = URL.createObjectURL(selectedFile);
  refProbeVideo.src = localObjectUrl;
  refProbeVideo.load();
}

function handleDesktopPathSelected(localPath) {
  selectedFile = null;
  selectedLocalPath = localPath;
  isSample = false;
  if (localObjectUrl) {
    URL.revokeObjectURL(localObjectUrl);
    localObjectUrl = null;
  }
  const baseName = localPath.split(/[\\/]/).pop() || localPath;
  selectedFileName.textContent = `Direct Local: ${baseName}`;
  if (refFrameGroup) refFrameGroup.style.display = "block";
  if (refFrameSlider) refFrameSlider.value = "0";
  updateReferenceFramePreview(0);
}

// Drag & drop / Tauri native zero-copy file selection handlers
dropZone.addEventListener("click", async () => {
  if (window.__TAURI__?.core?.invoke) {
    try {
      const pickedPath = await window.__TAURI__.core.invoke("pick_video_file");
      if (pickedPath) {
        handleDesktopPathSelected(pickedPath);
      }
      return;
    } catch (_) {
      // Fall back to standard file picker if native command unavailable
    }
  }
  fileInput.click();
});

if (window.__TAURI__?.webview?.getCurrentWebview) {
  try {
    window.__TAURI__.webview.getCurrentWebview().onDragDropEvent((event) => {
      if (event.payload?.type === "over") {
        dropZone.classList.add("dragover");
      } else if (event.payload?.type === "leave") {
        dropZone.classList.remove("dragover");
      } else if (event.payload?.type === "drop") {
        dropZone.classList.remove("dragover");
        const paths = event.payload.paths || [];
        if (paths.length > 0) {
          handleDesktopPathSelected(paths[0]);
        }
      }
    });
  } catch (_) {}
}

dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropZone.classList.add("dragover");
});
dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropZone.classList.remove("dragover");
  if (selectedLocalPath) return; // Handled natively by Tauri drop listener
  if (e.dataTransfer.files.length > 0) {
    handleLocalFileSelected(e.dataTransfer.files[0]);
  }
});
fileInput.addEventListener("change", (e) => {
  if (e.target.files.length > 0) {
    handleLocalFileSelected(e.target.files[0]);
  }
});

// 1-Click sample clip testing button
btnUseSample.addEventListener("click", () => {
  selectedFile = null;
  selectedLocalPath = null;
  isSample = true;
  if (localObjectUrl) {
    URL.revokeObjectURL(localObjectUrl);
    localObjectUrl = null;
  }
  selectedFileName.textContent = "Selected: Built-in Sample Match Clip";
  if (refFrameGroup) refFrameGroup.style.display = "block";
  if (refFrameSlider) refFrameSlider.value = "0";
  updateReferenceFramePreview(0);
});

function resetIncrementalUIState() {
  lastAppliedChunk = -1;
  playerTimeMap = {};
  frameOverlays = [];
  playersData = [];
  ballTrajectory = [];
  analyzedHorizonS = 0.0;
  isJobRunning = false;
  waitingForAiHorizon = false;
  autoPlayStarted = false;
  lastOverlayTs = -1.0;
  lastBallTs = -1.0;
  lastRadarTsByTid = {};
  updateHorizonBar();
  clearLock();
  const tbody = document.getElementById("playerTableBody");
  if (tbody) tbody.innerHTML = "";
  if (btnExportMp4) btnExportMp4.style.display = "none";
}

function renderPlayerTableRows() {
  const tbody = document.getElementById("playerTableBody");
  if (!tbody) return;
  tbody.innerHTML = "";

  playersData.forEach((p) => {
    const tr = document.createElement("tr");
    tr.id = `row-player-${p.id}`;
    tr.onclick = () => selectPlayer(p.id);
    if (activeHighlightId === p.id) tr.classList.add("active-player");

    let speedClass = "speed-jog";
    if (p.top_speed_kmh >= 21) speedClass = "speed-sprint";
    else if (p.top_speed_kmh >= 14.4) speedClass = "speed-run";

    const teamBadge = p.team.includes("White")
      ? `<span class="badge-team-white">White</span>`
      : `<span class="badge-team-dark" style="background:rgba(0,210,255,0.2); color:#38bdf8; border:1px solid rgba(0,210,255,0.4);">Electric Blue</span>`;

    let sprintBadges = '<span style="color:var(--text-muted); font-size:0.75rem;">None</span>';
    if (p.sprint_events && p.sprint_events.length > 0) {
      sprintBadges = p.sprint_events
        .map((s) => {
          const spd = Number(s.speed_kmh || 0).toFixed(1);
          const tSec = Number(s.time_s || 0).toFixed(2).replace(/\.?0+$/, "");
          return `<span class="sprint-pill" onclick="event.stopPropagation(); jumpToVideo(${s.time_s});" title="Click to jump video to ${tSec}s">⚡ ${spd} km/h @ ${tSec}s</span>`;
        })
        .join(" ");
    }

    const z = p.speed_zones || { walk_pct: 50, jog_pct: 30, run_pct: 15, sprint_pct: 5 };
    const zoneBar = `
      <div class="zone-bar-container" title="Walk: ${z.walk_pct}% | Jog: ${z.jog_pct}% | Run: ${z.run_pct}% | Sprint: ${z.sprint_pct}%">
        <div class="zb-walk" style="width: ${z.walk_pct}%;"></div>
        <div class="zb-jog" style="width: ${z.jog_pct}%;"></div>
        <div class="zb-run" style="width: ${z.run_pct}%;"></div>
        <div class="zb-sprint" style="width: ${z.sprint_pct}%;"></div>
      </div>
    `;

    const isLocked = activeHighlightId === p.id;
    let mergeBtnHtml = `<button class="btn-merge" title="Merge this split ID into another player" onclick="event.stopPropagation(); handleMergeClick(${p.id})">🔗 Merge</button>`;
    if (mergeSourcePlayerId === p.id) {
      mergeBtnHtml = `<button class="btn-merge source" title="Cancel merge" onclick="event.stopPropagation(); handleMergeClick(${p.id})">✕ Cancel</button>`;
    } else if (mergeSourcePlayerId !== null) {
      mergeBtnHtml = `<button class="btn-merge target" title="Merge #${mergeSourcePlayerId} into #${p.id}" onclick="event.stopPropagation(); handleMergeClick(${p.id})">📥 Into #${p.id}</button>`;
    }

    tr.innerHTML = `
      <td><span class="badge-id">#${p.id}</span></td>
      <td>${teamBadge}</td>
      <td style="font-weight:600;">${Number(p.distance_m || 0).toFixed(1)} m</td>
      <td><span class="speed-tag ${speedClass}">${Number(p.top_speed_kmh || 0).toFixed(1)} km/h</span></td>
      <td style="color:var(--text-muted);">${Number(p.avg_speed_kmh || 0).toFixed(1)} km/h</td>
      <td>${zoneBar}</td>
      <td>${sprintBadges}</td>
      <td>
        <div class="action-btn-group">
          <button class="btn-lock ${isLocked ? "locked" : ""}" id="btn-lock-${p.id}" onclick="event.stopPropagation(); lockPlayer(${p.id})">${isLocked ? "🔒 Locked" : "🎯 Lock"}</button>
          ${mergeBtnHtml}
        </div>
      </td>
    `;
    tbody.appendChild(tr);
  });
}

window.handleMergeClick = async function (playerId) {
  if (mergeSourcePlayerId === null) {
    mergeSourcePlayerId = playerId;
    renderPlayerTableRows();
    return;
  }
  if (mergeSourcePlayerId === playerId) {
    mergeSourcePlayerId = null;
    renderPlayerTableRows();
    return;
  }
  if (!currentJobId) {
    mergeSourcePlayerId = null;
    renderPlayerTableRows();
    return;
  }

  const sourceId = mergeSourcePlayerId;
  const targetId = playerId;
  mergeSourcePlayerId = null;
  try {
    const fd = new FormData();
    fd.append("source_id", String(sourceId));
    fd.append("target_id", String(targetId));
    const res = await fetch(`${backendUrl}/api/jobs/${currentJobId}/merge-players`, {
      method: "POST",
      body: fd,
    });
    const data = await res.json();
    if (!res.ok) {
      alert(data.detail || "Unable to merge players.");
      renderPlayerTableRows();
      return;
    }

    playerTimeMap = {};
    frameOverlays = [];
    lastOverlayTs = -1.0;
    lastRadarTsByTid = {};
    lastAppliedChunk = -1;
    if (activeHighlightId === sourceId) {
      activeHighlightId = targetId;
    }
    (data.chunks || []).forEach((ch) => applyChunkPayload(ch));
    drawCurrentVideoOverlay();
  } catch (err) {
    alert("Failed to merge players: " + err.message);
    renderPlayerTableRows();
  }
};

function mergeStreamDeltas(deltaOverlays, deltaPositions, deltaBall) {
  if (deltaOverlays && deltaOverlays.length > 0) {
    deltaOverlays.forEach((ov) => {
      const ts = ov[0];
      if (ts > lastOverlayTs) {
        lastOverlayTs = ts;
        frameOverlays.push(ov);
      }
    });
    if (frameOverlays.length > MAX_CLIENT_OVERLAYS) {
      frameOverlays.splice(0, frameOverlays.length - MAX_CLIENT_OVERLAYS);
    }
  }

  if (deltaPositions) {
    Object.entries(deltaPositions).forEach(([tidStr, pts]) => {
      if (!playerTimeMap[tidStr]) playerTimeMap[tidStr] = [];
      let prevT = lastRadarTsByTid[tidStr] ?? -1.0;
      pts.forEach((pt) => {
        if (pt[0] > prevT) {
          prevT = pt[0];
          playerTimeMap[tidStr].push(pt);
        }
      });
      lastRadarTsByTid[tidStr] = prevT;
    });
  }

  if (deltaBall && deltaBall.length > 0) {
    deltaBall.forEach((pt) => {
      if (pt[0] > lastBallTs) {
        lastBallTs = pt[0];
        ballTrajectory.push(pt);
      }
    });
  }
}

function updateSummaryCardsAndTable(incomingPlayers, totalTracked, processingFps) {
  incomingPlayers.forEach((p) => {
    p.time_positions = playerTimeMap[String(p.id)] || [];
  });
  playersData = incomingPlayers;

  metricsCard.style.display = "flex";
  document.getElementById("statPlayers").textContent = totalTracked;
  document.getElementById("statFps").textContent = Number(processingFps || 0).toFixed(1);

  let topMatchSprint = 0;
  let totalTeamDistanceM = 0;
  let totalSprints = 0;
  playersData.forEach((p) => {
    const tspd = Number(p.top_speed_kmh || 0);
    if (tspd > topMatchSprint) topMatchSprint = tspd;
    totalTeamDistanceM += Number(p.distance_m || 0);
    totalSprints += Number(p.sprint_count || 0);
  });
  document.getElementById("statTopSprint").textContent = `${topMatchSprint.toFixed(1)} km/h`;
  document.getElementById("statTotalDist").textContent = `${(totalTeamDistanceM / 1000).toFixed(2)} km`;
  document.getElementById("statSprintCount").textContent = totalSprints;

  renderPlayerTableRows();
  if (activeHighlightId !== null) {
    const sel = playersData.find((p) => p.id === activeHighlightId);
    if (sel) updateSpotlight(sel);
  }
  if (btnExportMp4 && playersData.length > 0) btnExportMp4.style.display = "inline-block";
}

function applyFrameBatch(batch) {
  if (!batch) return;
  mergeStreamDeltas(batch.delta_overlays, batch.delta_time_positions, batch.delta_ball);

  analyzedHorizonS = Math.max(analyzedHorizonS, batch.horizon_s || 0);
  updateHorizonBar();

  if (progressBarFill) progressBarFill.style.width = `${batch.progress_pct || 0}%`;
  const durS = videoPlayer.duration || currentVideoTotalFrames / Math.max(currentVideoFps, 1.0) || 0;
  if (chunkProgressText) {
    const durLabel = durS > 0 ? ` / ${formatMatchClock(durS)}` : "";
    chunkProgressText.textContent = `Analyzed ${formatMatchClock(analyzedHorizonS)}${durLabel} · ${batch.progress_pct || 0}%`;
  }
  if (statusMessage) {
    statusMessage.textContent = `🟢 Analyzing Match Live (${batch.processing_fps || 0} FPS)`;
  }

  // Ensure new trajectory points attach cleanly to existing playersData for 60 FPS radar
  playersData.forEach((p) => {
    p.time_positions = playerTimeMap[String(p.id)] || [];
  });

  // Start playback smoothly once AI horizon has buffered initial frames, or resume if paused at frontier
  if (aiLiveSync && videoPlayer && videoPlayer.src) {
    if (!autoPlayStarted && analyzedHorizonS >= (videoPlayer.currentTime || 0) + 0.35) {
      autoPlayStarted = true;
      videoPlayer.play().catch(() => {});
    } else if (waitingForAiHorizon && analyzedHorizonS >= (videoPlayer.currentTime || 0) + 0.4) {
      waitingForAiHorizon = false;
      videoPlayer.play().catch(() => {});
    }
  }

  const curT = videoPlayer.currentTime || 0;
  renderRadar(curT, activeHighlightId);
  renderVideoOverlay(curT);
}

function applyMetricsUpdate(metrics) {
  if (!metrics) return;
  analyzedHorizonS = Math.max(analyzedHorizonS, metrics.horizon_s || 0);
  updateHorizonBar();
  updateSummaryCardsAndTable(metrics.players || [], metrics.total_players_tracked || 0, metrics.processing_fps || 0);
  const curT = videoPlayer.currentTime || 0;
  renderRadar(curT, activeHighlightId);
  renderVideoOverlay(curT);
}

function applyChunkPayload(chunk) {
  if (!chunk || typeof chunk.chunk_index !== "number") return;
  if (chunk.chunk_index <= lastAppliedChunk) return;
  lastAppliedChunk = chunk.chunk_index;

  // Catch up any deltas missed before SSE attached (deduplicated by timestamp)
  mergeStreamDeltas(chunk.delta_overlays, chunk.delta_time_positions, chunk.delta_ball);
  analyzedHorizonS = Math.max(analyzedHorizonS, chunk.horizon_s || chunk.chunk_end_s || 0);
  updateHorizonBar();

  if (progressBarFill) progressBarFill.style.width = `${chunk.progress_pct || 0}%`;
  if (chunkProgressText) {
    chunkProgressText.textContent = `Auto-saved @ ${formatMatchClock(chunk.chunk_end_s || analyzedHorizonS)} · ${chunk.progress_pct}%`;
  }
  updateSummaryCardsAndTable(chunk.players || [], chunk.total_players_tracked || 0, chunk.processing_fps || 0);

  const curT = videoPlayer.currentTime || chunk.chunk_start_s || 0;
  renderRadar(curT, activeHighlightId);
  renderVideoOverlay(curT);
}

function stopStreamTimer() {
  if (timerInterval) {
    clearInterval(timerInterval);
    timerInterval = null;
  }
}

function connectJobStream(jobId, afterChunk = -1) {
  if (activeEventSource) {
    activeEventSource.close();
    activeEventSource = null;
  }
  currentJobId = jobId;
  isJobRunning = true;

  const url = `${backendUrl}/api/jobs/${jobId}/events?after_chunk=${afterChunk}`;
  const es = new EventSource(url);
  activeEventSource = es;

  es.addEventListener("frame_batch", (e) => {
    const batch = JSON.parse(e.data);
    applyFrameBatch(batch);
  });

  es.addEventListener("metrics_update", (e) => {
    const metrics = JSON.parse(e.data);
    applyMetricsUpdate(metrics);
  });

  es.addEventListener("chunk_completed", (e) => {
    const chunk = JSON.parse(e.data);
    applyChunkPayload(chunk);
  });

  es.addEventListener("reference_calibrated", (e) => {
    const info = JSON.parse(e.data);
    const cal = info.calibration || {};
    if (statusMessage && cal.seeded) {
      statusMessage.textContent = `Team colors calibrated (${cal.players_detected} players) · Streaming live frames...`;
    }
  });

  es.addEventListener("job_paused", (e) => {
    const data = JSON.parse(e.data);
    isJobRunning = false;
    waitingForAiHorizon = false;
    stopStreamTimer();
    btnAnalyze.disabled = false;
    if (btnPauseJob) btnPauseJob.style.display = "none";
    if (btnResumeJob) btnResumeJob.style.display = "inline-block";
    if (statusMessage) statusMessage.textContent = data.manifest?.status_detail || "Paused at checkpoint";
    es.close();
    activeEventSource = null;
    refreshResumableJobs();
  });

  es.addEventListener("job_completed", () => {
    isJobRunning = false;
    stopStreamTimer();
    btnAnalyze.disabled = false;
    if (progressBarFill) progressBarFill.style.width = "100%";
    if (btnPauseJob) btnPauseJob.style.display = "none";
    if (btnResumeJob) btnResumeJob.style.display = "none";
    if (btnCancelJob) btnCancelJob.style.display = "none";
    if (statusMessage) statusMessage.textContent = "✅ Full continuous analysis complete!";
    if (waitingForAiHorizon && videoPlayer) {
      waitingForAiHorizon = false;
      videoPlayer.play().catch(() => {});
    }
    es.close();
    activeEventSource = null;
    refreshResumableJobs();
  });

  es.addEventListener("job_cancelled", () => {
    isJobRunning = false;
    waitingForAiHorizon = false;
    stopStreamTimer();
    btnAnalyze.disabled = false;
    if (statusMessage) statusMessage.textContent = "Analysis stopped.";
    es.close();
    activeEventSource = null;
    refreshResumableJobs();
  });

  es.addEventListener("job_error", (e) => {
    const data = JSON.parse(e.data);
    isJobRunning = false;
    waitingForAiHorizon = false;
    stopStreamTimer();
    btnAnalyze.disabled = false;
    if (statusMessage) statusMessage.textContent = `Error: ${data.error || "Processing failed"}`;
    es.close();
    activeEventSource = null;
  });

  es.onerror = () => {
    // Allow automatic reconnect while running; stop only if closed explicitly
  };
}

function attachVideoPlayerSource(srcUrl, startFrame = 0) {
  playerEmptyState.style.display = "none";
  videoPlayer.style.display = "block";
  if (videoOverlayCanvas) videoOverlayCanvas.style.display = "block";
  videoPlayer.src = srcUrl;
  videoPlayer.load();
  const startSec = startFrame / Math.max(currentVideoFps, 1.0);
  videoPlayer.addEventListener(
    "loadedmetadata",
    () => {
      if (startSec > 0 && startSec < (videoPlayer.duration || 0)) {
        videoPlayer.currentTime = startSec;
      }
      renderRadar(videoPlayer.currentTime || 0, activeHighlightId);
      renderVideoOverlay(videoPlayer.currentTime || 0);
    },
    { once: true }
  );
}

// Main Analyze & Track button click handler (Incremental Streaming)
btnAnalyze.addEventListener("click", async () => {
  if (!selectedFile && !selectedLocalPath && !isSample) {
    alert("Please choose a video or click 'Use Sample Match Clip' first!");
    return;
  }

  resetIncrementalUIState();
  btnAnalyze.disabled = true;
  progressBox.style.display = "block";
  if (progressBarFill) progressBarFill.style.width = "2%";
  if (chunkProgressText) chunkProgressText.textContent = "Initializing Chunk #1...";
  if (btnPauseJob) btnPauseJob.style.display = "inline-block";
  if (btnResumeJob) btnResumeJob.style.display = "none";
  if (btnCancelJob) btnCancelJob.style.display = "inline-block";
  statusMessage.textContent = "Calibrating reference frame & starting Chunk #1...";

  let seconds = 0;
  statusTimer.textContent = "0s";
  stopStreamTimer();
  timerInterval = setInterval(() => {
    seconds++;
    statusTimer.textContent = `${seconds}s`;
  }, 1000);

  const startFrame = refFrameSlider ? parseInt(refFrameSlider.value, 10) || 0 : 0;

  // Instant video playback right at t=0 without waiting for server encode!
  if (selectedFile && localObjectUrl) {
    attachVideoPlayerSource(localObjectUrl, startFrame);
  }

  const formData = new FormData();
  if (selectedLocalPath) {
    formData.append("local_video_path", selectedLocalPath);
    formData.append("use_sample", "false");
  } else if (selectedFile) {
    formData.append("file", selectedFile);
    formData.append("use_sample", "false");
  } else {
    formData.append("use_sample", "true");
  }
  formData.append("tracker_type", document.getElementById("trackerSelect").value);
  formData.append("chunk_seconds", chunkSecondsSelect ? chunkSecondsSelect.value : "5");
  formData.append("sampling_stride", samplingSelect ? samplingSelect.value : "2");
  formData.append("adaptive_detection", chkAdaptiveDet ? (chkAdaptiveDet.checked ? "true" : "false") : "true");
  formData.append("start_frame", String(startFrame));
  formData.append("max_frames", isFullVideo ? "0" : frameSlider.value);
  const targetId = document.getElementById("txtTargetId").value;
  if (targetId) {
    formData.append("target_player_id", targetId);
  }

  try {
    const response = await fetch(`${backendUrl}/api/jobs`, {
      method: "POST",
      body: formData,
    });
    const data = await response.json();
    if (response.ok && data.status === "started" && data.job) {
      if ((isSample || selectedLocalPath) && data.job.source_video_url) {
        attachVideoPlayerSource(`${backendUrl}${data.job.source_video_url}`, startFrame);
      }
      connectJobStream(data.job.job_id, -1);
      refreshStorageStats();
    } else {
      stopStreamTimer();
      progressBox.style.display = "none";
      btnAnalyze.disabled = false;
      alert(data.detail || "Unable to start tracking job.");
    }
  } catch (err) {
    stopStreamTimer();
    progressBox.style.display = "none";
    btnAnalyze.disabled = false;
    alert("Failed to connect to backend server: " + err.message);
  }
});

// Job Control Handlers (Pause / Resume / Cancel / Export)
if (btnPauseJob) {
  btnPauseJob.addEventListener("click", async () => {
    if (!currentJobId) return;
    if (statusMessage) statusMessage.textContent = "Saving checkpoint after current chunk...";
    await fetch(`${backendUrl}/api/jobs/${currentJobId}/pause`, { method: "POST" });
  });
}

if (btnResumeJob) {
  btnResumeJob.addEventListener("click", async () => {
    if (!currentJobId) return;
    await resumeSavedJob(currentJobId);
  });
}

if (btnCancelJob) {
  btnCancelJob.addEventListener("click", async () => {
    if (!currentJobId) return;
    await fetch(`${backendUrl}/api/jobs/${currentJobId}/cancel`, { method: "POST" });
  });
}

if (btnExportMp4) {
  btnExportMp4.addEventListener("click", async () => {
    if (!currentJobId) return;
    btnExportMp4.disabled = true;
    btnExportMp4.textContent = "⏳ Exporting...";
    try {
      const res = await fetch(`${backendUrl}/api/jobs/${currentJobId}/export-video`, { method: "POST" });
      const data = await res.json();
      if (data.status === "ok" && data.export_video_url) {
        const a = document.createElement("a");
        a.href = `${backendUrl}${data.export_video_url}`;
        a.download = `${currentJobId}_annotated.mp4`;
        a.click();
      } else {
        alert(data.detail || "Export failed.");
      }
    } catch (err) {
      alert("Export error: " + err.message);
    } finally {
      btnExportMp4.disabled = false;
      btnExportMp4.textContent = "⬇ MP4";
    }
  });
}

window.resumeSavedJob = async function (jobId) {
  try {
    const res = await fetch(`${backendUrl}/api/jobs/${jobId}`);
    if (!res.ok) return;
    const data = await res.json();
    const manifest = data.manifest;
    const chunks = data.chunks || [];

    resetIncrementalUIState();
    currentJobId = jobId;
    currentVideoFps = manifest.fps || 25.0;
    if (manifest.source_video_url) {
      attachVideoPlayerSource(`${backendUrl}${manifest.source_video_url}`, manifest.start_frame || 0);
    }

    chunks.forEach((ch) => applyChunkPayload(ch));

    progressBox.style.display = "block";
    btnAnalyze.disabled = true;
    if (btnPauseJob) btnPauseJob.style.display = "inline-block";
    if (btnResumeJob) btnResumeJob.style.display = "none";
    if (btnCancelJob) btnCancelJob.style.display = "inline-block";
    if (statusMessage) statusMessage.textContent = `Resuming from Chunk #${lastAppliedChunk + 2}...`;

    const resumeRes = await fetch(`${backendUrl}/api/jobs/${jobId}/resume`, { method: "POST" });
    if (!resumeRes.ok) {
      const errBody = await resumeRes.json().catch(() => ({}));
      progressBox.style.display = "none";
      btnAnalyze.disabled = false;
      alert(errBody.detail || "Unable to resume job.");
      return;
    }
    connectJobStream(jobId, lastAppliedChunk);
  } catch (err) {
    alert("Failed to resume job: " + err.message);
  }
};

// Interactive Mouse Hover Tooltip on 2D tactical radar pitch pucks
pitchCanvas.addEventListener("mousemove", (e) => {
  if (!playersData || playersData.length === 0) return;
  const rect = pitchCanvas.getBoundingClientRect();
  const scaleX = pitchCanvas.width / rect.width;
  const scaleY = pitchCanvas.height / rect.height;
  const mouseX = (e.clientX - rect.left) * scaleX;
  const mouseY = (e.clientY - rect.top) * scaleY;

  const w = pitchCanvas.width;
  const h = pitchCanvas.height;
  const scale = w / 1050;
  const pad = 24 * scale;
  const pitchW = w - pad * 2;
  const pitchH = h - pad * 2;
  const curT = videoPlayer.currentTime || 0;

  let foundPlayer = null;
  const hitTolerance = 20 * scale;

  for (let p of playersData) {
    const pos = getPlayerPositionAt(p, curT);
    if (!pos) continue;
    const px = pad + pos[0] * pitchW;
    const py = pad + pos[1] * pitchH;
    if (Math.hypot(mouseX - px, mouseY - py) < hitTolerance) {
      foundPlayer = { player: p, x: e.clientX, y: e.clientY };
      break;
    }
  }

  if (foundPlayer) {
    const p = foundPlayer.player;
    hoveredPlayerId = p.id;
    const isWhite = p.team.includes("White");
    const teamColor = isWhite ? "#ffffff" : "#00d2ff";
    const teamName = isWhite ? "Team White" : "Electric Blue";

    tacticalTooltip.style.display = "block";
    const containerRect = document.getElementById("radarContainer").getBoundingClientRect();
    tacticalTooltip.style.left = `${foundPlayer.x - containerRect.left}px`;
    tacticalTooltip.style.top = `${foundPlayer.y - containerRect.top}px`;
    tacticalTooltip.innerHTML = `
      <div style="font-weight:700; color:${teamColor}; font-size:0.78rem;">
        👤 Player #${p.id} <span style="font-size:0.68rem; font-weight:normal; opacity:0.8;">(${teamName})</span>
      </div>
      <div style="color:#e2e8f0; margin-top:3px; display:flex; gap:0.5rem;">
        <span>⚡ Top: <b>${p.top_speed_kmh} km/h</b></span>
        <span>Avg: <b>${p.avg_speed_kmh} km/h</b></span>
      </div>
      <div style="color:#94a3b8; font-size:0.68rem; margin-top:2px;">
        📏 Distance: <b>${p.distance_m} m</b> · Sprints: <b>${p.sprint_count}</b>
      </div>
    `;
    renderRadar(curT, activeHighlightId);
  } else if (hoveredPlayerId !== null) {
    hoveredPlayerId = null;
    tacticalTooltip.style.display = "none";
    renderRadar(curT, activeHighlightId);
  }
});

pitchCanvas.addEventListener("mouseleave", () => {
  if (hoveredPlayerId !== null) {
    hoveredPlayerId = null;
    tacticalTooltip.style.display = "none";
    renderRadar(videoPlayer.currentTime || 0, activeHighlightId);
  }
});

// Interactive Click on 2D tactical radar pitch pucks
pitchCanvas.addEventListener("click", (e) => {
  if (!playersData || playersData.length === 0) return;
  const rect = pitchCanvas.getBoundingClientRect();
  const scaleX = pitchCanvas.width / rect.width;
  const scaleY = pitchCanvas.height / rect.height;
  const clickX = (e.clientX - rect.left) * scaleX;
  const clickY = (e.clientY - rect.top) * scaleY;

  const w = pitchCanvas.width;
  const h = pitchCanvas.height;
  const scale = w / 1050;
  const pad = 24 * scale;
  const pitchW = w - pad * 2;
  const pitchH = h - pad * 2;
  const curT = videoPlayer.currentTime || 0;

  let clickedId = null;
  let minDist = 24 * scale;

  playersData.forEach((p) => {
    const pos = getPlayerPositionAt(p, curT);
    if (!pos) return;
    const px = pad + pos[0] * pitchW;
    const py = pad + pos[1] * pitchH;
    const dist = Math.hypot(clickX - px, clickY - py);
    if (dist < minDist) {
      minDist = dist;
      clickedId = p.id;
    }
  });

  if (clickedId !== null) {
    selectPlayer(clickedId);
  }
});

// Update Player Spotlight Card in Match Intelligence
function updateSpotlight(player) {
  const card = document.getElementById("playerSpotlightCard");
  if (!card) return;

  if (!player) {
    card.style.display = "none";
    return;
  }

  const isWhite = player.team.includes("White");
  document.getElementById("spotlightId").textContent = `#${player.id}`;

  const teamEl = document.getElementById("spotlightTeam");
  teamEl.textContent = isWhite ? "Team White" : "Electric Blue";
  teamEl.style.background = isWhite ? "#ffffff" : "rgba(0, 210, 255, 0.2)";
  teamEl.style.color = isWhite ? "#0f172a" : "#38bdf8";
  teamEl.style.border = isWhite ? "1px solid #ffffff" : "1px solid rgba(0, 210, 255, 0.4)";

  document.getElementById("spotlightDistance").textContent = `${Number(player.distance_m || 0).toFixed(1)} m`;
  document.getElementById("spotlightTopSpeed").textContent = `${Number(player.top_speed_kmh || 0).toFixed(1)} km/h`;
  document.getElementById("spotlightAvgSpeed").textContent = `${Number(player.avg_speed_kmh || 0).toFixed(1)} km/h`;
  document.getElementById("spotlightSprintsCount").textContent =
    player.sprint_count || (player.sprint_events ? player.sprint_events.length : 0);

  // Speed zone bar
  const z = player.speed_zones || { walk_pct: 50, jog_pct: 30, run_pct: 15, sprint_pct: 5 };
  const zonesContainer = document.getElementById("spotlightZonesContainer");
  zonesContainer.innerHTML = `
    <span style="font-size:0.72rem; color:#94a3b8; font-weight:600;">Speed Zones:</span>
    <div class="zone-bar-container" style="width: 140px; height: 10px;" title="Walk: ${z.walk_pct}% | Jog: ${z.jog_pct}% | Run: ${z.run_pct}% | Sprint: ${z.sprint_pct}%">
      <div class="zb-walk" style="width: ${z.walk_pct}%;"></div>
      <div class="zb-jog" style="width: ${z.jog_pct}%;"></div>
      <div class="zb-run" style="width: ${z.run_pct}%;"></div>
      <div class="zb-sprint" style="width: ${z.sprint_pct}%;"></div>
    </div>
  `;

  // Sprints pills
  const sprintsContainer = document.getElementById("spotlightSprintsList");
  if (player.sprint_events && player.sprint_events.length > 0) {
    sprintsContainer.innerHTML = `
      <span style="font-size:0.72rem; color:#94a3b8; font-weight:600;">Sprints:</span>
      ${player.sprint_events
        .map(
          (s) => `
        <span class="sprint-pill" onclick="event.stopPropagation(); jumpToVideo(${s.time_s});" title="Click to jump video to ${s.time_s}s">
          ⚡ ${s.speed_kmh} km/h @ ${s.time_s}s
        </span>
      `
        )
        .join(" ")}
    `;
  } else {
    sprintsContainer.innerHTML = `<span style="font-size:0.72rem; color:#64748b;">No high-intensity sprints recorded</span>`;
  }

  card.style.display = "block";
}

// Clear Lock (Returns to full-team overview)
window.clearLock = function () {
  activeHighlightId = null;
  if (radarSelectedLabel) radarSelectedLabel.textContent = "";
  document.querySelectorAll("tbody tr").forEach((r) => r.classList.remove("active-player"));
  document.querySelectorAll(".btn-lock").forEach((btn) => {
    btn.classList.remove("locked");
    btn.innerHTML = "🎯 Lock";
  });
  updateSpotlight(null);
  const cur = videoPlayer.currentTime || 0;
  renderRadar(cur, null);
  renderVideoOverlay(cur);
};

// Unified Instant Player Lock (0.0s delay, client-side in-memory)
window.lockPlayer = function (id) {
  if (activeHighlightId === id) {
    clearLock();
  } else {
    activeHighlightId = id;
    if (radarSelectedLabel) radarSelectedLabel.textContent = `🎯 Player #${id} Locked (Full Path Active)`;

    // Highlight active row in leaderboard table
    document.querySelectorAll("tbody tr").forEach((r) => r.classList.remove("active-player"));
    const activeRow = document.getElementById(`row-player-${id}`);
    if (activeRow) {
      activeRow.classList.add("active-player");
      activeRow.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }

    // Update Lock Buttons in table
    document.querySelectorAll(".btn-lock").forEach((btn) => {
      btn.classList.remove("locked");
      btn.innerHTML = "🎯 Lock";
    });
    const activeBtn = document.getElementById(`btn-lock-${id}`);
    if (activeBtn) {
      activeBtn.classList.add("locked");
      activeBtn.innerHTML = "🔒 Locked";
    }

    // Update Spotlight Card
    const selPlayer = playersData.find((p) => p.id === id);
    updateSpotlight(selPlayer);

    // Immediately re-render pitch radar & video overlay with golden lock target ring
    const cur = videoPlayer.currentTime || 0;
    renderRadar(cur, activeHighlightId);
    renderVideoOverlay(cur);
  }
};

// Alias selectPlayer to lockPlayer for uniform interactive clicks
window.selectPlayer = function (id) {
  lockPlayer(id);
};

// Jump HTML5 video directly to sprint timestamp
window.jumpToVideo = function (timestampSeconds) {
  if (videoPlayer) {
    videoPlayer.currentTime = Math.max(0, timestampSeconds - 0.5);
    videoPlayer.play();
  }
};
