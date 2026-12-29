import {
  FilesetResolver,
  PoseLandmarker,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";

// ---------------------------------------------------------------------------
// Configuration (matches tuned huss_detector.py)
// ---------------------------------------------------------------------------
const MIN_SPEED = 2.6;          // Full dab threshold (shoulders/s)
const HALF_MIN_SPEED = 1.6;     // Half dab sweep threshold
const HISTORY_WINDOW = 0.35;    // Seconds
const SWEEP_WINDOW = 0.28;      // Seconds
const SWITCH_COOLDOWN = 0.10;   // Opposite arm cooldown (snappy!)
const SAME_SIDE_COOLDOWN = 0.35;// Same arm repeat cooldown
const SMOOTH_ALPHA = 0.78;      // Light EMA smoothing
const POP_DURATION = 1.0;       // Seconds
const MAX_SPEED_SCALE = 8.0;

const LEFT_COLOR = "#41ffb9";   // Mint
const RIGHT_COLOR = "#d2a6ff";  // Lavender
const HUSS_COLORS = ["#41ffb9", "#d2a6ff", "#50d2ff", "#ff8c78", "#ffff82"];

const SOUND_URLS = ["sounds/huss_1.wav", "sounds/huss_2.wav"];

// DOM elements
const video = document.getElementById("webcam");
const canvas = document.getElementById("overlay");
const ctx = canvas.getContext("2d");
const statsText = document.getElementById("statsText");
const fpsBadge = document.getElementById("fpsBadge");
const speedValue = document.getElementById("speedValue");
const speedFill = document.getElementById("speedFill");
const statusText = document.getElementById("statusText");
const toggleBtn = document.getElementById("toggleBtn");
const soundBtn = document.getElementById("soundBtn");
const resetBtn = document.getElementById("resetBtn");
const startOverlay = document.getElementById("startOverlay");
const overlayStartBtn = document.getElementById("overlayStartBtn");
const loadingMsg = document.getElementById("loadingMsg");

// ---------------------------------------------------------------------------
// Web Audio API player (ultra low-latency, allows rapid overlapping plays)
// ---------------------------------------------------------------------------
class SoundPlayer {
  constructor() {
    this.ctx = null;
    this.buffers = [];
    this.enabled = true;
  }

  async init() {
    if (!this.ctx) {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      this.ctx = new AudioCtx();
    }
    if (this.ctx.state === "suspended") {
      await this.ctx.resume();
    }
    if (this.buffers.length === 0) {
      this.buffers = await Promise.all(
        SOUND_URLS.map(async (url) => {
          const res = await fetch(url);
          const arr = await res.arrayBuffer();
          return this.ctx.decodeAudioData(arr);
        })
      );
    }
  }

  play(index) {
    if (!this.enabled || !this.ctx || this.buffers.length === 0) return;
    if (this.ctx.state === "suspended") {
      this.ctx.resume().catch(() => {});
    }
    const buf = this.buffers[index % this.buffers.length];
    const src = this.ctx.createBufferSource();
    src.buffer = buf;
    src.connect(this.ctx.destination);
    src.start(0);
  }
}

// ---------------------------------------------------------------------------
// Math & Motion Tracker (ported from huss_detector.py)
// ---------------------------------------------------------------------------
const norm2 = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);

function angleDeg(a, b, c) {
  const ux = a.x - b.x;
  const uy = a.y - b.y;
  const vx = c.x - b.x;
  const vy = c.y - b.y;
  const denom = Math.hypot(ux, uy) * Math.hypot(vx, vy) + 1e-9;
  const cos = Math.max(-1, Math.min(1, (ux * vx + uy * vy) / denom));
  return (Math.acos(cos) * 180) / Math.PI;
}

function nearFace(nose, elbow, wrist) {
  const sx = wrist.x - elbow.x;
  const sy = wrist.y - elbow.y;
  const denom = sx * sx + sy * sy;
  if (denom < 1e-9) return norm2(nose, elbow);
  const t = Math.max(0, Math.min(1, ((nose.x - elbow.x) * sx + (nose.y - elbow.y) * sy) / denom));
  return Math.hypot(nose.x - (elbow.x + t * sx), nose.y - (elbow.y + t * sy));
}

function velocitiesVec(samples) {
  const out = [];
  for (let i = 1; i < samples.length; i++) {
    const a = samples[Math.max(0, i - 2)];
    const b = samples[i];
    const dt = b.t - a.t;
    if (dt >= 0.01) {
      out.push([
        [(b.wrists[0][0] - a.wrists[0][0]) / dt, (b.wrists[0][1] - a.wrists[0][1]) / dt],
        [(b.wrists[1][0] - a.wrists[1][0]) / dt, (b.wrists[1][1] - a.wrists[1][1]) / dt],
      ]);
    }
  }
  return out;
}

function velocitiesSide(samples) {
  const out = [];
  for (let i = 1; i < samples.length; i++) {
    const a = samples[Math.max(0, i - 2)];
    const b = samples[i];
    const dt = b.t - a.t;
    if (dt >= 0.01) {
      out.push([
        (b.sideways[0] - a.sideways[0]) / dt,
        (b.sideways[1] - a.sideways[1]) / dt,
      ]);
    }
  }
  return out;
}

class MotionTracker {
  constructor() {
    this.history = [];
    this.smoothed = null;
    this.smoothedSpeed = 0;
    this.lastTrigger = -10;
    this.lastTriggerSide = null;
    this.bestSpeed = 0;
    this.dabCount = 0;
    this.halfCount = 0;
  }

  reset() {
    this.bestSpeed = 0;
    this.dabCount = 0;
    this.halfCount = 0;
    this.lastTriggerSide = null;
  }

  smooth(points) {
    if (!points) {
      this.smoothed = null;
      return null;
    }
    if (!this.smoothed) {
      this.smoothed = points.map((p) => ({ x: p.x, y: p.y, v: p.visibility ?? 1 }));
    } else {
      for (let i = 0; i < points.length; i++) {
        this.smoothed[i].x = SMOOTH_ALPHA * points[i].x + (1 - SMOOTH_ALPHA) * this.smoothed[i].x;
        this.smoothed[i].y = SMOOTH_ALPHA * points[i].y + (1 - SMOOTH_ALPHA) * this.smoothed[i].y;
        this.smoothed[i].v = points[i].visibility ?? 1;
      }
    }
    return this.smoothed;
  }

  measureSpeed(points, now) {
    if (!points) {
      this.history = this.history.filter((h) => now - h.t <= 0.12);
      this.smoothedSpeed *= 0.7;
      return this.smoothedSpeed;
    }
    let minVis = 1;
    for (let i = 11; i <= 16; i++) minVis = Math.min(minVis, points[i].v);
    if (minVis < 0.35) {
      this.history = this.history.filter((h) => now - h.t <= 0.12);
      this.smoothedSpeed *= 0.7;
      return this.smoothedSpeed;
    }

    const s11 = points[11];
    const s12 = points[12];
    const sw = norm2(s11, s12);
    if (sw < 1e-4) return this.smoothedSpeed;

    const midX = (s11.x + s12.x) / 2;
    const midY = (s11.y + s12.y) / 2;
    const tlX = (s11.x - s12.x) / sw;
    const tlY = (s11.y - s12.y) / sw;

    const w15 = [(points[15].x - midX) / sw, (points[15].y - midY) / sw];
    const w16 = [(points[16].x - midX) / sw, (points[16].y - midY) / sw];
    const side15 = w15[0] * tlX + w15[1] * tlY;
    const side16 = w16[0] * tlX + w16[1] * tlY;

    this.history.push({ t: now, wrists: [w15, w16], sideways: [side15, side16] });
    this.history = this.history.filter((h) => now - h.t <= HISTORY_WINDOW);

    const vels = velocitiesVec(this.history);
    if (vels.length === 0) return this.smoothedSpeed;

    const recent = vels.slice(-3);
    let rawSpeed = 0;
    for (const v of recent) {
      rawSpeed = Math.max(rawSpeed, Math.hypot(v[0][0], v[0][1]), Math.hypot(v[1][0], v[1][1]));
    }
    this.smoothedSpeed = 0.80 * rawSpeed + 0.20 * this.smoothedSpeed;
    if (this.smoothedSpeed > this.bestSpeed) this.bestSpeed = this.smoothedSpeed;
    return this.smoothedSpeed;
  }

  isDab(p, width) {
    const nose = p[0];
    const combos = [
      [[11, 13, 15], [12, 14, 16]],
      [[12, 14, 16], [11, 13, 15]],
    ];
    for (const [st, fl] of combos) {
      const s1 = p[st[0]], e1 = p[st[1]], w1 = p[st[2]];
      const s2 = p[fl[0]], e2 = p[fl[1]], w2 = p[fl[2]];
      const armStraight = angleDeg(s1, e1, w1) >= 135 && norm2(w1, s1) >= 0.85 * width;
      const armFolded = angleDeg(s2, e2, w2) <= 115 && nearFace(nose, e2, w2) <= 0.72 * width;
      if (armStraight && armFolded) return { wristIdx: st[2], anchor: w1 };
    }
    return null;
  }

  halfDab(now) {
    const recent = this.history.filter(
      (h) => now - h.t <= SWEEP_WINDOW && h.t >= this.lastTrigger
    );
    if (recent.length < 2) return null;

    for (const [side, sign] of [["left", 1], ["right", -1]]) {
      const pos = recent.map((h) => [h.sideways[0] * sign, h.sideways[1] * sign]);
      let minIdx0 = 0, minIdx1 = 0;
      for (let i = 1; i < pos.length; i++) {
        if (pos[i][0] < pos[minIdx0][0]) minIdx0 = i;
        if (pos[i][1] < pos[minIdx1][1]) minIdx1 = i;
      }
      const last = pos[pos.length - 1];
      const dist0 = last[0] - pos[minIdx0][0];
      const dist1 = last[1] - pos[minIdx1][1];

      const sweepSamples = recent.slice(Math.min(minIdx0, minIdx1));
      if (sweepSamples.length < 2) continue;
      const vels = velocitiesSide(sweepSamples);
      if (vels.length === 0) continue;

      let max0 = -Infinity, max1 = -Infinity;
      for (const v of vels) {
        max0 = Math.max(max0, v[0] * sign);
        max1 = Math.max(max1, v[1] * sign);
      }
      const peak = Math.max(max0, max1);
      const bothMin = Math.min(max0, max1);

      if (peak >= HALF_MIN_SPEED && bothMin >= HALF_MIN_SPEED * 0.40 && Math.min(dist0, dist1) >= 0.20) {
        return { side, speed: peak };
      }
    }
    return null;
  }

  canTrigger(side, now) {
    const elapsed = now - this.lastTrigger;
    if (this.lastTriggerSide === null || side !== this.lastTriggerSide) {
      return elapsed >= SWITCH_COOLDOWN;
    }
    return elapsed >= SAME_SIDE_COOLDOWN;
  }

  update(points, now) {
    const speed = this.measureSpeed(points, now);
    if (!points) return { event: null, speed, anchor: null };

    const width = norm2(points[11], points[12]);
    if (width < 1e-4) return { event: null, speed, anchor: null };

    if (speed >= MIN_SPEED) {
      const dab = this.isDab(points, width);
      if (dab) {
        const side = dab.wristIdx === 15 ? "left" : "right";
        if (this.canTrigger(side, now)) {
          this.lastTrigger = now;
          this.lastTriggerSide = side;
          this.dabCount++;
          return { event: `dab_${side}`, side, speed, anchor: dab.anchor };
        }
      }
    }

    const half = this.halfDab(now);
    if (half && this.canTrigger(half.side, now)) {
      this.lastTrigger = now;
      this.lastTriggerSide = half.side;
      this.halfCount++;
      const anchor = half.side === "left" ? points[15] : points[16];
      return { event: `half_${half.side}`, side: half.side, speed, anchor };
    }

    return { event: null, speed, anchor: null };
  }
}

// ---------------------------------------------------------------------------
// Drawing helpers (cover-mapped & mirrored to match video CSS object-fit: cover)
// ---------------------------------------------------------------------------
function mapLandmarkToCanvas(pt, vw, vh, cw, ch) {
  const videoAspect = vw / vh;
  const canvasAspect = cw / ch;
  let drawW = cw, drawH = ch, offsetX = 0, offsetY = 0;
  if (canvasAspect > videoAspect) {
    drawH = cw / videoAspect;
    offsetY = (ch - drawH) / 2;
  } else {
    drawW = ch * videoAspect;
    offsetX = (cw - drawW) / 2;
  }
  const mirroredX = 1 - pt.x;
  return {
    x: offsetX + mirroredX * drawW,
    y: offsetY + pt.y * drawH,
    scaleW: drawW,
  };
}

function drawHands(points, vw, vh, cw, ch) {
  const sw = norm2(points[11], points[12]);
  const sample = mapLandmarkToCanvas(points[11], vw, vh, cw, ch);
  const boxHalf = Math.max(28, 0.25 * sw * sample.scaleW);

  const hands = [
    ["Left", [15, 17, 19, 21], LEFT_COLOR],
    ["Right", [16, 18, 20, 22], RIGHT_COLOR],
  ];

  for (const [label, ids, color] of hands) {
    if (points[ids[0]].v < 0.4) continue;
    let mx = 0, my = 0;
    for (const id of ids) {
      mx += points[id].x;
      my += points[id].y;
    }
    mx /= ids.length;
    my /= ids.length;

    const c = mapLandmarkToCanvas({ x: mx, y: my }, vw, vh, cw, ch);
    const x1 = c.x - boxHalf;
    const y1 = c.y - boxHalf;
    const size = boxHalf * 2;

    ctx.strokeStyle = color;
    ctx.lineWidth = 2.5;
    ctx.strokeRect(x1, y1, size, size);

    const lx = x1;
    const ly = y1 > 42 ? y1 - 32 : y1 + size + 8;
    ctx.font = "600 13px ui-monospace, monospace";
    const tw = ctx.measureText(label).width;
    ctx.fillStyle = "rgba(22, 20, 18, 0.78)";
    ctx.fillRect(lx, ly, tw + 18, 24);
    ctx.strokeStyle = color;
    ctx.lineWidth = 1;
    ctx.strokeRect(lx, ly, tw + 18, 24);
    ctx.fillStyle = "#f5f7fa";
    ctx.fillText(label, lx + 9, ly + 16);
  }
}

function drawHusses(pops, now) {
  const active = [];
  for (const pop of pops) {
    const age = now - pop.start;
    if (age >= POP_DURATION) continue;
    active.push(pop);
    const alpha = Math.min(1, (1 - age / POP_DURATION) / 0.4);
    const y = pop.y - 60 * age;
    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.font = `900 ${pop.size}px "Segoe UI", system-ui, sans-serif`;
    ctx.textAlign = "center";
    ctx.lineWidth = 8;
    ctx.strokeStyle = "rgba(15, 15, 15, 0.9)";
    ctx.strokeText("HUSS", pop.x, y);
    ctx.fillStyle = pop.color;
    ctx.fillText("HUSS", pop.x, y);
    ctx.restore();
  }
  return active;
}

// ---------------------------------------------------------------------------
// Main App State
// ---------------------------------------------------------------------------
const player = new SoundPlayer();
const tracker = new MotionTracker();
let landmarker = null;
let stream = null;
let running = false;
let rafId = null;
let pops = [];
let hussCount = 0;
let lastSide = null;
let soundIdx = 0;
let lastFrameTime = 0;
let lastTimestampMs = -1;
let fps = 0;

function updateHud(speed) {
  statsText.innerHTML =
    `DABS ${String(tracker.dabCount).padStart(2, "0")} &nbsp;/&nbsp; ` +
    `HALF ${String(tracker.halfCount).padStart(2, "0")} &nbsp;/&nbsp; ` +
    `BEST ${tracker.bestSpeed.toFixed(1)} SHOULDERS/S`;

  fpsBadge.innerHTML = `${fps.toFixed(1)} FPS &nbsp;|&nbsp; ${player.enabled ? "SFX ON" : "SFX OFF"}`;
  speedValue.textContent = `${speed.toFixed(1)} / ${MIN_SPEED.toFixed(1)}`;
  const pct = Math.min(100, (speed / MAX_SPEED_SCALE) * 100);
  speedFill.style.width = `${pct}%`;
  speedFill.style.backgroundColor =
    speed >= MIN_SPEED ? LEFT_COLOR : speed >= HALF_MIN_SPEED ? "#50d2ff" : "#9aa4b2";
}

function resizeCanvas() {
  const rect = canvas.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.max(1, Math.round(rect.width * dpr));
  canvas.height = Math.max(1, Math.round(rect.height * dpr));
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}

async function ensureModel() {
  if (landmarker) return;
  loadingMsg.textContent = "กำลังโหลดโมเดล MediaPipe...";
  const vision = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
  );
  const modelAssetPath =
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task";
  try {
    landmarker = await PoseLandmarker.createFromOptions(vision, {
      baseOptions: { modelAssetPath, delegate: "GPU" },
      runningMode: "VIDEO",
      numPoses: 1,
      minPoseDetectionConfidence: 0.5,
      minPosePresenceConfidence: 0.5,
      minTrackingConfidence: 0.5,
    });
  } catch {
    landmarker = await PoseLandmarker.createFromOptions(vision, {
      baseOptions: { modelAssetPath, delegate: "CPU" },
      runningMode: "VIDEO",
      numPoses: 1,
      minPoseDetectionConfidence: 0.5,
      minPosePresenceConfidence: 0.5,
      minTrackingConfidence: 0.5,
    });
  }
}

function loop() {
  if (!running) return;
  const nowMs = performance.now();
  const now = nowMs / 1000;
  if (lastFrameTime > 0) {
    const dt = (nowMs - lastFrameTime) / 1000;
    if (dt > 0) fps = fps * 0.85 + (1 / dt) * 0.15;
  }
  lastFrameTime = nowMs;

  const rect = canvas.getBoundingClientRect();
  const cw = rect.width;
  const ch = rect.height;
  ctx.clearRect(0, 0, cw, ch);

  if (video.readyState >= 2 && landmarker) {
    let ts = Math.round(nowMs);
    if (ts <= lastTimestampMs) ts = lastTimestampMs + 1;
    lastTimestampMs = ts;

    const result = landmarker.detectForVideo(video, ts);
    let points = null;
    if (result.landmarks && result.landmarks.length > 0) {
      points = tracker.smooth(result.landmarks[0]);
      drawHands(points, video.videoWidth, video.videoHeight, cw, ch);
    } else {
      tracker.smooth(null);
    }

    const { event, side, speed, anchor } = tracker.update(points, now);
    if (event && anchor) {
      // Alternating sound rule: 1st arm -> sound 1, other arm -> sound 2, repeat
      if (lastSide === null) {
        soundIdx = 0;
      } else if (side !== lastSide) {
        soundIdx = 1 - soundIdx;
      }
      lastSide = side;
      player.play(soundIdx);

      const pos = mapLandmarkToCanvas(anchor, video.videoWidth, video.videoHeight, cw, ch);
      pops.push({
        x: Math.max(80, Math.min(cw - 80, pos.x + (Math.random() * 180 - 90))),
        y: Math.max(80, Math.min(ch - 60, pos.y + (Math.random() * 80 - 40))),
        color: HUSS_COLORS[hussCount % HUSS_COLORS.length],
        size: Math.round(52 + Math.random() * 26),
        start: now,
      });
      hussCount++;
    }

    pops = drawHusses(pops, now);
    updateHud(speed);
  }

  rafId = requestAnimationFrame(loop);
}

async function startCamera() {
  try {
    overlayStartBtn.disabled = true;
    toggleBtn.disabled = true;
    loadingMsg.textContent = "กำลังเตรียมเสียงและกล้อง...";
    await player.init();
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } },
      audio: false,
    });
    video.srcObject = stream;
    await video.play();
    resizeCanvas();
    await ensureModel();

    running = true;
    startOverlay.classList.add("hidden");
    toggleBtn.textContent = "Stop Camera";
    statusText.innerHTML = "READY &nbsp;/&nbsp; R RESET &nbsp;/&nbsp; S SFX";
    lastFrameTime = performance.now();
    loop();
  } catch (err) {
    console.error(err);
    loadingMsg.textContent = `เปิดกล้องไม่สำเร็จ: ${err.message}`;
  } finally {
    overlayStartBtn.disabled = false;
    toggleBtn.disabled = false;
  }
}

function stopCamera() {
  running = false;
  if (rafId) cancelAnimationFrame(rafId);
  if (stream) {
    stream.getTracks().forEach((t) => t.stop());
    stream = null;
  }
  video.srcObject = null;
  toggleBtn.textContent = "Start Camera";
  statusText.innerHTML = "PAUSED &nbsp;/&nbsp; CLICK START";
}

function resetAll() {
  tracker.reset();
  pops = [];
  lastSide = null;
  soundIdx = 0;
  hussCount = 0;
  updateHud(0);
}

function toggleSound() {
  player.enabled = !player.enabled;
  soundBtn.textContent = player.enabled ? "SFX: ON" : "SFX: OFF";
}

toggleBtn.addEventListener("click", () => (running ? stopCamera() : startCamera()));
overlayStartBtn.addEventListener("click", startCamera);
soundBtn.addEventListener("click", toggleSound);
resetBtn.addEventListener("click", resetAll);
window.addEventListener("resize", resizeCanvas);
window.addEventListener("keydown", (e) => {
  if (e.key === "r" || e.key === "R") resetAll();
  if (e.key === "s" || e.key === "S") toggleSound();
});

resizeCanvas();
updateHud(0);
