"""HUSS HUSS Detector (Dab & Half-Dab Tracker).

Inspired by the Google MediaPipe + OpenCV demo video:
- Tracks both hands and body pose using MediaPipe PoseLandmarker.
- Measures wrist speed normalized to shoulder width (so moving around
  or standing closer/farther doesn't break detection).
- Detects full dabs and half dabs (fast sideways arm sweeps).
- Shows floating translucent "HUSS" popups and plays audio files if placed
  in the `sounds/` folder (`.wav` via built-in winsound on Windows).

Controls:
    Q or Esc  - Quit
    R         - Reset counters
    S         - Toggle sound on/off
"""

from __future__ import annotations

import os
from pathlib import Path
import random
import subprocess
import sys
import time
import urllib.request

import cv2
import mediapipe as mp
import numpy as np

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_full/float16/1/pose_landmarker_full.task"
)
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "pose_landmarker_full.task"
SOUNDS_DIR = BASE_DIR / "sounds"

# Speed thresholds (in shoulder widths per second)
MIN_SPEED = 2.6       # Full dab threshold
HALF_MIN_SPEED = 1.6  # Half dab (sideways sweep) threshold

# Timing (seconds)
HISTORY_WINDOW = 0.35
SWEEP_WINDOW = 0.28
SWITCH_COOLDOWN = 0.10    # Snappy cooldown when switching to the opposite arm
SAME_SIDE_COOLDOWN = 0.35 # Prevents a single swing from double-triggering
SMOOTH_ALPHA = 0.78       # Light smoothing so fast movements stay responsive
POP_DURATION = 1.0

# Visual colors (BGR)
LEFT_COLOR = (185, 255, 65)    # Mint / Cyan-green
RIGHT_COLOR = (255, 166, 210)  # Soft lavender / pink
HUSS_COLORS = [
    (185, 255, 65),   # Green-cyan
    (255, 166, 210),  # Purple-pink
    (255, 210, 80),   # Sky blue
    (120, 140, 255),  # Coral / red-orange
    (130, 255, 255),  # Yellow
]
TEXT_WHITE = (245, 247, 250)
PANEL_BG = (22, 20, 18)


# ---------------------------------------------------------------------------
# Audio helpers (Windows-friendly, falls back silently if no files exist)
# ---------------------------------------------------------------------------
def load_sound_files() -> list[Path]:
    if not SOUNDS_DIR.exists():
        return []
    exts = {".wav"} if sys.platform == "win32" else {".wav", ".mp3"}
    files = [
        p for p in sorted(SOUNDS_DIR.iterdir())
        if p.is_file() and p.suffix.lower() in exts
    ]
    return files


class SoundPlayer:
    def __init__(self, files: list[Path]) -> None:
        self.files = files
        self.enabled = True

    def play(self, index: int) -> None:
        if not self.enabled or not self.files:
            return
        sound_file = self.files[index % len(self.files)]
        try:
            if sys.platform == "win32" and sound_file.suffix.lower() == ".wav":
                import winsound

                winsound.PlaySound(
                    str(sound_file),
                    winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT,
                )
            elif sys.platform == "darwin":
                subprocess.Popen(
                    ["afplay", str(sound_file)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            elif sys.platform.startswith("linux"):
                subprocess.Popen(
                    ["aplay", str(sound_file)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
        except Exception:
            # Never interrupt video playback on audio errors
            pass


# ---------------------------------------------------------------------------
# Pose model loading
# ---------------------------------------------------------------------------
def load_pose_landmarker() -> mp.tasks.vision.PoseLandmarker:
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not MODEL_PATH.exists():
        print(f"Downloading pose model to {MODEL_PATH} ...")
        data = urllib.request.urlopen(MODEL_URL, timeout=60).read()
        MODEL_PATH.write_bytes(data)
        print("Download complete.")

    model_bytes = MODEL_PATH.read_bytes()
    vision = mp.tasks.vision
    options = vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=model_bytes),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.PoseLandmarker.create_from_options(options)


# ---------------------------------------------------------------------------
# Geometry & motion math
# ---------------------------------------------------------------------------
def angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Angle at point b in degrees (180 = straight)."""
    u = a - b
    v = c - b
    denom = float(np.linalg.norm(u) * np.linalg.norm(v)) + 1e-9
    cos_val = float(np.dot(u, v)) / denom
    return float(np.degrees(np.arccos(np.clip(cos_val, -1.0, 1.0))))


def near_face(nose: np.ndarray, elbow: np.ndarray, wrist: np.ndarray) -> float:
    """Closest distance from the nose to the forearm segment."""
    seg = wrist - elbow
    denom = float(np.dot(seg, seg))
    if denom < 1e-9:
        return float(np.linalg.norm(nose - elbow))
    t = float(np.clip(np.dot(nose - elbow, seg) / denom, 0.0, 1.0))
    closest = elbow + t * seg
    return float(np.linalg.norm(nose - closest))


def velocities(samples: list[tuple], k: int) -> list[np.ndarray]:
    """Rate of change per second of sample item `k`, smoothed across up to 2 frames."""
    result: list[np.ndarray] = []
    for i in range(1, len(samples)):
        a = samples[max(0, i - 2)]
        b = samples[i]
        dt = b[0] - a[0]
        if dt >= 0.01:
            result.append((b[k] - a[k]) / dt)
    return result


class MotionTracker:
    """Tracks wrist speed relative to shoulders and detects dabs & half-dabs."""

    def __init__(self) -> None:
        self.history: list[tuple[float, np.ndarray, np.ndarray]] = []
        self.smoothed_points: np.ndarray | None = None
        self.smoothed_speed = 0.0
        self.last_trigger = -10.0
        self.last_trigger_side: str | None = None
        self.best_speed = 0.0
        self.dab_count = 0
        self.half_count = 0

    def reset_counts(self) -> None:
        self.best_speed = 0.0
        self.dab_count = 0
        self.half_count = 0
        self.last_trigger_side = None

    def smooth(self, points: np.ndarray | None) -> np.ndarray | None:
        """Apply EMA smoothing to landmark XY coordinates to suppress jitter."""
        if points is None:
            self.smoothed_points = None
            return None
        if self.smoothed_points is None:
            self.smoothed_points = points.copy()
        else:
            out = points.copy()
            out[:, :2] = (
                SMOOTH_ALPHA * points[:, :2]
                + (1.0 - SMOOTH_ALPHA) * self.smoothed_points[:, :2]
            )
            self.smoothed_points = out
        return self.smoothed_points

    def measure_speed(self, points: np.ndarray | None, now: float) -> float:
        """Fastest wrist speed in shoulder widths/s, relative to shoulders."""
        if points is None or float(np.min(points[11:17, 2])) < 0.35:
            # Keep short history briefly if only 1 frame dipped
            self.history = [h for h in self.history if now - h[0] <= 0.12]
            self.smoothed_speed *= 0.7
            return self.smoothed_speed

        p = points[:, :2]
        shoulder_width = float(np.linalg.norm(p[11] - p[12]))
        if shoulder_width < 1e-4:
            return self.smoothed_speed

        middle = (p[11] + p[12]) / 2.0
        toward_left = (p[11] - p[12]) / shoulder_width
        wrists = (p[[15, 16]] - middle) / shoulder_width
        sideways = wrists @ toward_left

        self.history.append((now, wrists, sideways))
        self.history = [h for h in self.history if now - h[0] <= HISTORY_WINDOW]

        vels = velocities(self.history, 1)
        if not vels:
            return self.smoothed_speed
        # Take the max over the latest few smoothed velocity samples
        recent_vels = vels[-3:]
        raw_speed = max(float(np.linalg.norm(v, axis=1).max()) for v in recent_vels)
        self.smoothed_speed = 0.80 * raw_speed + 0.20 * self.smoothed_speed
        if self.smoothed_speed > self.best_speed:
            self.best_speed = self.smoothed_speed
        return self.smoothed_speed

    def is_dab(self, points: np.ndarray, width: float) -> tuple[int, np.ndarray] | None:
        """One arm straight, the other folded across the face.

        Returns (straight_wrist_index, normalized_point) or None.
        """
        p = points[:, :2]
        nose = p[0]
        # (straight shoulder/elbow/wrist, folded shoulder/elbow/wrist)
        combos = (
            ((11, 13, 15), (12, 14, 16)),
            ((12, 14, 16), (11, 13, 15)),
        )
        for straight_ids, folded_ids in combos:
            s1, e1, w1 = p[straight_ids[0]], p[straight_ids[1]], p[straight_ids[2]]
            s2, e2, w2 = p[folded_ids[0]], p[folded_ids[1]], p[folded_ids[2]]

            arm_straight = (
                angle(s1, e1, w1) >= 135.0
                and float(np.linalg.norm(w1 - s1)) >= 0.85 * width
            )
            arm_folded = (
                angle(s2, e2, w2) <= 115.0
                and near_face(nose, e2, w2) <= 0.72 * width
            )
            if arm_straight and arm_folded:
                return straight_ids[2], w1
        return None

    def half_dab(self, now: float) -> tuple[str, float] | None:
        """Detect whether both wrists swept fast toward the same side."""
        recent = [
            h for h in self.history
            if now - h[0] <= SWEEP_WINDOW and h[0] >= self.last_trigger
        ]
        if len(recent) < 2:
            return None

        sideways = np.array([h[2] for h in recent])  # shape: (frames, 2)
        for side, sign in (("Left", 1.0), ("Right", -1.0)):
            # Positive values always mean further toward `side`
            position = sideways * sign
            furthest_back = position.argmin(axis=0)
            distance = position[-1] - position[furthest_back, [0, 1]]

            start_idx = int(furthest_back.min())
            sweep_samples = recent[start_idx:]
            if len(sweep_samples) < 2:
                continue
            vels = velocities(sweep_samples, 2)
            if not vels:
                continue
            # Require positive velocity toward `side` on both wrists
            moving = np.array([v * sign for v in vels])  # shape: (steps, 2)
            peak_speed = float(np.max(moving))
            both_moving_min = float(np.min(np.max(moving, axis=0)))

            # Both wrists traveled cleanly toward `side` together
            if (
                peak_speed >= HALF_MIN_SPEED
                and both_moving_min >= HALF_MIN_SPEED * 0.40
                and float(np.min(distance)) >= 0.20
            ):
                return side, peak_speed
        return None

    def _can_trigger(self, side: str, now: float) -> bool:
        elapsed = now - self.last_trigger
        if self.last_trigger_side is None or side != self.last_trigger_side:
            return elapsed >= SWITCH_COOLDOWN
        return elapsed >= SAME_SIDE_COOLDOWN

    def update(
        self, points: np.ndarray | None, now: float
    ) -> tuple[str | None, float, np.ndarray | None]:
        """Returns (event, speed, anchor_norm_xy).

        event is one of: None, "dab_left", "dab_right", "half_left", "half_right".
        """
        speed = self.measure_speed(points, now)
        if points is None:
            return None, speed, None

        p = points[:, :2]
        width = float(np.linalg.norm(p[11] - p[12]))
        if width < 1e-4:
            return None, speed, None

        if speed >= MIN_SPEED:
            dab = self.is_dab(points, width)
            if dab is not None:
                wrist_idx, wrist_xy = dab
                side = "left" if wrist_idx == 15 else "right"
                if self._can_trigger(side, now):
                    self.last_trigger = now
                    self.last_trigger_side = side
                    self.dab_count += 1
                    print(f"[DAB]  #{self.dab_count} {side}  speed={speed:.1f} shoulders/s")
                    return f"dab_{side}", speed, wrist_xy

        half = self.half_dab(now)
        if half is not None:
            side_label, sweep_speed = half
            side = side_label.lower()
            if self._can_trigger(side, now):
                self.last_trigger = now
                self.last_trigger_side = side
                self.half_count += 1
                anchor = p[15] if side == "left" else p[16]
                print(
                    f"[HALF] #{self.half_count} {side} swipe  "
                    f"speed={sweep_speed:.1f} shoulders/s"
                )
                return f"half_{side}", speed, anchor

        return None, speed, None


# ---------------------------------------------------------------------------
# Drawing helpers (dark translucent UI matching the video)
# ---------------------------------------------------------------------------
def draw_label(
    frame: np.ndarray,
    text: str,
    x: int,
    y: int,
    color: tuple[int, int, int],
    scale: float = 0.52,
    thickness: int = 1,
) -> None:
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    pad_x, pad_y = 10, 7
    w, h = tw + pad_x * 2, th + pad_y * 2
    fh, fw = frame.shape[:2]
    x1 = max(0, min(x, fw - w))
    y1 = max(0, min(y, fh - h))
    x2, y2 = x1 + w, y1 + h

    roi = frame[y1:y2, x1:x2]
    roi[:] = (roi * 0.25 + np.array(PANEL_BG, dtype=np.float32) * 0.75).astype(np.uint8)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)
    cv2.putText(
        frame,
        text,
        (x1 + pad_x, y1 + pad_y + th),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        TEXT_WHITE,
        thickness,
        cv2.LINE_AA,
    )


def draw_hands(frame: np.ndarray, points: np.ndarray) -> None:
    """Draw mirrored bounding boxes around the left and right hands."""
    fh, fw = frame.shape[:2]
    shoulder_width = float(np.linalg.norm(points[11, :2] - points[12, :2]))
    box_half = max(24, int(0.25 * shoulder_width * fw))

    hands = (
        ("Left", (15, 17, 19, 21), LEFT_COLOR),
        ("Right", (16, 18, 20, 22), RIGHT_COLOR),
    )
    for side, ids, color in hands:
        if float(points[ids[0], 2]) < 0.5:
            continue
        nx, ny = points[list(ids), :2].mean(axis=0)
        cx = int((1.0 - nx) * fw)  # mirrored to match cv2.flip
        cy = int(ny * fh)

        x1 = max(0, cx - box_half)
        y1 = max(0, cy - box_half)
        x2 = min(fw - 1, cx + box_half)
        y2 = min(fh - 1, cy + box_half)

        # Subtle corner-style border using crisp thin rectangle
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label_y = y1 - 34 if y1 > 44 else y2 + 8
        draw_label(frame, side, x1, label_y, color)


def draw_hud(
    frame: np.ndarray,
    tracker: MotionTracker,
    speed: float,
    sound_on: bool,
    has_sounds: bool,
    fps: float,
) -> None:
    fh, fw = frame.shape[:2]

    # Top-left status card
    overlay = frame.copy()
    cv2.rectangle(overlay, (14, 14), (470, 82), PANEL_BG, -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
    cv2.rectangle(frame, (14, 14), (470, 82), (70, 75, 80), 1)

    cv2.putText(
        frame,
        "DAB TRACKING",
        (26, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        LEFT_COLOR,
        1,
        cv2.LINE_AA,
    )
    stats = (
        f"DABS {tracker.dab_count:02d}  /  HALF {tracker.half_count:02d}  /  "
        f"BEST {tracker.best_speed:.1f} SHOULDERS/S"
    )
    cv2.putText(
        frame,
        stats,
        (26, 66),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        TEXT_WHITE,
        1,
        cv2.LINE_AA,
    )

    # Top-right FPS / Audio badge
    audio_txt = "SFX ON" if (sound_on and has_sounds) else ("NO WAV" if not has_sounds else "SFX OFF")
    badge = f"{fps:4.1f} FPS  |  {audio_txt}"
    draw_label(frame, badge, fw - 205, 14, (110, 115, 120), scale=0.46)

    # Bottom-left hand speed gauge
    gx, gy, gw, gh = 14, fh - 86, 340, 72
    overlay = frame.copy()
    cv2.rectangle(overlay, (gx, gy), (gx + gw, gy + gh), PANEL_BG, -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
    cv2.rectangle(frame, (gx, gy), (gx + gw, gy + gh), (70, 75, 80), 1)

    cv2.putText(
        frame,
        f"HAND SPEED  {speed:.1f} / {MIN_SPEED:.1f}",
        (gx + 12, gy + 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        TEXT_WHITE,
        1,
        cv2.LINE_AA,
    )

    bar_x, bar_y, bar_w, bar_h = gx + 12, gy + 32, gw - 24, 14
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (48, 50, 54), -1)
    max_scale = 8.0
    fill_w = int(bar_w * min(speed / max_scale, 1.0))
    if speed >= MIN_SPEED:
        bar_color = LEFT_COLOR
    elif speed >= HALF_MIN_SPEED:
        bar_color = (120, 220, 255)
    else:
        bar_color = (150, 160, 175)
    if fill_w > 0:
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), bar_color, -1)

    # Threshold ticks for half-dab and full dab
    for thresh, col in ((HALF_MIN_SPEED, (120, 220, 255)), (MIN_SPEED, LEFT_COLOR)):
        tx = bar_x + int(bar_w * (thresh / max_scale))
        cv2.line(frame, (tx, bar_y - 3), (tx, bar_y + bar_h + 3), col, 2)

    cv2.putText(
        frame,
        "READY  /  Q TO EXIT  /  R RESET",
        (gx + 12, gy + 64),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.40,
        (190, 195, 200),
        1,
        cv2.LINE_AA,
    )


def show_husses(frame: np.ndarray, pops: list[tuple], now: float) -> list[tuple]:
    """Render floating HUSS popups that drift up and fade out."""
    active: list[tuple] = []
    for x, y, color, size, start in pops:
        age = now - start
        if age >= POP_DURATION:
            continue
        active.append((x, y, color, size, start))
        fade = min(1.0, (1.0 - age / POP_DURATION) / 0.4)
        layer = frame.copy()
        text_pos = (int(x) - 80, int(y - 55 * age))
        # Dark outline for readability
        cv2.putText(
            layer,
            "HUSS",
            text_pos,
            cv2.FONT_HERSHEY_DUPLEX,
            size,
            (15, 15, 15),
            10,
            cv2.LINE_AA,
        )
        cv2.putText(
            layer,
            "HUSS",
            text_pos,
            cv2.FONT_HERSHEY_DUPLEX,
            size,
            color,
            5,
            cv2.LINE_AA,
        )
        cv2.addWeighted(layer, fade, frame, 1.0 - fade, 0.0, frame)
    return active


def spawn_huss(
    pops: list[tuple],
    anchor_norm: np.ndarray,
    frame_w: int,
    frame_h: int,
    huss_index: int,
    now: float,
) -> None:
    cx = (1.0 - float(anchor_norm[0])) * frame_w + random.uniform(-120, 120)
    cy = float(anchor_norm[1]) * frame_h + random.uniform(-60, 40)
    cx = max(90, min(frame_w - 140, cx))
    cy = max(90, min(frame_h - 60, cy))
    color = HUSS_COLORS[huss_index % len(HUSS_COLORS)]
    size = random.uniform(1.8, 2.6)
    pops.append((cx, cy, color, size, now))


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
def main() -> None:
    sound_files = load_sound_files()
    player = SoundPlayer(sound_files)
    if sound_files:
        print(f"Loaded {len(sound_files)} sound file(s) from {SOUNDS_DIR}")
    else:
        print(
            f"No audio files found in {SOUNDS_DIR}. "
            "Drop .wav files there to hear HUSS sounds!"
        )

    tracker = MotionTracker()
    landmarker = load_pose_landmarker()

    cam_index = int(os.environ.get("CAMERA_INDEX", "0"))
    camera = cv2.VideoCapture(cam_index)
    if not camera.isOpened():
        print(f"Error: Could not open webcam (index {cam_index}).")
        print("Try setting CAMERA_INDEX=1 if you have multiple cameras.")
        return
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("Make sure your upper body and arms are in view. Press Q or Esc to quit.")

    pops: list[tuple] = []
    huss_count = 0
    last_side: str | None = None
    sound_idx = 0
    start_time = time.perf_counter()
    prev_time = start_time
    fps = 0.0
    last_timestamp_ms = -1

    try:
        while True:
            ok, picture = camera.read()
            if not ok:
                break

            now = time.perf_counter()
            dt = now - prev_time
            prev_time = now
            if dt > 0:
                fps = fps * 0.85 + (1.0 / dt) * 0.15

            frame = cv2.flip(picture, 1)
            fh, fw = frame.shape[:2]

            rgb = cv2.cvtColor(picture, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int((now - start_time) * 1000)
            if timestamp_ms <= last_timestamp_ms:
                timestamp_ms = last_timestamp_ms + 1
            last_timestamp_ms = timestamp_ms

            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            points: np.ndarray | None = None
            if result.pose_landmarks:
                lms = result.pose_landmarks[0]
                raw_points = np.array(
                    [[lm.x, lm.y, lm.visibility] for lm in lms],
                    dtype=np.float32,
                )
                points = tracker.smooth(raw_points)
                draw_hands(frame, points)
            else:
                tracker.smooth(None)

            event, speed, anchor = tracker.update(points, now)
            if event is not None and anchor is not None:
                side = "left" if event.endswith("left") else "right"
                if last_side is None:
                    sound_idx = 0
                elif side != last_side:
                    sound_idx = 1 - sound_idx
                last_side = side

                spawn_huss(pops, anchor, fw, fh, huss_count, now)
                player.play(sound_idx)
                huss_count += 1

            pops = show_husses(frame, pops, now)
            draw_hud(frame, tracker, speed, player.enabled, bool(sound_files), fps)

            cv2.imshow("Dab Tracking - HUSS HUSS Detector", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("r"):
                tracker.reset_counts()
                pops.clear()
                last_side = None
                sound_idx = 0
                print("Counters reset.")
            elif key == ord("s"):
                player.enabled = not player.enabled
                print(f"Sound {'ON' if player.enabled else 'OFF'}")
    finally:
        camera.release()
        landmarker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
