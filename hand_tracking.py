"""Hand landmark tracking — works with MediaPipe 0.9 (solutions API)
and MediaPipe 0.10+ (Tasks API).  Auto-detects which version is installed."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import time
import os
import urllib.request

import cv2
import numpy as np
import mediapipe as mp


@dataclass
class HandInfo:
    index_tip: tuple[int, int]
    pinch_strength: float
    velocity: tuple[float, float]
    handedness: str


# ---------------------------------------------------------------------------
# Detect MediaPipe API version
# ---------------------------------------------------------------------------
_MP_VERSION = tuple(int(x) for x in mp.__version__.split(".")[:2])
_USE_TASKS = _MP_VERSION >= (0, 10)


# ---------------------------------------------------------------------------
# Tasks-API backend (mediapipe >= 0.10)
# ---------------------------------------------------------------------------
def _get_model_path() -> str:
    """Download the hand_landmarker task file if not present."""
    model_path = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")
    if not os.path.exists(model_path):
        url = (
            "https://storage.googleapis.com/mediapipe-models/"
            "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
        )
        print(f"Downloading MediaPipe hand model → {model_path} …")
        urllib.request.urlretrieve(url, model_path)
        print("Download complete.")
    return model_path


class _TasksTracker:
    """Wrapper around the new mediapipe.tasks HandLandmarker."""

    _INDEX_TIP = 8
    _THUMB_TIP = 4

    def __init__(self, max_hands: int) -> None:
        from mediapipe.tasks import python as mp_tasks
        from mediapipe.tasks.python import vision as mp_vision

        model_path = _get_model_path()
        base_opts = mp_tasks.BaseOptions(model_asset_path=model_path)
        opts = mp_vision.HandLandmarkerOptions(
            base_options=base_opts,
            num_hands=max_hands,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            running_mode=mp_vision.RunningMode.IMAGE,
        )
        self._detector = mp_vision.HandLandmarker.create_from_options(opts)

    def process(self, rgb: np.ndarray):
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        return self._detector.detect(mp_img)

    @staticmethod
    def get_landmark(result, hand_idx: int, lm_idx: int):
        lm = result.hand_landmarks[hand_idx][lm_idx]
        return lm.x, lm.y

    @staticmethod
    def get_handedness(result, hand_idx: int) -> str:
        cats = result.handedness[hand_idx]
        return cats[0].category_name if cats else "unknown"

    @staticmethod
    def has_hands(result) -> bool:
        return bool(result.hand_landmarks)


class _SolutionsTracker:
    """Thin wrapper around the classic mp.solutions.hands API (< 0.10)."""

    def __init__(self, max_hands: int) -> None:
        self._hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=max_hands,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._INDEX_TIP = mp.solutions.hands.HandLandmark.INDEX_FINGER_TIP
        self._THUMB_TIP  = mp.solutions.hands.HandLandmark.THUMB_TIP

    def process(self, rgb: np.ndarray):
        return self._hands.process(rgb)

    def get_landmark(self, result, hand_idx: int, lm_idx):
        lm = result.multi_hand_landmarks[hand_idx].landmark[lm_idx]
        return lm.x, lm.y

    @staticmethod
    def get_handedness(result, hand_idx: int) -> str:
        if result.multi_handedness:
            return result.multi_handedness[hand_idx].classification[0].label
        return "unknown"

    @staticmethod
    def has_hands(result) -> bool:
        return bool(result.multi_hand_landmarks)


# ---------------------------------------------------------------------------
# Public HandTracker
# ---------------------------------------------------------------------------
class HandTracker:
    def __init__(self, max_hands: int = 1, cutoff_hz: float = 10.0) -> None:
        if _USE_TASKS:
            print(f"MediaPipe {mp.__version__} detected → using Tasks API")
            self._backend = _TasksTracker(max_hands)
            self._idx_tip = _TasksTracker._INDEX_TIP
            self._thm_tip = _TasksTracker._THUMB_TIP
        else:
            print(f"MediaPipe {mp.__version__} detected → using Solutions API")
            backend = _SolutionsTracker(max_hands)
            self._backend = backend
            self._idx_tip = backend._INDEX_TIP
            self._thm_tip = backend._THUMB_TIP

        self._smoothed_tip: Optional[np.ndarray] = None
        self._last_tip: Optional[np.ndarray] = None
        self._pinch_lp: float = 0.0
        self._last_time: Optional[float] = None
        self._cutoff = cutoff_hz

    def _reset(self) -> None:
        self._smoothed_tip = None
        self._last_tip = None
        self._pinch_lp = 0.0
        self._last_time = None

    def detect(self, frame: np.ndarray) -> Optional[HandInfo]:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self._backend.process(rgb)

        if not self._backend.has_hands(result):
            self._reset()
            return None

        h, w = frame.shape[:2]
        ix, iy = self._backend.get_landmark(result, 0, self._idx_tip)
        tx, ty = self._backend.get_landmark(result, 0, self._thm_tip)
        handedness = self._backend.get_handedness(result, 0)

        current_tip = np.array([ix * w, iy * h], dtype=np.float32)
        thumb_px    = np.array([tx * w, ty * h], dtype=np.float32)

        pinch_dist = float(np.linalg.norm(current_tip - thumb_px))
        pinch_strength = float(max(0.0, min(1.0, 1.0 - pinch_dist / 160.0)))

        now = time.perf_counter()
        dt = 1 / 30 if self._last_time is None else max(1e-3, now - self._last_time)
        self._last_time = now

        if self._smoothed_tip is None:
            self._smoothed_tip = current_tip.copy()
        else:
            alpha = 1.0 - np.exp(-dt * self._cutoff)
            self._smoothed_tip = (1.0 - alpha) * self._smoothed_tip + alpha * current_tip

        velocity = (
            np.zeros(2, dtype=np.float32)
            if self._last_tip is None
            else (self._smoothed_tip - self._last_tip) / dt
        )
        self._last_tip = self._smoothed_tip.copy()
        self._pinch_lp += (pinch_strength - self._pinch_lp) * 0.35

        return HandInfo(
            index_tip=(int(self._smoothed_tip[0]), int(self._smoothed_tip[1])),
            pinch_strength=float(self._pinch_lp),
            velocity=(float(velocity[0]), float(velocity[1])),
            handedness=handedness,
        )
