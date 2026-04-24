"""
FluidSphere — Interactive fluid simulation wrapped around a 3-D sphere.

Controls:
  Move hand   → inject fluid + rotate sphere
  Pinch       → burst of density + scale pulse
  Q / ESC     → quit
"""
from __future__ import annotations

import argparse
import math
import sys
import time

import cv2
import numpy as np

from fluid_sim import FluidParams, StableFluid
from hand_tracking import HandInfo, HandTracker
from sphere_renderer import SphereRenderer
from sphere_math import (
    finger_to_sphere_uv,
    look_at,
    perspective,
    rotation_x,
    rotation_y,
    rotation_z,
    scale_mat,
    uv_to_grid,
)

WINDOW_TITLE = "Fluid Sphere"
FRAME_W = 1280
FRAME_H = 720

SPHERE_RENDER_W = 640
SPHERE_RENDER_H = 640

FLUID_N = 96          # grid resolution (keep in sync with FluidParams)
COLOR_MAPS = [
    cv2.COLORMAP_HOT,
    cv2.COLORMAP_OCEAN,
    cv2.COLORMAP_PLASMA,
    cv2.COLORMAP_INFERNO,
    cv2.COLORMAP_VIRIDIS,
]


def make_fluid_texture_rgba(sim: StableFluid, colormap: int = cv2.COLORMAP_HOT, size: int = 256) -> np.ndarray:
    density = sim.density[1:sim.params.n + 1, 1:sim.params.n + 1]
    norm = cv2.normalize(density, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    resized = cv2.resize(norm, (size, size), interpolation=cv2.INTER_CUBIC)
    colored = cv2.applyColorMap(resized, colormap)          # BGR
    alpha = cv2.GaussianBlur(resized, (0, 0), 3)
    alpha = cv2.normalize(alpha, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    rgba = cv2.cvtColor(colored, cv2.COLOR_BGR2RGBA)
    rgba[:, :, 3] = alpha
    return rgba


def update_sim_with_hand(
    sim: StableFluid,
    hand: HandInfo,
    frame_shape: tuple[int, int, int],
    yaw: float,
    pitch: float,
) -> float:
    """Inject density and velocity at the UV position corresponding to the finger."""
    h, w, _ = frame_shape
    uv = finger_to_sphere_uv(hand.index_tip[0], hand.index_tip[1], w, h, yaw, pitch)
    if uv is None:
        return 0.0

    gx, gy = uv_to_grid(uv[0], uv[1], sim.params.n)
    injection = 80 + 150 * hand.pinch_strength
    speed = math.hypot(hand.velocity[0], hand.velocity[1])
    radius = int(np.clip(2 + speed / 200.0, 2, 7))
    sim.add_density(gx, gy, injection, radius=radius)
    vel_scale = 0.004
    sim.add_velocity(gx, gy, hand.velocity[0] * vel_scale, hand.velocity[1] * vel_scale, radius=radius + 1)
    return speed


def draw_hud(
    canvas: np.ndarray,
    hand: HandInfo | None,
    fps: float,
    yaw: float,
    pitch: float,
    colormap_name: str,
) -> None:
    lines_left = [
        "FLUID SPHERE",
        f"fps      {fps:5.1f}",
        f"yaw      {yaw:+6.1f}",
        f"pitch    {pitch:+6.1f}",
        f"colormap {colormap_name}",
    ]
    lines_right: list[str]
    if hand:
        lines_right = [
            f"hand     {hand.handedness}",
            f"pinch    {hand.pinch_strength:.2f}",
            f"vel_x    {hand.velocity[0]:+7.1f}",
            f"vel_y    {hand.velocity[1]:+7.1f}",
        ]
    else:
        lines_right = ["hand     --", "pinch    --", "vel_x    --", "vel_y    --"]

    y0, dy = 50, 26
    for i, line in enumerate(lines_left):
        cv2.putText(canvas, line, (40, y0 + i * dy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA)
    for i, line in enumerate(lines_right):
        cv2.putText(canvas, line, (FRAME_W - 280, y0 + i * dy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA)

    cv2.putText(canvas, "Q/ESC quit | C cycle color | R reset fluid",
                (40, FRAME_H - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120, 120, 120), 1, cv2.LINE_AA)


def composite_sphere(background: np.ndarray, sphere_img: np.ndarray, cx: int, cy: int) -> np.ndarray:
    """Paste the square sphere render centered at (cx, cy) onto background."""
    sw, sh = sphere_img.shape[1], sphere_img.shape[0]
    x0 = cx - sw // 2
    y0 = cy - sh // 2
    x1 = x0 + sw
    y1 = y0 + sh
    bx0 = max(x0, 0);  by0 = max(y0, 0)
    bx1 = min(x1, background.shape[1]);  by1 = min(y1, background.shape[0])
    sx0 = bx0 - x0;  sy0 = by0 - y0
    sx1 = sx0 + (bx1 - bx0);  sy1 = sy0 + (by1 - by0)
    background[by0:by1, bx0:bx1] = sphere_img[sy0:sy1, sx0:sx1]
    return background


def build_mvp(yaw: float, pitch: float, roll: float, sphere_scale: float) -> tuple[np.ndarray, np.ndarray]:
    aspect = SPHERE_RENDER_W / SPHERE_RENDER_H
    proj = perspective(45.0, aspect, 0.1, 100.0)
    view = look_at(np.array([0.0, 0.0, 3.5]), np.zeros(3), np.array([0.0, 1.0, 0.0]))
    model = rotation_y(yaw) @ rotation_x(pitch) @ rotation_z(roll) @ scale_mat(sphere_scale)
    mvp = proj @ view @ model
    return mvp.T.copy(), model.T.copy()   # OpenGL expects column-major


def run(camera_index: int) -> None:
    params = FluidParams(n=FLUID_N)
    sim = StableFluid(params)
    print("Warming up fluid solver…")
    sim.warmup(2)

    tracker = HandTracker()

    print("Initialising OpenGL sphere renderer…")
    renderer = SphereRenderer(SPHERE_RENDER_W, SPHERE_RENDER_H)

    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(camera_index)  # fallback without DSHOW
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera {camera_index}")

    last_time = time.time()
    fps_smooth = 0.0
    hand_speed = 0.0

    yaw = 0.0
    pitch = 0.0
    roll = 0.0
    sphere_scale = 1.0
    t = 0.0

    colormap_idx = 0
    colormap_names = ["hot", "ocean", "plasma", "inferno", "viridis"]

    cx = FRAME_W // 2
    cy = FRAME_H // 2

    print("Starting… press Q or ESC to quit, C to cycle colour map.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        frame = cv2.resize(frame, (FRAME_W, FRAME_H))

        hand = tracker.detect(frame)

        if hand:
            hand_speed = update_sim_with_hand(sim, hand, frame.shape, yaw, pitch)

            norm_x = hand.index_tip[0] / FRAME_W - 0.5
            norm_y = hand.index_tip[1] / FRAME_H - 0.5
            vel = np.clip(np.array(hand.velocity, dtype=np.float32), -900.0, 900.0)

            target_yaw   = np.clip(norm_x * 55.0 + vel[0] * 0.015, -80.0, 80.0)
            target_pitch = np.clip(-norm_y * 45.0 + vel[1] * 0.01, -70.0, 70.0)
            twist        = (hand.pinch_strength - 0.5) * 60.0
            target_roll  = np.clip(twist, -35.0, 35.0)
            target_scale = np.clip(1.0 + (hand.pinch_strength - 0.5) * 0.3, 0.75, 1.3)

            yaw          = yaw   * 0.85 + target_yaw   * 0.15
            pitch        = pitch * 0.85 + target_pitch * 0.15
            roll         = roll  * 0.85 + target_roll  * 0.15
            sphere_scale = sphere_scale * 0.9 + target_scale * 0.1
        else:
            hand_speed  *= 0.85
            yaw         *= 0.94
            pitch       *= 0.94
            roll        *= 0.94
            sphere_scale = sphere_scale * 0.95 + 1.0 * 0.05
            yaw         += 0.18          # slow idle spin when no hand

        sim.step()
        t += params.dt

        fluid_rgba = make_fluid_texture_rgba(sim, COLOR_MAPS[colormap_idx])
        renderer.update_fluid_texture(fluid_rgba)
        mvp, model = build_mvp(yaw, pitch, roll, sphere_scale)
        sphere_img = renderer.render(mvp, model, t)

        background = cv2.addWeighted(frame, 0.3, np.zeros_like(frame), 0.7, 0)

        background = composite_sphere(background, sphere_img, cx, cy)

        now = time.time()
        inst_fps = 1.0 / max(1e-4, now - last_time)
        fps_smooth = fps_smooth * 0.9 + inst_fps * 0.1 if fps_smooth else inst_fps
        last_time = now

        draw_hud(background, hand, fps_smooth, yaw, pitch, colormap_names[colormap_idx])

        cv2.imshow(WINDOW_TITLE, background)
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            break
        elif key == ord("c"):
            colormap_idx = (colormap_idx + 1) % len(COLOR_MAPS)
        elif key == ord("r"):
            sim.clear()

    cap.release()
    cv2.destroyAllWindows()
    renderer.release()


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FluidSphere — fluid sim on a 3-D sphere")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default 0)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv or sys.argv[1:])
    run(args.camera)


if __name__ == "__main__":
    main()
