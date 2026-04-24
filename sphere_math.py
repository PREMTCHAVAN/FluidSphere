"""Lightweight matrix math for sphere projection (no GLM dependency)."""
from __future__ import annotations

import math
import numpy as np


def perspective(fov_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / math.tan(math.radians(fov_deg) / 2.0)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m


def look_at(eye: np.ndarray, center: np.ndarray, up: np.ndarray) -> np.ndarray:
    f = center - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    m = np.eye(4, dtype=np.float32)
    m[0, :3] = r
    m[1, :3] = u
    m[2, :3] = -f
    m[0, 3] = -np.dot(r, eye)
    m[1, 3] = -np.dot(u, eye)
    m[2, 3] = np.dot(f, eye)
    return m


def rotation_y(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    m = np.eye(4, dtype=np.float32)
    m[0, 0] = c;  m[0, 2] = s
    m[2, 0] = -s; m[2, 2] = c
    return m


def rotation_x(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    m = np.eye(4, dtype=np.float32)
    m[1, 1] = c;  m[1, 2] = -s
    m[2, 1] = s;  m[2, 2] = c
    return m


def rotation_z(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    m = np.eye(4, dtype=np.float32)
    m[0, 0] = c;  m[0, 1] = -s
    m[1, 0] = s;  m[1, 1] = c
    return m


def scale_mat(s: float) -> np.ndarray:
    m = np.eye(4, dtype=np.float32)
    m[0, 0] = m[1, 1] = m[2, 2] = s
    return m


def finger_to_sphere_uv(
    px: int,
    py: int,
    frame_w: int,
    frame_h: int,
    yaw_deg: float,
    pitch_deg: float,
) -> tuple[float, float] | None:
    """
    Map screen finger position to a UV coordinate on the sphere surface.
    Returns (u, v) in [0,1]^2 or None if outside sphere disc.
    """
    nx = (px / frame_w) * 2.0 - 1.0
    ny = 1.0 - (py / frame_h) * 2.0

    r2 = nx * nx + ny * ny
    if r2 > 1.0:
        return None

    nz = math.sqrt(1.0 - r2)

    yaw   = math.radians(-yaw_deg)
    pitch = math.radians(-pitch_deg)

    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)

    rx = nx * cy + nz * sy
    ry = ny * cp - (nz * cy - nx * sy) * sp
    rz = ny * sp + (nz * cy - nx * sy) * cp

    u = 0.5 + math.atan2(rz, rx) / (2 * math.pi)
    v = 0.5 - math.asin(max(-1.0, min(1.0, ry))) / math.pi

    u = u % 1.0

    return float(u), float(v)


def uv_to_grid(u: float, v: float, n: int) -> tuple[int, int]:
    """Map UV [0,1] to fluid grid index [1, n]."""
    gx = int(np.clip(u * n, 1, n))
    gy = int(np.clip(v * n, 1, n))
    return gx, gy
