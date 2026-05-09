from __future__ import annotations

import numpy as np


def accelerations_np(pos: np.ndarray, masses: np.ndarray | None = None, min_radius: float = 1.0e-6) -> np.ndarray:
    if masses is None:
        masses = np.ones(3, dtype=pos.dtype)
    acc = np.zeros_like(pos)
    for i in range(3):
        for j in range(i + 1, 3):
            r = pos[:, j, :] - pos[:, i, :]
            dist2 = np.sum(r * r, axis=1) + min_radius * min_radius
            inv_dist3 = dist2 ** -1.5
            force = r * inv_dist3[:, None]
            acc[:, i, :] += masses[j] * force
            acc[:, j, :] -= masses[i] * force
    return acc


def total_energy_np(pos: np.ndarray, vel: np.ndarray, masses: np.ndarray | None = None, min_radius: float = 1.0e-6) -> np.ndarray:
    if masses is None:
        masses = np.ones(3, dtype=pos.dtype)
    kinetic = 0.5 * np.sum(masses[None, :, None] * vel * vel, axis=(1, 2))
    potential = np.zeros(pos.shape[0], dtype=pos.dtype)
    for i in range(3):
        for j in range(i + 1, 3):
            r = pos[:, j, :] - pos[:, i, :]
            dist = np.sqrt(np.sum(r * r, axis=1) + min_radius * min_radius)
            potential -= masses[i] * masses[j] / dist
    return kinetic + potential


def angular_momentum_np(pos: np.ndarray, vel: np.ndarray, masses: np.ndarray | None = None) -> np.ndarray:
    if masses is None:
        masses = np.ones(3, dtype=pos.dtype)
    cross = pos[:, :, 0] * vel[:, :, 1] - pos[:, :, 1] * vel[:, :, 0]
    return np.sum(masses[None, :] * cross, axis=1)


def min_pair_distance_np(pos: np.ndarray) -> np.ndarray:
    d01 = np.linalg.norm(pos[:, 0, :] - pos[:, 1, :], axis=1)
    d02 = np.linalg.norm(pos[:, 0, :] - pos[:, 2, :], axis=1)
    d12 = np.linalg.norm(pos[:, 1, :] - pos[:, 2, :], axis=1)
    return np.minimum(np.minimum(d01, d02), d12)


def max_radius_np(pos: np.ndarray) -> np.ndarray:
    return np.max(np.linalg.norm(pos, axis=2), axis=1)


def center_of_mass_normalize(pos: np.ndarray, vel: np.ndarray, masses: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    if masses is None:
        masses = np.ones(3, dtype=pos.dtype)
    total = np.sum(masses)
    pos_cm = np.sum(pos * masses[None, :, None], axis=1, keepdims=True) / total
    vel_cm = np.sum(vel * masses[None, :, None], axis=1, keepdims=True) / total
    return pos - pos_cm, vel - vel_cm


def initial_conditions_for_tile(
    x0: int,
    y0: int,
    width: int,
    height: int,
    grid_width: int,
    grid_height: int,
    extent: float,
    velocity_scale: float,
    dtype: str = "float32",
) -> tuple[np.ndarray, np.ndarray]:
    np_dtype = np.float32 if dtype == "float32" else np.float64
    xs = np.linspace(-extent, extent, grid_width, dtype=np_dtype)[x0 : x0 + width]
    ys = np.linspace(-extent, extent, grid_height, dtype=np_dtype)[y0 : y0 + height]
    xx, yy = np.meshgrid(xs, ys)
    n = width * height
    pos = np.zeros((n, 3, 2), dtype=np_dtype)
    vel = np.zeros((n, 3, 2), dtype=np_dtype)

    pos[:, 0, 0] = -0.5
    pos[:, 1, 0] = 0.5
    binary_speed = np.sqrt(np_dtype(0.5))
    vel[:, 0, 1] = -binary_speed
    vel[:, 1, 1] = binary_speed

    pos[:, 2, 0] = xx.reshape(-1)
    pos[:, 2, 1] = yy.reshape(-1)
    r = np.sqrt(pos[:, 2, 0] ** 2 + pos[:, 2, 1] ** 2) + np_dtype(0.08)
    vt = velocity_scale * np.sqrt(np_dtype(2.0) / r)
    vel[:, 2, 0] = -pos[:, 2, 1] / r * vt
    vel[:, 2, 1] = pos[:, 2, 0] / r * vt

    return center_of_mass_normalize(pos, vel)
