from __future__ import annotations

import numpy as np


def hsv_to_rgb_np(h: np.ndarray, s: np.ndarray, v: np.ndarray) -> np.ndarray:
    h = np.mod(h, 1.0)
    i = np.floor(h * 6.0).astype(np.int32)
    f = h * 6.0 - i
    p = v * (1.0 - s)
    q = v * (1.0 - f * s)
    t = v * (1.0 - (1.0 - f) * s)
    imod = i % 6
    r = np.choose(imod, [v, q, p, p, t, v])
    g = np.choose(imod, [t, v, v, q, p, p])
    b = np.choose(imod, [p, p, t, v, v, q])
    return np.stack([r, g, b], axis=-1)


def metrics_to_rgb(metrics: dict[str, np.ndarray], frame_index: int, frame_count: int) -> np.ndarray:
    cls = metrics["class_code"]
    escape = metrics["escape_fraction"]
    collision = metrics["collision_fraction"]
    lyap = np.log1p(np.clip(metrics["lyapunov"], 0, 20))
    drift = np.log1p(np.clip(metrics["energy_drift"], 0, 100))
    recurrence = np.clip(metrics["recurrence"], 0, 1)
    resonance = np.clip(metrics["resonance"], 0, 1)
    angular = (np.clip(metrics["angular_momentum"], -1, 1) + 1.0) * 0.5
    phase = frame_index / max(frame_count - 1, 1)

    base_hue = 0.58 + 0.28 * angular + 0.18 * resonance + 0.08 * np.sin(2 * np.pi * (phase + recurrence))
    hue = np.mod(base_hue + 0.12 * (cls == 1) + 0.23 * (cls == 2) + 0.04 * lyap, 1.0)
    saturation = np.clip(0.35 + 0.55 * lyap / (1.0 + lyap) + 0.18 * resonance, 0, 1)
    value = np.clip(0.12 + 0.72 * np.maximum(recurrence, 1.0 - escape) - 0.20 * drift / (1.0 + drift), 0, 1)
    value = np.where(cls == 1, np.clip(0.18 + 0.82 * (1.0 - escape), 0, 1), value)
    value = np.where(cls == 2, np.clip(0.95 - 0.55 * collision, 0, 1), value)
    edge = np.clip(lyap * (1.0 - recurrence) + resonance * 0.5, 0, 1)
    value = np.clip(value + 0.20 * edge * np.sin(2 * np.pi * (phase * 2.0 + resonance)), 0, 1)
    rgb = hsv_to_rgb_np(hue.astype(np.float32), saturation.astype(np.float32), value.astype(np.float32))
    return np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
