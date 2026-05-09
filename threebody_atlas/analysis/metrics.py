from __future__ import annotations

import numpy as np

METRIC_NAMES = (
    "class_code",
    "escape_fraction",
    "collision_fraction",
    "lyapunov",
    "energy_drift",
    "recurrence",
    "resonance",
    "angular_momentum",
)

CLASS_BOUNDED = 0.0
CLASS_ESCAPE = 1.0
CLASS_COLLISION = 2.0
CLASS_CHAOTIC_BOUNDED = 3.0


def allocate_metric_memmaps(metric_dir, shape: tuple[int, int], mode: str = "w+") -> dict[str, np.memmap]:
    metric_dir.mkdir(parents=True, exist_ok=True)
    maps: dict[str, np.memmap] = {}
    for name in METRIC_NAMES:
        maps[name] = np.memmap(metric_dir / f"{name}.f32", dtype=np.float32, mode=mode, shape=shape)
    return maps


def open_metric_memmaps(metric_dir, shape: tuple[int, int], mode: str = "r+") -> dict[str, np.memmap]:
    return {name: np.memmap(metric_dir / f"{name}.f32", dtype=np.float32, mode=mode, shape=shape) for name in METRIC_NAMES}


def write_tile(maps: dict[str, np.memmap], x0: int, y0: int, tile_metrics: dict[str, np.ndarray]) -> None:
    height, width = next(iter(tile_metrics.values())).shape
    for name, values in tile_metrics.items():
        maps[name][y0 : y0 + height, x0 : x0 + width] = values.astype(np.float32, copy=False)


def flush_metrics(maps: dict[str, np.memmap]) -> None:
    for mm in maps.values():
        mm.flush()
