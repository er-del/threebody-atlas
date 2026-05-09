from __future__ import annotations

import numpy as np

from threebody_atlas.rendering.color import metrics_to_rgb


def test_color_map_nonblank_and_uint8() -> None:
    shape = (4, 4)
    metrics = {
        "class_code": np.zeros(shape, dtype=np.float32),
        "escape_fraction": np.linspace(0, 1, 16, dtype=np.float32).reshape(shape),
        "collision_fraction": np.ones(shape, dtype=np.float32),
        "lyapunov": np.linspace(0, 3, 16, dtype=np.float32).reshape(shape),
        "energy_drift": np.zeros(shape, dtype=np.float32),
        "recurrence": np.linspace(1, 0, 16, dtype=np.float32).reshape(shape),
        "resonance": np.linspace(0, 1, 16, dtype=np.float32).reshape(shape),
        "angular_momentum": np.linspace(-1, 1, 16, dtype=np.float32).reshape(shape),
    }
    rgb = metrics_to_rgb(metrics, 0, 3)
    assert rgb.dtype == np.uint8
    assert rgb.shape == (4, 4, 3)
    assert int(rgb.max()) > int(rgb.min())
