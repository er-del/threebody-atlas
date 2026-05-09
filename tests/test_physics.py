from __future__ import annotations

import numpy as np

from threebody_atlas.config import make_simulation_config
from threebody_atlas.simulation.cpu_backend import simulate_tile_cpu
from threebody_atlas.simulation.physics import accelerations_np, center_of_mass_normalize


def test_force_symmetry_net_acceleration_zero() -> None:
    pos = np.array([[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]], dtype=np.float32)
    acc = accelerations_np(pos)
    assert np.allclose(acc.sum(axis=1), 0.0, atol=1.0e-6)


def test_center_of_mass_normalization() -> None:
    pos = np.array([[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]], dtype=np.float32)
    vel = pos * 0.1
    npos, nvel = center_of_mass_normalize(pos, vel)
    assert np.allclose(npos.mean(axis=1), 0.0, atol=1.0e-6)
    assert np.allclose(nvel.mean(axis=1), 0.0, atol=1.0e-6)


def test_cpu_tile_metric_contract() -> None:
    cfg = make_simulation_config("preview", grid=8, steps=4, frames=2, tile_size=4)
    metrics = simulate_tile_cpu(0, 0, 4, 4, cfg)
    assert set(metrics) == {
        "class_code",
        "escape_fraction",
        "collision_fraction",
        "lyapunov",
        "energy_drift",
        "recurrence",
        "resonance",
        "angular_momentum",
    }
    assert all(value.shape == (4, 4) for value in metrics.values())
    assert all(np.isfinite(value).all() for value in metrics.values())
