from __future__ import annotations

import numpy as np

from threebody_atlas.analysis.metrics import (
    CLASS_BOUNDED,
    CLASS_CHAOTIC_BOUNDED,
    CLASS_COLLISION,
    CLASS_ESCAPE,
    METRIC_NAMES,
)
from threebody_atlas.config import SimulationConfig
from threebody_atlas.simulation.physics import (
    accelerations_np,
    angular_momentum_np,
    initial_conditions_for_tile,
    max_radius_np,
    min_pair_distance_np,
    total_energy_np,
)


def simulate_tile_cpu(x0: int, y0: int, width: int, height: int, cfg: SimulationConfig) -> dict[str, np.ndarray]:
    pos, vel = initial_conditions_for_tile(
        x0,
        y0,
        width,
        height,
        cfg.grid_width,
        cfg.grid_height,
        cfg.parameter_extent,
        cfg.velocity_scale,
        cfg.dtype,
    )
    dtype = pos.dtype
    twin_pos = pos.copy()
    twin_pos[:, 2, 0] += dtype.type(cfg.lyapunov_eps)
    twin_vel = vel.copy()

    initial_pos = pos.copy()
    initial_energy = total_energy_np(pos, vel)
    initial_l = angular_momentum_np(pos, vel)
    n = pos.shape[0]

    alive = np.ones(n, dtype=bool)
    escaped = np.zeros(n, dtype=bool)
    collided = np.zeros(n, dtype=bool)
    escape_step = np.full(n, cfg.steps, dtype=np.float32)
    collision_step = np.full(n, cfg.steps, dtype=np.float32)
    min_recurrence = np.full(n, np.inf, dtype=np.float32)
    radial_prev = np.linalg.norm(pos[:, 2, :], axis=1)
    radial_dir_prev = np.zeros(n, dtype=np.float32)
    radial_turns = np.zeros(n, dtype=np.float32)
    l_sign_flips = np.zeros(n, dtype=np.float32)
    prev_l_sign = np.sign(initial_l).astype(np.float32)

    acc = accelerations_np(pos)
    twin_acc = accelerations_np(twin_pos)
    for step in range(1, cfg.steps + 1):
        vel_half = vel + dtype.type(0.5 * cfg.dt) * acc
        twin_vel_half = twin_vel + dtype.type(0.5 * cfg.dt) * twin_acc
        new_pos = pos + dtype.type(cfg.dt) * vel_half
        new_twin_pos = twin_pos + dtype.type(cfg.dt) * twin_vel_half
        new_acc = accelerations_np(new_pos)
        new_twin_acc = accelerations_np(new_twin_pos)
        new_vel = vel_half + dtype.type(0.5 * cfg.dt) * new_acc
        new_twin_vel = twin_vel_half + dtype.type(0.5 * cfg.dt) * new_twin_acc

        pos[alive] = new_pos[alive]
        vel[alive] = new_vel[alive]
        twin_pos[alive] = new_twin_pos[alive]
        twin_vel[alive] = new_twin_vel[alive]
        acc[alive] = new_acc[alive]
        twin_acc[alive] = new_twin_acc[alive]

        min_dist = min_pair_distance_np(pos)
        radius = max_radius_np(pos)
        new_collisions = alive & (min_dist < cfg.collision_radius)
        new_escapes = alive & (radius > cfg.escape_radius)
        collision_step[new_collisions] = step
        escape_step[new_escapes] = step
        collided |= new_collisions
        escaped |= new_escapes
        alive &= ~(new_collisions | new_escapes)

        if step % 8 == 0 or step == cfg.steps:
            recurrence = np.linalg.norm(pos[:, 2, :] - initial_pos[:, 2, :], axis=1).astype(np.float32)
            min_recurrence = np.minimum(min_recurrence, recurrence)
            radial_now = np.linalg.norm(pos[:, 2, :], axis=1).astype(np.float32)
            radial_dir = np.sign(radial_now - radial_prev).astype(np.float32)
            radial_turns += ((radial_dir != 0) & (radial_dir_prev != 0) & (radial_dir != radial_dir_prev)).astype(np.float32)
            radial_dir_prev = np.where(radial_dir != 0, radial_dir, radial_dir_prev)
            radial_prev = radial_now
            l_now_sign = np.sign(angular_momentum_np(pos, vel)).astype(np.float32)
            l_sign_flips += ((l_now_sign != 0) & (prev_l_sign != 0) & (l_now_sign != prev_l_sign)).astype(np.float32)
            prev_l_sign = np.where(l_now_sign != 0, l_now_sign, prev_l_sign)

        if not np.any(alive):
            break

    final_energy = total_energy_np(pos, vel)
    divergence = np.linalg.norm(twin_pos - pos, axis=(1, 2))
    lyapunov = np.log1p(divergence / cfg.lyapunov_eps) / max(cfg.steps * cfg.dt, 1.0e-6)
    energy_drift = np.abs((final_energy - initial_energy) / (np.abs(initial_energy) + 1.0e-6))
    recurrence = 1.0 / (1.0 + np.nan_to_num(min_recurrence, posinf=cfg.escape_radius))
    resonance = (radial_turns + 0.5 * l_sign_flips) / max(cfg.steps / 8.0, 1.0)
    angular = np.tanh(initial_l / 3.0)
    escape_fraction = escape_step / cfg.steps
    collision_fraction = collision_step / cfg.steps

    class_code = np.full(n, CLASS_BOUNDED, dtype=np.float32)
    class_code[lyapunov > np.percentile(lyapunov, 72)] = CLASS_CHAOTIC_BOUNDED
    class_code[escaped] = CLASS_ESCAPE
    class_code[collided] = CLASS_COLLISION

    reshaped = {
        "class_code": class_code,
        "escape_fraction": escape_fraction,
        "collision_fraction": collision_fraction,
        "lyapunov": lyapunov.astype(np.float32),
        "energy_drift": energy_drift.astype(np.float32),
        "recurrence": recurrence.astype(np.float32),
        "resonance": resonance.astype(np.float32),
        "angular_momentum": angular.astype(np.float32),
    }
    return {name: reshaped[name].reshape(height, width).astype(np.float32) for name in METRIC_NAMES}
