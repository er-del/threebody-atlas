from __future__ import annotations

import numpy as np

from threebody_atlas.analysis.metrics import CLASS_BOUNDED, CLASS_CHAOTIC_BOUNDED, CLASS_COLLISION, CLASS_ESCAPE, METRIC_NAMES
from threebody_atlas.config import SimulationConfig
from threebody_atlas.simulation.cpu_backend import simulate_tile_cpu


def simulate_tile_torch(x0: int, y0: int, width: int, height: int, cfg: SimulationConfig, device: str) -> dict:
    if device == "cpu":
        return simulate_tile_cpu(x0, y0, width, height, cfg)
    try:
        import torch

        if not torch.cuda.is_available():
            return simulate_tile_cpu(x0, y0, width, height, cfg)
        torch.cuda.set_device(device)
    except Exception:
        return simulate_tile_cpu(x0, y0, width, height, cfg)

    torch_dtype = torch.float32 if cfg.dtype == "float32" else torch.float64
    xs = torch.linspace(-cfg.parameter_extent, cfg.parameter_extent, cfg.grid_width, device=device, dtype=torch_dtype)[x0 : x0 + width]
    ys = torch.linspace(-cfg.parameter_extent, cfg.parameter_extent, cfg.grid_height, device=device, dtype=torch_dtype)[y0 : y0 + height]
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    n = width * height
    pos = torch.zeros((n, 3, 2), device=device, dtype=torch_dtype)
    vel = torch.zeros_like(pos)
    pos[:, 0, 0] = -0.5
    pos[:, 1, 0] = 0.5
    binary_speed = torch.sqrt(torch.tensor(0.5, device=device, dtype=torch_dtype))
    vel[:, 0, 1] = -binary_speed
    vel[:, 1, 1] = binary_speed
    pos[:, 2, 0] = xx.reshape(-1)
    pos[:, 2, 1] = yy.reshape(-1)
    r = torch.sqrt(pos[:, 2, 0] ** 2 + pos[:, 2, 1] ** 2) + 0.08
    vt = cfg.velocity_scale * torch.sqrt(torch.tensor(2.0, device=device, dtype=torch_dtype) / r)
    vel[:, 2, 0] = -pos[:, 2, 1] / r * vt
    vel[:, 2, 1] = pos[:, 2, 0] / r * vt
    pos = pos - pos.mean(dim=1, keepdim=True)
    vel = vel - vel.mean(dim=1, keepdim=True)

    twin_pos = pos.clone()
    twin_pos[:, 2, 0] += cfg.lyapunov_eps
    twin_vel = vel.clone()
    initial_pos = pos.clone()
    initial_energy = _energy_torch(pos, vel)
    initial_l = _angular_torch(pos, vel)
    alive = torch.ones(n, device=device, dtype=torch.bool)
    escaped = torch.zeros(n, device=device, dtype=torch.bool)
    collided = torch.zeros(n, device=device, dtype=torch.bool)
    escape_step = torch.full((n,), cfg.steps, device=device, dtype=torch_dtype)
    collision_step = torch.full((n,), cfg.steps, device=device, dtype=torch_dtype)
    min_recurrence = torch.full((n,), float("inf"), device=device, dtype=torch_dtype)
    radial_prev = torch.linalg.norm(pos[:, 2, :], dim=1)
    radial_dir_prev = torch.zeros(n, device=device, dtype=torch_dtype)
    radial_turns = torch.zeros(n, device=device, dtype=torch_dtype)
    l_sign_flips = torch.zeros(n, device=device, dtype=torch_dtype)
    prev_l_sign = torch.sign(initial_l)

    acc = _acc_torch(pos)
    twin_acc = _acc_torch(twin_pos)
    for step in range(1, cfg.steps + 1):
        vel_half = vel + 0.5 * cfg.dt * acc
        twin_vel_half = twin_vel + 0.5 * cfg.dt * twin_acc
        new_pos = pos + cfg.dt * vel_half
        new_twin_pos = twin_pos + cfg.dt * twin_vel_half
        new_acc = _acc_torch(new_pos)
        new_twin_acc = _acc_torch(new_twin_pos)
        new_vel = vel_half + 0.5 * cfg.dt * new_acc
        new_twin_vel = twin_vel_half + 0.5 * cfg.dt * new_twin_acc
        pos = torch.where(alive[:, None, None], new_pos, pos)
        vel = torch.where(alive[:, None, None], new_vel, vel)
        twin_pos = torch.where(alive[:, None, None], new_twin_pos, twin_pos)
        twin_vel = torch.where(alive[:, None, None], new_twin_vel, twin_vel)
        acc = torch.where(alive[:, None, None], new_acc, acc)
        twin_acc = torch.where(alive[:, None, None], new_twin_acc, twin_acc)

        min_dist = _min_pair_torch(pos)
        radius = torch.max(torch.linalg.norm(pos, dim=2), dim=1).values
        new_collisions = alive & (min_dist < cfg.collision_radius)
        new_escapes = alive & (radius > cfg.escape_radius)
        collision_step = torch.where(new_collisions, torch.tensor(float(step), device=device, dtype=torch_dtype), collision_step)
        escape_step = torch.where(new_escapes, torch.tensor(float(step), device=device, dtype=torch_dtype), escape_step)
        collided |= new_collisions
        escaped |= new_escapes
        alive &= ~(new_collisions | new_escapes)

        if step % 8 == 0 or step == cfg.steps:
            recurrence = torch.linalg.norm(pos[:, 2, :] - initial_pos[:, 2, :], dim=1)
            min_recurrence = torch.minimum(min_recurrence, recurrence)
            radial_now = torch.linalg.norm(pos[:, 2, :], dim=1)
            radial_dir = torch.sign(radial_now - radial_prev)
            radial_turns += ((radial_dir != 0) & (radial_dir_prev != 0) & (radial_dir != radial_dir_prev)).to(torch_dtype)
            radial_dir_prev = torch.where(radial_dir != 0, radial_dir, radial_dir_prev)
            radial_prev = radial_now
            l_sign = torch.sign(_angular_torch(pos, vel))
            l_sign_flips += ((l_sign != 0) & (prev_l_sign != 0) & (l_sign != prev_l_sign)).to(torch_dtype)
            prev_l_sign = torch.where(l_sign != 0, l_sign, prev_l_sign)
        if not bool(torch.any(alive).detach().cpu()):
            break

    final_energy = _energy_torch(pos, vel)
    divergence = torch.linalg.norm(twin_pos - pos, dim=(1, 2))
    lyapunov = torch.log1p(divergence / cfg.lyapunov_eps) / max(cfg.steps * cfg.dt, 1.0e-6)
    energy_drift = torch.abs((final_energy - initial_energy) / (torch.abs(initial_energy) + 1.0e-6))
    recurrence = 1.0 / (1.0 + torch.nan_to_num(min_recurrence, posinf=cfg.escape_radius))
    resonance = (radial_turns + 0.5 * l_sign_flips) / max(cfg.steps / 8.0, 1.0)
    angular = torch.tanh(initial_l / 3.0)
    class_code = torch.full((n,), CLASS_BOUNDED, device=device, dtype=torch_dtype)
    class_code = torch.where(lyapunov > torch.quantile(lyapunov, 0.72), torch.tensor(CLASS_CHAOTIC_BOUNDED, device=device), class_code)
    class_code = torch.where(escaped, torch.tensor(CLASS_ESCAPE, device=device), class_code)
    class_code = torch.where(collided, torch.tensor(CLASS_COLLISION, device=device), class_code)

    values = {
        "class_code": class_code,
        "escape_fraction": escape_step / cfg.steps,
        "collision_fraction": collision_step / cfg.steps,
        "lyapunov": lyapunov,
        "energy_drift": energy_drift,
        "recurrence": recurrence,
        "resonance": resonance,
        "angular_momentum": angular,
    }
    return {name: values[name].reshape(height, width).detach().cpu().numpy().astype(np.float32) for name in METRIC_NAMES}


def _acc_torch(pos):
    import torch

    acc = torch.zeros_like(pos)
    for i in range(3):
        for j in range(i + 1, 3):
            r = pos[:, j, :] - pos[:, i, :]
            dist2 = torch.sum(r * r, dim=1) + 1.0e-12
            inv = dist2.rsqrt() / dist2
            force = r * inv[:, None]
            acc[:, i, :] += force
            acc[:, j, :] -= force
    return acc


def _energy_torch(pos, vel):
    import torch

    kinetic = 0.5 * torch.sum(vel * vel, dim=(1, 2))
    potential = torch.zeros(pos.shape[0], device=pos.device, dtype=pos.dtype)
    for i in range(3):
        for j in range(i + 1, 3):
            potential -= 1.0 / torch.sqrt(torch.sum((pos[:, j, :] - pos[:, i, :]) ** 2, dim=1) + 1.0e-12)
    return kinetic + potential


def _angular_torch(pos, vel):
    import torch

    return torch.sum(pos[:, :, 0] * vel[:, :, 1] - pos[:, :, 1] * vel[:, :, 0], dim=1)


def _min_pair_torch(pos):
    import torch

    d01 = torch.linalg.norm(pos[:, 0, :] - pos[:, 1, :], dim=1)
    d02 = torch.linalg.norm(pos[:, 0, :] - pos[:, 2, :], dim=1)
    d12 = torch.linalg.norm(pos[:, 1, :] - pos[:, 2, :], dim=1)
    return torch.minimum(torch.minimum(d01, d02), d12)
