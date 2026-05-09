from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal


PresetName = Literal["auto", "preview", "balanced", "cinematic", "extreme"]


@dataclass(frozen=True)
class SimulationConfig:
    grid_width: int
    grid_height: int
    frames: int
    fps: int
    steps: int
    dt: float
    tile_size: int
    dtype: str
    seed: int
    escape_radius: float = 8.0
    collision_radius: float = 0.035
    lyapunov_eps: float = 1.0e-5
    parameter_extent: float = 2.3
    velocity_scale: float = 0.72

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class RenderConfig:
    preset: PresetName
    devices: str
    output_root: str
    save_metric_preview: bool = True
    encode_video: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class ResolvedConfig:
    simulation: SimulationConfig
    render: RenderConfig
    backend: str
    estimated_ram_mb: float
    estimated_vram_mb: float
    estimated_runtime_seconds: float

    def to_dict(self) -> dict:
        data = asdict(self)
        return data


PRESET_BASES: dict[str, dict[str, int | float | str]] = {
    "preview": {
        "grid_width": 384,
        "grid_height": 384,
        "frames": 90,
        "fps": 30,
        "steps": 360,
        "dt": 0.012,
        "tile_size": 96,
        "dtype": "float32",
    },
    "balanced": {
        "grid_width": 768,
        "grid_height": 768,
        "frames": 900,
        "fps": 30,
        "steps": 720,
        "dt": 0.010,
        "tile_size": 128,
        "dtype": "float32",
    },
    "cinematic": {
        "grid_width": 1920,
        "grid_height": 1080,
        "frames": 1800,
        "fps": 60,
        "steps": 1200,
        "dt": 0.008,
        "tile_size": 160,
        "dtype": "float32",
    },
    "extreme": {
        "grid_width": 4000,
        "grid_height": 4000,
        "frames": 1800,
        "fps": 60,
        "steps": 1800,
        "dt": 0.006,
        "tile_size": 192,
        "dtype": "float32",
    },
}


def make_simulation_config(
    preset: PresetName,
    *,
    seed: int = 20260509,
    frames: int | None = None,
    grid: int | None = None,
    steps: int | None = None,
    tile_size: int | None = None,
) -> SimulationConfig:
    selected = "balanced" if preset == "auto" else preset
    base = dict(PRESET_BASES[selected])
    if grid is not None:
        base["grid_width"] = int(grid)
        base["grid_height"] = int(grid)
    if frames is not None:
        base["frames"] = int(frames)
    if steps is not None:
        base["steps"] = int(steps)
    if tile_size is not None:
        base["tile_size"] = int(tile_size)
    return SimulationConfig(seed=seed, **base)  # type: ignore[arg-type]


def estimate_metric_ram_mb(width: int, height: int, metric_count: int = 8) -> float:
    return width * height * metric_count * 4 / (1024 * 1024)


def adapt_config_for_hardware(
    preset: PresetName,
    hardware: dict,
    devices: str,
    *,
    seed: int,
    frames: int | None = None,
    grid: int | None = None,
    steps: int | None = None,
    tile_size: int | None = None,
    output_root: str = "runs",
) -> ResolvedConfig:
    sim = make_simulation_config(
        preset,
        seed=seed,
        frames=frames,
        grid=grid,
        steps=steps,
        tile_size=tile_size,
    )
    ram_total = float(hardware.get("ram_total_bytes") or 0)
    cuda_devices = hardware.get("cuda_devices") or []
    requested_cuda = devices == "auto" or devices.startswith("cuda")
    backend = "cpu"
    if requested_cuda and len(cuda_devices) >= 2 and devices in {"auto", "cuda", "cuda:all"}:
        backend = "cuda-multi"
    elif requested_cuda and len(cuda_devices) >= 1:
        backend = "cuda"

    if preset == "auto":
        if backend == "cuda-multi" and sum(d.get("vram_total_bytes", 0) for d in cuda_devices) >= 16 * 1024**3:
            sim = make_simulation_config("extreme", seed=seed, frames=frames, grid=grid, steps=steps, tile_size=tile_size)
        elif backend.startswith("cuda"):
            sim = make_simulation_config("cinematic", seed=seed, frames=frames, grid=grid, steps=steps, tile_size=tile_size)
        elif ram_total and ram_total < 10 * 1024**3:
            sim = make_simulation_config("preview", seed=seed, frames=frames, grid=grid, steps=steps, tile_size=tile_size)
        else:
            sim = make_simulation_config("balanced", seed=seed, frames=frames, grid=grid, steps=steps, tile_size=tile_size)

    # Keep the CPU-only low-memory path conservative unless user explicitly set grid.
    if backend == "cpu" and grid is None and ram_total and ram_total < 10 * 1024**3:
        max_side = 512 if preset in {"auto", "balanced", "cinematic", "extreme"} else sim.grid_width
        sim = SimulationConfig(
            **{**sim.to_dict(), "grid_width": min(sim.grid_width, max_side), "grid_height": min(sim.grid_height, max_side)}
        )

    metric_ram = estimate_metric_ram_mb(sim.grid_width, sim.grid_height)
    tile_pixels = sim.tile_size * sim.tile_size
    vram_mb = tile_pixels * 3 * 2 * 2 * 4 / (1024 * 1024)
    perf_hint = 150_000.0 if backend == "cpu" else 5_000_000.0 * max(1, len(cuda_devices))
    estimated_runtime = (sim.grid_width * sim.grid_height * sim.steps) / perf_hint

    return ResolvedConfig(
        simulation=sim,
        render=RenderConfig(preset=preset, devices=devices, output_root=output_root),
        backend=backend,
        estimated_ram_mb=metric_ram,
        estimated_vram_mb=vram_mb,
        estimated_runtime_seconds=estimated_runtime,
    )
