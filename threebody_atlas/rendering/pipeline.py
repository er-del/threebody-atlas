from __future__ import annotations

import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

from threebody_atlas.analysis.metrics import allocate_metric_memmaps, flush_metrics, open_metric_memmaps, write_tile
from threebody_atlas.benchmarks.hardware import survey_hardware
from threebody_atlas.config import ResolvedConfig, adapt_config_for_hardware
from threebody_atlas.export.video import encode_video
from threebody_atlas.rendering.color import metrics_to_rgb
from threebody_atlas.simulation.cpu_backend import simulate_tile_cpu
from threebody_atlas.simulation.multi_gpu import run_multi_gpu_tiles
from threebody_atlas.simulation.scheduler import assign_tiles_weighted, describe_schedule, make_tiles, parse_devices
from threebody_atlas.simulation.torch_backend import simulate_tile_torch
from threebody_atlas.utils.jsonio import read_json, write_json
from threebody_atlas.utils.paths import make_run_dir


def resolve_run(
    *,
    preset: str,
    devices: str,
    output_root: str,
    seed: int,
    frames: int | None,
    grid: int | None,
    steps: int | None,
    tile_size: int | None,
) -> tuple[Path, dict, ResolvedConfig, dict]:
    hardware = survey_hardware(output_root)
    resolved = adapt_config_for_hardware(
        preset,  # type: ignore[arg-type]
        hardware,
        devices,
        seed=seed,
        frames=frames,
        grid=grid,
        steps=steps,
        tile_size=tile_size,
        output_root=output_root,
    )
    run_dir = make_run_dir(output_root)
    cuda_devices = hardware.get("cuda_devices") or []
    device_plans = parse_devices(devices, cuda_devices)
    schedule = describe_schedule(
        resolved.simulation.grid_width,
        resolved.simulation.grid_height,
        resolved.simulation.tile_size,
        device_plans,
    )
    write_json(run_dir / "hardware.json", hardware)
    write_json(run_dir / "config.json", resolved.to_dict())
    write_json(run_dir / "schedule.json", schedule)
    return run_dir, hardware, resolved, schedule


def render_new_run(
    *,
    preset: str = "auto",
    devices: str = "auto",
    output_root: str = "runs",
    seed: int = 20260509,
    frames: int | None = None,
    grid: int | None = None,
    steps: int | None = None,
    tile_size: int | None = None,
    no_video: bool = False,
) -> Path:
    run_dir, hardware, resolved, _schedule = resolve_run(
        preset=preset,
        devices=devices,
        output_root=output_root,
        seed=seed,
        frames=frames,
        grid=grid,
        steps=steps,
        tile_size=tile_size,
    )
    _compute_metrics(run_dir, hardware, resolved)
    _write_frames(run_dir, resolved)
    if not no_video:
        video_report = encode_video(run_dir / "frames", run_dir / "threebody_atlas.mp4", resolved.simulation.fps)
        write_json(run_dir / "logs" / "video_report.json", video_report)
    return run_dir


def resume_run(run_dir: str | Path, *, no_video: bool = False) -> Path:
    path = Path(run_dir)
    resolved = _resolved_from_json(read_json(path / "config.json"))
    hardware = read_json(path / "hardware.json")
    _compute_metrics(path, hardware, resolved)
    _write_frames(path, resolved)
    if not no_video:
        video_report = encode_video(path / "frames", path / "threebody_atlas.mp4", resolved.simulation.fps)
        write_json(path / "logs" / "video_report.json", video_report)
    return path


def _resolved_from_json(data: dict) -> ResolvedConfig:
    from threebody_atlas.config import RenderConfig, SimulationConfig

    return ResolvedConfig(
        simulation=SimulationConfig(**data["simulation"]),
        render=RenderConfig(**data["render"]),
        backend=data["backend"],
        estimated_ram_mb=data["estimated_ram_mb"],
        estimated_vram_mb=data["estimated_vram_mb"],
        estimated_runtime_seconds=data["estimated_runtime_seconds"],
    )


def _tile_checkpoint(run_dir: Path, tile_id: int) -> Path:
    return run_dir / "checkpoints" / f"tile_{tile_id:06d}.done"


def _mark_done(run_dir: Path, tile_id: int, device: str) -> None:
    _tile_checkpoint(run_dir, tile_id).write_text(device, encoding="utf-8")


def _is_done(run_dir: Path, tile_id: int) -> bool:
    return _tile_checkpoint(run_dir, tile_id).exists()


def _compute_metrics(run_dir: Path, hardware: dict, resolved: ResolvedConfig) -> None:
    cfg = resolved.simulation
    shape = (cfg.grid_height, cfg.grid_width)
    first_time = not all((run_dir / "metrics" / f"{name}.f32").exists() for name in [
        "class_code",
        "escape_fraction",
        "collision_fraction",
        "lyapunov",
        "energy_drift",
        "recurrence",
        "resonance",
        "angular_momentum",
    ])
    maps = allocate_metric_memmaps(run_dir / "metrics", shape, mode="w+" if first_time else "r+")
    tiles = [tile for tile in make_tiles(cfg.grid_width, cfg.grid_height, cfg.tile_size) if not _is_done(run_dir, tile.tile_id)]
    cuda_devices = hardware.get("cuda_devices") or []
    device_plans = parse_devices(resolved.render.devices, cuda_devices)
    assignments = assign_tiles_weighted(tiles, device_plans)
    start = time.perf_counter()

    if resolved.backend == "cuda-multi" and any(k.startswith("cuda") for k in assignments):
        progress = tqdm(total=len(tiles), desc="metric tiles", unit="tile")
        failed_gpu = False
        for item in run_multi_gpu_tiles(assignments, cfg):
            if not item.get("ok"):
                failed_gpu = True
                write_json(run_dir / "logs" / f"gpu_failure_{item.get('device', 'unknown').replace(':', '_')}.json", item)
                continue
            tile = item["tile"]
            write_tile(maps, tile["x0"], tile["y0"], item["metrics"])
            _mark_done(run_dir, tile["tile_id"], item["device"])
            progress.update(1)
        progress.close()
        if failed_gpu:
            remaining = [tile for tile in make_tiles(cfg.grid_width, cfg.grid_height, cfg.tile_size) if not _is_done(run_dir, tile.tile_id)]
            _compute_cpu_tiles(run_dir, cfg, maps, remaining)
    else:
        _compute_cpu_or_single_gpu_tiles(run_dir, resolved, maps, tiles)

    flush_metrics(maps)
    write_json(
        run_dir / "logs" / "metric_report.json",
        {
            "seconds": time.perf_counter() - start,
            "tiles_total": len(make_tiles(cfg.grid_width, cfg.grid_height, cfg.tile_size)),
            "tiles_remaining": len([tile for tile in make_tiles(cfg.grid_width, cfg.grid_height, cfg.tile_size) if not _is_done(run_dir, tile.tile_id)]),
            "backend": resolved.backend,
        },
    )


def _compute_cpu_or_single_gpu_tiles(run_dir: Path, resolved: ResolvedConfig, maps: dict, tiles: list) -> None:
    cfg = resolved.simulation
    device = "cpu"
    if resolved.backend == "cuda":
        device = resolved.render.devices if resolved.render.devices.startswith("cuda:") else "cuda:0"
    for tile in tqdm(tiles, desc="metric tiles", unit="tile"):
        metrics = simulate_tile_torch(tile.x0, tile.y0, tile.width, tile.height, cfg, device) if device.startswith("cuda") else simulate_tile_cpu(tile.x0, tile.y0, tile.width, tile.height, cfg)
        write_tile(maps, tile.x0, tile.y0, metrics)
        _mark_done(run_dir, tile.tile_id, device)


def _compute_cpu_tiles(run_dir: Path, cfg, maps: dict, tiles: list) -> None:
    for tile in tqdm(tiles, desc="cpu fallback tiles", unit="tile"):
        metrics = simulate_tile_cpu(tile.x0, tile.y0, tile.width, tile.height, cfg)
        write_tile(maps, tile.x0, tile.y0, metrics)
        _mark_done(run_dir, tile.tile_id, "cpu-fallback")


def _write_frames(run_dir: Path, resolved: ResolvedConfig) -> None:
    cfg = resolved.simulation
    maps = open_metric_memmaps(run_dir / "metrics", (cfg.grid_height, cfg.grid_width), mode="r")
    metric_views = {name: mm for name, mm in maps.items()}
    start = time.perf_counter()
    for frame in tqdm(range(cfg.frames), desc="frames", unit="frame"):
        out = run_dir / "frames" / f"frame_{frame:05d}.png"
        if out.exists():
            continue
        rgb = metrics_to_rgb(metric_views, frame, cfg.frames)
        Image.fromarray(rgb, mode="RGB").save(out, optimize=False)
    write_json(
        run_dir / "logs" / "frame_report.json",
        {"seconds": time.perf_counter() - start, "frames": cfg.frames, "resolution": [cfg.grid_width, cfg.grid_height]},
    )
