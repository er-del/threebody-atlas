from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from typing import Iterable


@dataclass(frozen=True)
class Tile:
    x0: int
    y0: int
    width: int
    height: int
    tile_id: int


@dataclass(frozen=True)
class DevicePlan:
    name: str
    device: str
    weight: float
    vram_total_bytes: int = 0


def make_tiles(width: int, height: int, tile_size: int) -> list[Tile]:
    tiles: list[Tile] = []
    tile_id = 0
    for y0 in range(0, height, tile_size):
        for x0 in range(0, width, tile_size):
            tiles.append(Tile(x0=x0, y0=y0, width=min(tile_size, width - x0), height=min(tile_size, height - y0), tile_id=tile_id))
            tile_id += 1
    return tiles


def parse_devices(devices: str, cuda_devices: list[dict]) -> list[DevicePlan]:
    if devices == "cpu":
        return [DevicePlan(name="CPU", device="cpu", weight=1.0)]
    if devices in {"auto", "cuda", "cuda:all"} and cuda_devices:
        return [
            DevicePlan(
                name=str(g.get("name", f"cuda:{i}")),
                device=f"cuda:{int(g.get('index', i))}",
                weight=max(1.0, float(g.get("vram_total_bytes", 0)) / float(4 * 1024**3)),
                vram_total_bytes=int(g.get("vram_total_bytes", 0)),
            )
            for i, g in enumerate(cuda_devices)
        ]
    if devices.startswith("cuda:"):
        wanted = {int(part) for part in devices.replace("cuda:", "").split(",") if part.strip().isdigit()}
        plans = []
        for i, g in enumerate(cuda_devices):
            index = int(g.get("index", i))
            if index in wanted:
                plans.append(
                    DevicePlan(
                        name=str(g.get("name", f"cuda:{index}")),
                        device=f"cuda:{index}",
                        weight=max(1.0, float(g.get("vram_total_bytes", 0)) / float(4 * 1024**3)),
                        vram_total_bytes=int(g.get("vram_total_bytes", 0)),
                    )
                )
        return plans or [DevicePlan(name="CPU fallback", device="cpu", weight=1.0)]
    return [DevicePlan(name="CPU fallback", device="cpu", weight=1.0)]


def assign_tiles_weighted(tiles: Iterable[Tile], devices: list[DevicePlan]) -> dict[str, list[Tile]]:
    if not devices:
        devices = [DevicePlan(name="CPU", device="cpu", weight=1.0)]
    assignments = {device.device: [] for device in devices}
    loads = {device.device: 0.0 for device in devices}
    weights = {device.device: max(device.weight, 1.0e-6) for device in devices}
    for tile in sorted(tiles, key=lambda t: t.tile_id):
        selected = min(devices, key=lambda d: loads[d.device] / weights[d.device])
        assignments[selected.device].append(tile)
        loads[selected.device] += tile.width * tile.height
    return assignments


def describe_schedule(width: int, height: int, tile_size: int, devices: list[DevicePlan]) -> dict:
    tiles = make_tiles(width, height, tile_size)
    assignments = assign_tiles_weighted(tiles, devices)
    return {
        "tile_count": len(tiles),
        "tile_grid": [ceil(width / tile_size), ceil(height / tile_size)],
        "devices": [device.__dict__ for device in devices],
        "assignments": {name: len(items) for name, items in assignments.items()},
    }
