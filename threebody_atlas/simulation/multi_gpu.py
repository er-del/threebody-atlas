from __future__ import annotations

import multiprocessing as mp
import traceback
from dataclasses import asdict
from typing import Any

from threebody_atlas.config import SimulationConfig
from threebody_atlas.simulation.scheduler import Tile
from threebody_atlas.simulation.torch_backend import simulate_tile_torch


def _gpu_worker(device: str, cfg_dict: dict[str, Any], tasks: list[dict], out_queue: mp.Queue) -> None:
    cfg = SimulationConfig(**cfg_dict)
    try:
        for item in tasks:
            tile = Tile(**item)
            metrics = simulate_tile_torch(tile.x0, tile.y0, tile.width, tile.height, cfg, device)
            out_queue.put({"ok": True, "device": device, "tile": asdict(tile), "metrics": metrics})
    except Exception as exc:  # noqa: BLE001 - parent degrades gracefully.
        out_queue.put({"ok": False, "device": device, "error": str(exc), "traceback": traceback.format_exc()})
    finally:
        out_queue.put({"done": True, "device": device})


def run_multi_gpu_tiles(assignments: dict[str, list[Tile]], cfg: SimulationConfig):
    ctx = mp.get_context("spawn")
    out_queue: mp.Queue = ctx.Queue()
    processes: list[mp.Process] = []
    total = 0
    for device, tiles in assignments.items():
        if device == "cpu" or not tiles:
            continue
        payload = [asdict(t) for t in tiles]
        total += len(payload)
        proc = ctx.Process(target=_gpu_worker, args=(device, cfg.to_dict(), payload, out_queue), daemon=False)
        proc.start()
        processes.append(proc)

    completed_workers = 0
    while completed_workers < len(processes):
        item = out_queue.get()
        if item.get("done"):
            completed_workers += 1
            continue
        yield item

    for proc in processes:
        proc.join()
