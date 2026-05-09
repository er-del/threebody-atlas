from __future__ import annotations

from threebody_atlas.simulation.scheduler import DevicePlan, assign_tiles_weighted, make_tiles, parse_devices


def test_weighted_scheduler_uses_multiple_gpus() -> None:
    tiles = make_tiles(64, 64, 16)
    devices = [DevicePlan("gpu0", "cuda:0", 1.0), DevicePlan("gpu1", "cuda:1", 3.0)]
    assignments = assign_tiles_weighted(tiles, devices)
    assert assignments["cuda:0"]
    assert assignments["cuda:1"]
    assert len(assignments["cuda:1"]) > len(assignments["cuda:0"])
    assert sum(len(v) for v in assignments.values()) == len(tiles)


def test_parse_cuda_device_list() -> None:
    plans = parse_devices(
        "cuda:0,cuda:1",
        [
            {"index": 0, "name": "A", "vram_total_bytes": 4 * 1024**3},
            {"index": 1, "name": "B", "vram_total_bytes": 8 * 1024**3},
        ],
    )
    assert [p.device for p in plans] == ["cuda:0", "cuda:1"]
    assert plans[1].weight > plans[0].weight
