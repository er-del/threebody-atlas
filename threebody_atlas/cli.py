from __future__ import annotations

import argparse
import json
from pathlib import Path

from threebody_atlas.benchmarks.hardware import survey_hardware
from threebody_atlas.config import adapt_config_for_hardware
from threebody_atlas.rendering.pipeline import render_new_run, resume_run
from threebody_atlas.simulation.scheduler import describe_schedule, parse_devices
from threebody_atlas.utils.jsonio import write_json


def _print_json(data: dict) -> None:
    print(json.dumps(data, indent=2, sort_keys=True))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="threebody-atlas", description="Dense three-body phase-space atlas renderer.")
    sub = parser.add_subparsers(dest="command", required=True)

    survey = sub.add_parser("survey", help="Inspect host hardware and acceleration libraries.")
    survey.add_argument("--output", default=None, help="Optional JSON report path.")
    survey.add_argument("--devices", default="auto", help="Device selector for schedule preview.")
    survey.add_argument("--preset", default="auto", choices=["auto", "preview", "balanced", "cinematic", "extreme"])

    render = sub.add_parser("render", help="Render a new atlas run.")
    render.add_argument("--preset", default="auto", choices=["auto", "preview", "balanced", "cinematic", "extreme"])
    render.add_argument("--devices", default="auto", help="auto, cpu, cuda, cuda:all, cuda:0, or cuda:0,cuda:1")
    render.add_argument("--output-root", default="runs")
    render.add_argument("--seed", type=int, default=20260509)
    render.add_argument("--frames", type=int, default=None)
    render.add_argument("--grid", type=int, default=None)
    render.add_argument("--steps", type=int, default=None)
    render.add_argument("--tile-size", type=int, default=None)
    render.add_argument("--no-video", action="store_true")

    resume = sub.add_parser("resume", help="Resume a previous atlas run.")
    resume.add_argument("run_dir")
    resume.add_argument("--no-video", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "survey":
        hardware = survey_hardware(".")
        resolved = adapt_config_for_hardware(args.preset, hardware, args.devices, seed=20260509, output_root="runs")
        devices = parse_devices(args.devices, hardware.get("cuda_devices") or [])
        schedule = describe_schedule(
            resolved.simulation.grid_width,
            resolved.simulation.grid_height,
            resolved.simulation.tile_size,
            devices,
        )
        report = {"hardware": hardware, "resolved_config": resolved.to_dict(), "schedule": schedule}
        if args.output:
            write_json(Path(args.output), report)
        _print_json(report)
        return 0
    if args.command == "render":
        run_dir = render_new_run(
            preset=args.preset,
            devices=args.devices,
            output_root=args.output_root,
            seed=args.seed,
            frames=args.frames,
            grid=args.grid,
            steps=args.steps,
            tile_size=args.tile_size,
            no_video=args.no_video,
        )
        print(run_dir)
        return 0
    if args.command == "resume":
        run_dir = resume_run(args.run_dir, no_video=args.no_video)
        print(run_dir)
        return 0
    return 2
