# Three-Body Phase-Space Atlas

Adaptive dense visualization for the Newtonian three-body problem. Each pixel
represents one independent set of initial conditions; the renderer classifies
bounded, escaping, colliding, resonant, recurrent, and chaotic behavior into a
scientific color field.

## Install

```powershell
.\scripts\install.ps1
```

Optional GPU packages can be attempted on CUDA-capable machines:

```powershell
.\scripts\install.ps1 -Gpu
```

## Commands

```powershell
python -m threebody_atlas survey
python -m threebody_atlas render --preset auto
python -m threebody_atlas render --preset preview --frames 90
python -m threebody_atlas render --devices cuda:0,cuda:1 --preset cinematic
python -m threebody_atlas resume .\runs\atlas_YYYYMMDD_HHMMSS
```

For a quick smoke test:

```powershell
python -m threebody_atlas render --preset preview --grid 32 --steps 12 --frames 3 --tile-size 16 --no-video
```

## Multi-GPU behavior

When two or more CUDA devices are visible, `--devices auto`, `cuda`, or
`cuda:all` selects data-parallel GPU compute. The scheduler partitions
parameter-space tiles across GPUs by measured/estimated capacity and VRAM. Each
GPU process receives disjoint tiles, computes initial conditions, integration,
classification, and color metrics locally, and returns compact tile metrics to
the coordinator.

The current tested host exposes CPU-only PyTorch, so CPU execution is the local
validated path. CUDA paths are implemented behind capability checks and degrade
to CPU if CUDA is not available.

## Outputs

Every render creates a timestamped folder under `runs/` containing:

- `frames/frame_00000.png` etc.
- `threebody_atlas.mp4` when video encoding is enabled
- `hardware.json`
- `config.json`
- `schedule.json`
- `metrics/*.f32`
- `checkpoints/tile_*.done`
- `logs/*_report.json`

## Scientific encoding

The color system is derived from simulation metrics:

- hue: orbital class, resonance family, angular momentum
- brightness: bounded duration or escape timing
- saturation: finite-time Lyapunov strength
- contrast: energy drift and close approaches
- temporal phase: evolving metric emphasis over the 30-second animation

The final PNG frames are 24-bit RGB, allowing about 15 million display colors.
