# Three-Body Phase-Space Atlas

Adaptive dense visualization for the Newtonian three-body problem. Each pixel
represents one independent set of initial conditions; the renderer classifies
bounded, escaping, colliding, resonant, recurrent, and chaotic behavior into a
scientific color field.

The project runs on CPU by default and can use CUDA when compatible GPU
packages and drivers are installed.

## Requirements

- Python 3.10 or newer
- Git
- Optional: `ffmpeg` for higher-quality MP4 encoding
- Optional: CUDA-capable NVIDIA GPU for GPU rendering

If `ffmpeg` is not installed, the renderer falls back to OpenCV video writing.
Frames are always written as PNG files.

## Get the Code

### Windows PowerShell

```powershell
git clone https://github.com/er-del/threebody-atlas.git
cd threebody-atlas
```

### macOS Terminal

```bash
git clone https://github.com/er-del/threebody-atlas.git
cd threebody-atlas
```

### Linux Terminal

```bash
git clone https://github.com/er-del/threebody-atlas.git
cd threebody-atlas
```

## Install

The commands below create a local virtual environment, install runtime
dependencies, and install the package in editable mode with test dependencies.

### Windows PowerShell

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .[dev]
```

You can also use the included PowerShell helper:

```powershell
.\scripts\install.ps1
```

### macOS Terminal

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e '.[dev]'
```

### Linux Terminal

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e '.[dev]'
```

## Optional GPU Install

GPU dependencies are intentionally separate because they depend on your OS,
driver, CUDA version, and Python version.

### Windows PowerShell

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-gpu-optional.txt
```

Or use the helper:

```powershell
.\scripts\install.ps1 -Gpu
```

### macOS Terminal

```bash
source .venv/bin/activate
python -m pip install torch taichi pyopencl
```

`cupy-cuda12x` is not installed on macOS by this project because CUDA is not
available on modern macOS systems.

### Linux Terminal

```bash
source .venv/bin/activate
python -m pip install -r requirements-gpu-optional.txt
```

If PyTorch or CuPy fails to install, install the wheel that matches your CUDA
driver from the official PyTorch/CuPy instructions, then rerun:

```bash
python -m threebody_atlas survey --devices cuda
```

## Verify the Install

### Windows PowerShell

```powershell
python -m pytest
python -m threebody_atlas survey
```

### macOS Terminal

```bash
python -m pytest
python -m threebody_atlas survey
```

### Linux Terminal

```bash
python -m pytest
python -m threebody_atlas survey
```

## Render Commands

You can run the CLI either through Python:

```bash
python -m threebody_atlas render --preset preview
```

Or through the installed console command:

```bash
threebody-atlas render --preset preview
```

### Windows PowerShell

```powershell
python -m threebody_atlas survey
python -m threebody_atlas render --preset auto
python -m threebody_atlas render --preset preview --frames 90
python -m threebody_atlas render --devices cuda:0,cuda:1 --preset cinematic
python -m threebody_atlas resume .\runs\atlas_YYYYMMDD_HHMMSS
```

### macOS Terminal

```bash
python -m threebody_atlas survey
python -m threebody_atlas render --preset auto
python -m threebody_atlas render --preset preview --frames 90
python -m threebody_atlas render --devices cpu --preset cinematic
python -m threebody_atlas resume ./runs/atlas_YYYYMMDD_HHMMSS
```

### Linux Terminal

```bash
python -m threebody_atlas survey
python -m threebody_atlas render --preset auto
python -m threebody_atlas render --preset preview --frames 90
python -m threebody_atlas render --devices cuda:0,cuda:1 --preset cinematic
python -m threebody_atlas resume ./runs/atlas_YYYYMMDD_HHMMSS
```

## Quick Smoke Test

Use this first when checking a new machine. It renders a tiny CPU-friendly run
and skips video encoding.

### Windows PowerShell

```powershell
python -m threebody_atlas render --preset preview --grid 32 --steps 12 --frames 3 --tile-size 16 --no-video
```

### macOS Terminal

```bash
python -m threebody_atlas render --preset preview --grid 32 --steps 12 --frames 3 --tile-size 16 --no-video
```

### Linux Terminal

```bash
python -m threebody_atlas render --preset preview --grid 32 --steps 12 --frames 3 --tile-size 16 --no-video
```

## Presets

- `preview`: small render for fast iteration
- `balanced`: default quality/runtime tradeoff
- `cinematic`: 1920x1080, 60 FPS target
- `extreme`: very large render for high-memory machines
- `auto`: chooses a preset based on detected RAM and CUDA devices

## Device Selection

- `--devices auto`: use CUDA when available, otherwise CPU
- `--devices cpu`: force CPU rendering
- `--devices cuda`: use CUDA if available
- `--devices cuda:all`: use all visible CUDA devices
- `--devices cuda:0,cuda:1`: use specific CUDA devices

When two or more CUDA devices are visible, `--devices auto`, `cuda`, or
`cuda:all` selects data-parallel GPU compute. The scheduler partitions
parameter-space tiles across GPUs by measured or estimated capacity and VRAM.
Each GPU process receives disjoint tiles, computes initial conditions,
integration, classification, and color metrics locally, and returns compact
tile metrics to the coordinator.

CUDA paths are guarded by capability checks and degrade to CPU when CUDA is not
available.

## Outputs

Every render creates a timestamped folder under `runs/` containing:

- `frames/frame_00000.png` and later PNG frames
- `threebody_atlas.mp4` when video encoding is enabled
- `hardware.json`
- `config.json`
- `schedule.json`
- `metrics/*.f32`
- `checkpoints/tile_*.done`
- `logs/*_report.json`

The `runs/` directory is ignored by Git so local renders do not get committed.

## Scientific Encoding

The color system is derived from simulation metrics:

- hue: orbital class, resonance family, angular momentum
- brightness: bounded duration or escape timing
- saturation: finite-time Lyapunov strength
- contrast: energy drift and close approaches
- temporal phase: evolving metric emphasis over the animation

The final PNG frames are 24-bit RGB, allowing about 15 million display colors.

## Troubleshooting

- If PowerShell blocks activation, run:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

- If `threebody-atlas` is not found, use `python -m threebody_atlas ...` or
  reactivate the virtual environment.
- If video encoding fails, install `ffmpeg` or rerun with `--no-video`.
- If GPU install fails, run the CPU path first and verify with
  `python -m threebody_atlas survey`.
