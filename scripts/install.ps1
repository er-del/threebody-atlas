param(
    [switch]$Gpu
)

$ErrorActionPreference = "Stop"
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
if ($Gpu) {
    python -m pip install -r requirements-gpu-optional.txt
}
python -m pip install -e .[dev]
