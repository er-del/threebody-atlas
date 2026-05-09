from __future__ import annotations

import importlib.util
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import psutil


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _run_command(command: list[str], timeout: float = 4.0) -> tuple[int, str]:
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)
        return result.returncode, (result.stdout or result.stderr).strip()
    except Exception as exc:  # noqa: BLE001 - survey should not fail the render path.
        return 1, str(exc)


def _torch_cuda_probe(timeout: float = 12.0) -> dict[str, Any]:
    if not _has_module("torch"):
        return {"available": False, "reason": "torch not installed", "devices": []}
    script = (
        "import json, torch\n"
        "devices=[]\n"
        "ok=torch.cuda.is_available()\n"
        "count=torch.cuda.device_count() if ok else 0\n"
        "for i in range(count):\n"
        " p=torch.cuda.get_device_properties(i)\n"
        " devices.append({'index':i,'name':torch.cuda.get_device_name(i),'vram_total_bytes':int(p.total_memory),"
        "'major':int(p.major),'minor':int(p.minor),'multi_processor_count':int(p.multi_processor_count)})\n"
        "print(json.dumps({'available':bool(ok),'torch_version':torch.__version__,'cuda_version':torch.version.cuda,'devices':devices}))\n"
    )
    code, out = _run_command([sys.executable, "-c", script], timeout=timeout)
    if code != 0:
        return {"available": False, "reason": out, "devices": []}
    try:
        import json

        return json.loads(out)
    except Exception:
        return {"available": False, "reason": out, "devices": []}


def _nvidia_smi_probe() -> list[dict[str, Any]]:
    if not shutil.which("nvidia-smi"):
        return []
    code, out = _run_command(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        ],
        timeout=6.0,
    )
    if code != 0:
        return []
    devices = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 4:
            devices.append(
                {
                    "index": int(parts[0]),
                    "name": parts[1],
                    "vram_total_bytes": int(float(parts[2]) * 1024 * 1024),
                    "driver_version": parts[3],
                }
            )
    return devices


def _disk_probe(root: Path) -> dict[str, float | str]:
    try:
        root.mkdir(parents=True, exist_ok=True)
        payload = os.urandom(8 * 1024 * 1024)
        fd, name = tempfile.mkstemp(prefix="atlas_disk_", suffix=".bin", dir=root)
        os.close(fd)
        path = Path(name)
        start = time.perf_counter()
        path.write_bytes(payload)
        write_seconds = max(time.perf_counter() - start, 1.0e-9)
        start = time.perf_counter()
        _ = path.read_bytes()
        read_seconds = max(time.perf_counter() - start, 1.0e-9)
        path.unlink(missing_ok=True)
        mb = len(payload) / (1024 * 1024)
        return {
            "write_mb_s": mb / write_seconds,
            "read_mb_s": mb / read_seconds,
            "path": str(root),
        }
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc), "path": str(root)}


def survey_hardware(root: str | Path = ".") -> dict[str, Any]:
    vm = psutil.virtual_memory()
    cpu_freq = psutil.cpu_freq()
    torch_probe = _torch_cuda_probe()
    nvidia_smi = _nvidia_smi_probe()
    cuda_devices = torch_probe.get("devices") or nvidia_smi
    modules = {name: _has_module(name) for name in ["numpy", "scipy", "numba", "cupy", "torch", "taichi", "pyopencl", "PIL", "cv2", "tqdm"]}
    return {
        "os": platform.platform(),
        "python": sys.version,
        "python_executable": sys.executable,
        "cpu_model": platform.processor() or platform.machine(),
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "cpu_logical_cores": psutil.cpu_count(logical=True),
        "cpu_freq_mhz": cpu_freq._asdict() if cpu_freq else None,
        "ram_total_bytes": int(vm.total),
        "ram_available_bytes": int(vm.available),
        "ffmpeg_path": shutil.which("ffmpeg"),
        "nvidia_smi_devices": nvidia_smi,
        "torch_cuda": torch_probe,
        "cuda_devices": cuda_devices,
        "acceleration_libraries": modules,
        "disk": _disk_probe(Path(root)),
    }
