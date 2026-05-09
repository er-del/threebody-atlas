from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import cv2


def encode_video(frames_dir: Path, output_path: Path, fps: int) -> dict:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        command = [
            ffmpeg,
            "-y",
            "-framerate",
            str(fps),
            "-i",
            str(frames_dir / "frame_%05d.png"),
            "-c:v",
            "libx264",
            "-preset",
            "slow",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-metadata",
            "title=Three-Body Phase-Space Atlas",
            str(output_path),
        ]
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        return {"encoder": "ffmpeg", "returncode": result.returncode, "stderr": result.stderr[-4000:]}

    frame_paths = sorted(frames_dir.glob("frame_*.png"))
    if not frame_paths:
        return {"encoder": "opencv", "returncode": 1, "stderr": "no frames found"}
    first = cv2.imread(str(frame_paths[0]))
    height, width = first.shape[:2]
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    for path in frame_paths:
        frame = cv2.imread(str(path))
        writer.write(frame)
    writer.release()
    return {"encoder": "opencv", "returncode": 0, "stderr": ""}
