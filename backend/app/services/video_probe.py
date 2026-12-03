"""Read basic metadata from a video file with OpenCV.

Used at upload time to enforce the duration limit. When a file is too
corrupt to read metadata from, the upload is still accepted and the job
is allowed to fail during processing instead — the API contract requires
corrupt videos to surface as a *failed job* (docs/REQUIREMENTS.md §5).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import cv2

logger = logging.getLogger("roadwatch.video")


@dataclass(frozen=True)
class VideoInfo:
    fps: float
    frame_count: int

    @property
    def duration_seconds(self) -> float:
        return self.frame_count / self.fps if self.fps > 0 else 0.0


def probe_video(path: Path) -> VideoInfo | None:
    """Return metadata for *path*, or None when the file cannot be read."""
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            return None
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if fps <= 0 or frame_count <= 0:
            return None
        return VideoInfo(fps=fps, frame_count=frame_count)
    finally:
        capture.release()
