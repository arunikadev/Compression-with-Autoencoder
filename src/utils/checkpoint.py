import os
from pathlib import Path
import time
from typing import Any, Dict

import torch


class WallClockGuard:
    """Stops training cleanly before Kaggle's 12-hour session hard timeout."""

    def __init__(self, max_hours: float = 11.2) -> None:
        self.start_time = time.monotonic()
        self.max_seconds = float(max_hours) * 3600.0

    def elapsed_seconds(self) -> float:
        return time.monotonic() - self.start_time

    def elapsed_hours(self) -> float:
        return self.elapsed_seconds() / 3600.0

    def should_stop(self) -> bool:
        return self.elapsed_seconds() >= self.max_seconds


def save_checkpoint(path: str, payload: Dict[str, Any]) -> None:
    """Atomically write a PyTorch checkpoint so mid-write interruptions never corrupt it."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(target.suffix + ".tmp")
    torch.save(payload, str(tmp_path))
    os.replace(str(tmp_path), str(target))


def load_checkpoint(path: str, map_location: str = "cpu") -> Dict[str, Any]:
    return torch.load(path, map_location=map_location, weights_only=False)
