"""
Utility helpers for deterministic runs and filesystem handling.
"""

import json
import os
import random
from pathlib import Path
from typing import Any, Dict

import numpy as np


def set_seed(seed: int) -> None:
    """
    Apply a deterministic seed to Python, NumPy, and (optionally) PyTorch if present.
    """
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch  # type: ignore

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        # Torch may be absent or CPU-only; we silently continue in that case.
        pass


def ensure_dir(path: Path) -> Path:
    """
    Create a directory (and parents) if it does not exist, returning the path.
    """
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    """
    Write a JSON file with pretty formatting for easier inspection.
    """
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)


def file_size_bytes(path: Path) -> int:
    """
    Return file size in bytes; zero if missing.
    """
    return os.path.getsize(path) if path.exists() else 0


def format_bytes(num: int) -> str:
    """
    Human-friendly byte formatting.
    """
    mib = num / (1024 * 1024)
    return f"{num} bytes ({mib:.2f} MiB)"
