"""
Memmap-backed dataset utilities for training and evaluation.
"""

import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from dmlc import config


def load_meta(data_dir: Path) -> Dict:
    """
    Load meta information describing shapes/dtypes for the memmapped files.
    """
    meta_path = data_dir / config.META_FILENAME
    with meta_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_splits(data_dir: Path, num_samples: int) -> Dict[str, Tuple[int, int]]:
    """
    Read train/val boundaries; fall back to the default split if missing.
    """
    splits_path = data_dir / config.SPLITS_FILENAME
    if splits_path.exists():
        with splits_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        return {
            "train": (payload["train"]["start"], payload["train"]["end"]),
            "val": (payload["val"]["start"], payload["val"]["end"]),
        }
    # Default deterministic split using config.DEFAULT_TRAIN_FRACTION.
    train_end = int(num_samples * config.DEFAULT_TRAIN_FRACTION)
    return {"train": (0, train_end), "val": (train_end, num_samples)}


class MemmapDataset(Dataset):
    """
    PyTorch Dataset wrapper around the generated memmapped token/label files.
    Allows optional start/end overrides for sharding across workers.
    """

    def __init__(self, data_dir: Path, split: str = "train", start_override: int = None, end_override: int = None) -> None:
        meta = load_meta(data_dir)
        self.tokens_path = data_dir / config.TOKENS_FILENAME
        self.labels_path = data_dir / config.LABELS_FILENAME

        self.num_samples = int(meta["num_samples"])
        self.seq_len = int(meta["seq_len"])
        splits = load_splits(data_dir, self.num_samples)
        if split not in splits:
            raise ValueError(f"Unknown split '{split}' (expected one of {list(splits.keys())})")
        start_default, end_default = splits[split]
        self.start = start_override if start_override is not None else start_default
        self.end = end_override if end_override is not None else end_default
        if self.start < 0 or self.end > self.num_samples or self.start >= self.end:
            raise ValueError("Invalid split boundaries for dataset shard.")

        # Memory-map the files so we never hold the full dataset in RAM.
        self.tokens_mm = np.memmap(self.tokens_path, mode="r", dtype=np.int32, shape=(self.num_samples, self.seq_len))
        self.labels_mm = np.memmap(self.labels_path, mode="r", dtype=np.int64, shape=(self.num_samples,))

    def __len__(self) -> int:
        return self.end - self.start

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if idx < 0 or idx >= len(self):
            raise IndexError("Index out of bounds.")
        real_idx = self.start + idx
        # Convert to torch tensors; token ids become int64 for embedding lookup.
        tokens_np = self.tokens_mm[real_idx].astype(np.int64, copy=False)
        label = int(self.labels_mm[real_idx])
        tokens = torch.from_numpy(tokens_np)
        return tokens, torch.tensor(label, dtype=torch.long)
