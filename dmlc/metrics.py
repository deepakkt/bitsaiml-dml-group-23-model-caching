"""
Centralized instrumentation helpers for structured metric logging.

All scripts share this module to ensure consistent columns and artifact layout.
"""

import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, Optional

from dmlc.utils import ensure_dir


DEFAULT_FIELDS = [
    "timestamp",
    "run_id",
    "mode",
    "role",
    "worker_id",
    "round",
    "step",
    "bytes_sent",
    "bytes_recv",
    "loss",
    "val_loss",
    "val_accuracy",
    "checksum_ok",
    "event",
]


class MetricsLogger:
    """
    Lightweight CSV/JSONL logger that enforces a common schema across runs.
    """

    def __init__(self, csv_path: Path, jsonl_path: Optional[Path] = None) -> None:
        self.csv_path = csv_path
        self.jsonl_path = jsonl_path
        ensure_dir(self.csv_path.parent)

        self._csv_file = self.csv_path.open("a", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._csv_file, fieldnames=DEFAULT_FIELDS)
        if self.csv_path.stat().st_size == 0:
            # New file: write header once so downstream tools can parse easily.
            self._writer.writeheader()

        self._jsonl_file = None
        if self.jsonl_path is not None:
            ensure_dir(self.jsonl_path.parent)
            self._jsonl_file = self.jsonl_path.open("a", encoding="utf-8")

    def log(self, payload: Dict[str, Any]) -> None:
        """
        Write a single metrics row. Missing fields default to sensible values.
        """
        row: Dict[str, Any] = {key: payload.get(key) for key in DEFAULT_FIELDS}
        row["timestamp"] = row.get("timestamp") or time.time()
        # Keep bytes/count fields numeric even if caller omitted them.
        row["bytes_sent"] = row.get("bytes_sent") or 0
        row["bytes_recv"] = row.get("bytes_recv") or 0
        self._writer.writerow(row)
        self._csv_file.flush()

        if self._jsonl_file is not None:
            json.dump(row, self._jsonl_file)
            self._jsonl_file.write("\n")
            self._jsonl_file.flush()

    def close(self) -> None:
        """
        Close file handles to avoid descriptor leaks.
        """
        try:
            self._csv_file.close()
        finally:
            if self._jsonl_file is not None:
                self._jsonl_file.close()


def create_logger(artifacts_dir: Path, run_id: str, prefix: str = "metrics") -> MetricsLogger:
    """
    Convenience factory to place metric files under the requested artifacts directory.
    """
    csv_path = artifacts_dir / f"{prefix}_{run_id}.csv"
    jsonl_path = artifacts_dir / f"{prefix}_{run_id}.jsonl"
    return MetricsLogger(csv_path, jsonl_path)
