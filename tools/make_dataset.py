"""
Generate a synthetic ~500 MiB dataset using memory-mapped files.
"""

import argparse
from pathlib import Path
from typing import Tuple

import numpy as np

from dmlc import config
from dmlc.utils import ensure_dir, file_size_bytes, format_bytes, set_seed, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create synthetic memmapped dataset")
    parser.add_argument("--out_dir", type=Path, default=config.DEFAULT_OUT_DIR, help="Destination directory for dataset files")
    parser.add_argument("--num_samples", type=int, default=config.DEFAULT_NUM_SAMPLES, help="Number of sequences to generate")
    parser.add_argument("--seq_len", type=int, default=config.DEFAULT_SEQ_LEN, help="Sequence length")
    parser.add_argument("--dtype_tokens", type=str, default=config.DEFAULT_DTYPE_TOKENS, help="Token dtype (fixed to int32)")
    parser.add_argument("--vocab_size", type=int, default=config.DEFAULT_VOCAB_SIZE, help="Vocabulary size for token IDs")
    parser.add_argument("--num_classes", type=int, default=config.DEFAULT_NUM_CLASSES, help="Number of label classes")
    parser.add_argument("--seed", type=int, default=config.DEFAULT_SEED, help="Random seed for deterministic generation")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing dataset files")
    return parser.parse_args()


def validate_dtype(dtype_tokens: str) -> None:
    """
    Ensure the dtype matches the required int32 specification.
    """
    if dtype_tokens.lower() not in {"int32", "np.int32"}:
        raise ValueError("Only int32 tokens are supported to keep the size predictable.")


def allocate_memmaps(tokens_path: Path, labels_path: Path, num_samples: int, seq_len: int) -> Tuple[np.memmap, np.memmap]:
    """
    Allocate memory-mapped arrays for tokens and labels on disk.
    """
    tokens_mm = np.memmap(tokens_path, mode="w+", dtype=np.int32, shape=(num_samples, seq_len))
    labels_mm = np.memmap(labels_path, mode="w+", dtype=np.int64, shape=(num_samples,))
    return tokens_mm, labels_mm


def fill_memmaps(tokens_mm: np.memmap, labels_mm: np.memmap, vocab_size: int, num_classes: int, seed: int) -> int:
    """
    Write the dataset in small chunks to avoid large RAM spikes. Returns the chunk size used.
    """
    rng = np.random.default_rng(seed)
    num_samples, seq_len = tokens_mm.shape

    # Choose a chunk size that balances speed and memory usage.
    chunk_rows = 4096
    for start in range(0, num_samples, chunk_rows):
        end = min(start + chunk_rows, num_samples)
        rows = end - start
        # Generate tokens/labels for this chunk only, so peak memory stays modest.
        tokens_chunk = rng.integers(low=0, high=vocab_size, size=(rows, seq_len), dtype=np.int32)
        labels_chunk = rng.integers(low=0, high=num_classes, size=(rows,), dtype=np.int64)
        tokens_mm[start:end] = tokens_chunk
        labels_mm[start:end] = labels_chunk
    tokens_mm.flush()
    labels_mm.flush()
    return chunk_rows


def build_metadata(out_dir: Path, num_samples: int, seq_len: int, vocab_size: int, num_classes: int, seed: int, chunk_rows: int) -> None:
    """
    Save meta.json and splits.json with sizes, shapes, and split boundaries.
    """
    tokens_path = out_dir / config.TOKENS_FILENAME
    labels_path = out_dir / config.LABELS_FILENAME
    train_end = int(num_samples * config.DEFAULT_TRAIN_FRACTION)
    meta = {
        "num_samples": num_samples,
        "seq_len": seq_len,
        "tokens_dtype": config.DEFAULT_DTYPE_TOKENS,
        "labels_dtype": "int64",
        "vocab_size": vocab_size,
        "num_classes": num_classes,
        "seed": seed,
        "train_fraction": config.DEFAULT_TRAIN_FRACTION,
        "files": {
            "tokens": {
                "path": str(tokens_path),
                "expected_bytes": num_samples * seq_len * np.dtype(np.int32).itemsize,
                "actual_bytes": file_size_bytes(tokens_path),
            },
            "labels": {
                "path": str(labels_path),
                "expected_bytes": num_samples * np.dtype(np.int64).itemsize,
                "actual_bytes": file_size_bytes(labels_path),
            },
        },
        "shapes": {
            "tokens": [num_samples, seq_len],
            "labels": [num_samples],
        },
        "generation": {
            "chunk_rows": chunk_rows,
        },
    }
    write_json(out_dir / config.META_FILENAME, meta)

    splits = {
        "train": {"start": 0, "end": train_end},
        "val": {"start": train_end, "end": num_samples},
        "num_samples": num_samples,
    }
    write_json(out_dir / config.SPLITS_FILENAME, splits)


def print_summary(out_dir: Path, num_samples: int, seq_len: int, vocab_size: int, num_classes: int, seed: int) -> None:
    """
    Emit a concise summary so users can quickly verify sizes and shapes.
    """
    tokens_path = out_dir / config.TOKENS_FILENAME
    labels_path = out_dir / config.LABELS_FILENAME
    tokens_bytes = file_size_bytes(tokens_path)
    labels_bytes = file_size_bytes(labels_path)
    total_bytes = tokens_bytes + labels_bytes

    print("Dataset generation complete.")
    print(f"Tokens: {format_bytes(tokens_bytes)} | shape=({num_samples}, {seq_len}) dtype=int32")
    print(f"Labels: {format_bytes(labels_bytes)} | shape=({num_samples},) dtype=int64")
    print(f"Total size: {format_bytes(total_bytes)}")
    print(f"Seed={seed} | vocab_size={vocab_size} | num_classes={num_classes}")
    print(f"Train/val split: {int(config.DEFAULT_TRAIN_FRACTION * 100)}% / {int((1-config.DEFAULT_TRAIN_FRACTION) * 100)}%")


def main() -> None:
    args = parse_args()
    validate_dtype(args.dtype_tokens)
    set_seed(args.seed)

    out_dir = ensure_dir(Path(args.out_dir))
    tokens_path = out_dir / config.TOKENS_FILENAME
    labels_path = out_dir / config.LABELS_FILENAME

    # Prevent accidental overwrite unless explicitly allowed.
    if not args.overwrite and (tokens_path.exists() or labels_path.exists()):
        raise SystemExit("Dataset files already exist. Use --overwrite to regenerate.")

    tokens_mm, labels_mm = allocate_memmaps(tokens_path, labels_path, args.num_samples, args.seq_len)
    chunk_rows = fill_memmaps(tokens_mm, labels_mm, args.vocab_size, args.num_classes, args.seed)
    build_metadata(out_dir, args.num_samples, args.seq_len, args.vocab_size, args.num_classes, args.seed, chunk_rows)
    print_summary(out_dir, args.num_samples, args.seq_len, args.vocab_size, args.num_classes, args.seed)


if __name__ == "__main__":
    main()
