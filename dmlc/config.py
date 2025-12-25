"""
Central place for default configuration values used across scripts.
"""

from pathlib import Path

# Dataset defaults (match the prompt requirements)
DEFAULT_OUT_DIR = Path("data")
DEFAULT_NUM_SAMPLES = 512_000
DEFAULT_SEQ_LEN = 256
DEFAULT_DTYPE_TOKENS = "int32"
DEFAULT_VOCAB_SIZE = 50_000
DEFAULT_NUM_CLASSES = 10
DEFAULT_SEED = 123

# Default split (train/val boundary indices)
DEFAULT_TRAIN_FRACTION = 0.9

# File names used by the dataset generator
TOKENS_FILENAME = "tokens.dat"
LABELS_FILENAME = "labels.dat"
META_FILENAME = "meta.json"
SPLITS_FILENAME = "splits.json"
