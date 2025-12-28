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

# Model defaults
DEFAULT_EMBED_DIM = 512

# Distributed defaults
DEFAULT_SERVER_HOST = "127.0.0.1"
DEFAULT_SERVER_PORT = 50051
DEFAULT_NUM_WORKERS = 3
DEFAULT_ROUNDS = 3
DEFAULT_LOCAL_STEPS = 20
DEFAULT_BATCH_SIZE = 64
DEFAULT_LR = 1e-2
