# Part-1 — Dataset Generation

This repo generates a synthetic ~500 MiB dataset for the distributed model-caching experiments.

## Quickstart
- Install deps: `pip install -r requirements.txt`
- Generate dataset with defaults (writes to `data/`): `python tools/make_dataset.py`

## Dataset details
- Tokens: int32 memmap shaped `[512000, 256]` (~500 MiB)
- Labels: int64 memmap shaped `[512000]`
- Metadata: `meta.json` with shape, dtypes, seed, vocab_size, num_classes, byte sizes
- Splits: `splits.json` with train/val boundaries (90/10 by default)

All scripts use deterministic seeds by default.
