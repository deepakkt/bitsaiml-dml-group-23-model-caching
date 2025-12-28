# Part-1 — Dataset Generation

Synthetic ~500 MiB dataset for the distributed model-caching experiments.

- Install deps: `pip install -r requirements.txt`
- Generate dataset with defaults (writes to `data/`): `python tools/make_dataset.py`

Dataset facts:
- Tokens: int32 memmap shaped `[512000, 256]` (~500 MiB)
- Labels: int64 memmap shaped `[512000]`
- Metadata: `meta.json` with shape, dtypes, seed, vocab_size, num_classes, byte sizes
- Splits: `splits.json` with train/val boundaries (90/10 by default)

All scripts use deterministic seeds by default.

# Part-2 — Baseline Single-Worker Training

Trains the frozen-embedding + tiny-head model on one worker (no server).

- Auto-generate dataset if missing: `python scripts/train_single.py`
- Explicit dataset generation: `python tools/make_dataset.py --out_dir data`
- Example with custom steps/device: `python scripts/train_single.py --steps 300 --device cpu`

Note: Other important device types would be `cuda` and `mps` (Apple Silicon)

Outputs land in `artifacts/single/`:
- `metrics_<run_id>.csv/jsonl` with loss/accuracy logs
- `checkpoint_head_<run_id>.pt` containing the trainable head weights

# Part-3 — Distributed Model Caching vs No Caching

Runs a parameter server plus 3 workers on localhost to compare full-model transfers (`nocache`) against head-only transfers after a cold start (`cache`). Dataset auto-generates if missing.

- Run nocache only: `python scripts/run_distributed.py --mode nocache`
- Run cache only: `python scripts/run_distributed.py --mode cache`
- Run both sequentially: `python scripts/run_distributed.py --mode both`

Artifacts land under `artifacts/distributed_nocache/` and `artifacts/distributed_cache/` with per-role metrics CSV/JSONL. The orchestrator prints total server→worker bytes for quick comparison.

# Part-4 — Plotting & Summaries

Turn collected metrics into plots and a bandwidth summary.

- Generate plots after runs: `python scripts/plot_results.py`
- Specify particular run_ids if multiple runs exist: `python scripts/plot_results.py --cache_run_id <id> --nocache_run_id <id>`
- Outputs (default `artifacts/plots/`):
  - `bandwidth_per_round.png`
  - `loss_curves.png`
  - `total_bandwidth_summary.md`
