"""
Baseline single-worker training script (no parameter server).
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path
from typing import Tuple

import torch

from dmlc import config
from dmlc.dataset import MemmapDataset, load_meta
from dmlc.metrics import create_logger
from dmlc.model import build_model, save_head_checkpoint
from dmlc.train_core import build_dataloaders, train_single_loop
from dmlc.utils import ensure_dir, set_seed

REPO_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Single-worker baseline training (no server)")
    parser.add_argument("--data_dir", type=Path, default=Path("data"), help="Directory containing memmapped dataset")
    parser.add_argument("--artifacts_dir", type=Path, default=Path("artifacts/single"), help="Where to store metrics/checkpoints")
    parser.add_argument("--epochs", type=int, default=1, help="Number of epochs to train")
    parser.add_argument("--steps", type=int, default=200, help="Optional cap on total training steps (0 disables)")
    parser.add_argument("--batch_size", type=int, default=64, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=1e-2, help="Learning rate for SGD optimizer")
    parser.add_argument("--seed", type=int, default=config.DEFAULT_SEED, help="Deterministic seed")
    parser.add_argument("--device", type=str, default="cpu", help="Device string understood by torch (e.g., cpu or cuda)")
    parser.add_argument("--num_workers", type=int, default=0, help="DataLoader workers (0 keeps things deterministic/simple)")
    parser.add_argument("--run_id", type=str, default="", help="Optional override for run identifier")
    parser.add_argument("--overwrite_dataset", action="store_true", help="Force-regenerate dataset before training")
    return parser.parse_args()


def dataset_exists(data_dir: Path) -> bool:
    """
    Quick existence check for the generated dataset files.
    """
    return all((data_dir / name).exists() for name in [config.TOKENS_FILENAME, config.LABELS_FILENAME, config.META_FILENAME])


def maybe_generate_dataset(data_dir: Path, overwrite: bool) -> None:
    """
    Ensure the dataset is ready; generate it by invoking tools/make_dataset.py when missing.
    """
    if dataset_exists(data_dir) and not overwrite:
        return
    script_path = REPO_ROOT / "tools" / "make_dataset.py"
    cmd = [sys.executable, str(script_path), "--out_dir", str(data_dir)]
    if overwrite:
        cmd.append("--overwrite")
    # Run the generator as a subprocess to keep responsibilities separated.
    subprocess.run(cmd, check=True, cwd=REPO_ROOT)


def sample_prediction(model: torch.nn.Module, val_loader: torch.utils.data.DataLoader, device: torch.device) -> Tuple[int, int]:
    """
    Grab a single mini-batch and report one prediction for sanity checking.
    """
    model.eval()
    with torch.no_grad():
        for tokens, labels in val_loader:
            tokens = tokens.to(device)
            labels = labels.to(device)
            logits = model(tokens)
            preds = logits.argmax(dim=1)
            return int(labels[0].item()), int(preds[0].item())
    return -1, -1


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    maybe_generate_dataset(args.data_dir, args.overwrite_dataset)
    meta = load_meta(args.data_dir)

    train_ds = MemmapDataset(args.data_dir, split="train")
    val_ds = MemmapDataset(args.data_dir, split="val")
    train_loader, val_loader = build_dataloaders(train_ds, val_ds, batch_size=args.batch_size, seed=args.seed, num_workers=args.num_workers)

    device = torch.device(args.device)
    model = build_model(meta, device)

    # Derive a run identifier so metrics/checkpoints stay organized.
    run_id = args.run_id or time.strftime("%Y%m%d-%H%M%S")
    artifacts_dir = ensure_dir(args.artifacts_dir)
    logger = create_logger(artifacts_dir, run_id)

    max_steps = args.steps if args.steps > 0 else 0
    print(f"Starting single-worker training | device={device} | epochs={args.epochs} | steps_cap={max_steps or 'none'}")
    final_val = train_single_loop(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        lr=args.lr,
        epochs=args.epochs,
        max_steps=max_steps,
        logger=logger,
        run_id=run_id,
    )
    logger.close()

    # Save the tiny head checkpoint so distributed runs can reuse it.
    ckpt_path = artifacts_dir / f"checkpoint_head_{run_id}.pt"
    save_head_checkpoint(str(ckpt_path), model, meta)

    gold, pred = sample_prediction(model, val_loader, device)
    print(f"Validation loss={final_val['loss']:.4f} | accuracy={final_val['accuracy']:.4f}")
    if gold >= 0:
        print(f"Sample prediction: true={gold} | predicted={pred}")
    print(f"Metrics: {logger.csv_path}")
    print(f"Checkpoint saved to: {ckpt_path}")


if __name__ == "__main__":
    main()
